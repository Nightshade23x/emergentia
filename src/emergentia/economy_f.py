"""Phase 5F: controlled pending-order observation experiment."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import torch
from torch import nn
from torch.distributions import Categorical
from .economy import ECON_ACTIONS, GOODS, EconomyConfig
from .economy_b import STAGES, fresh, write_csv
from .economy_c import MixedWorld, MixedPolicy, scripted_actions, FIELDS, learner_observations
from .economy_e import HorizonTrainer
from .economy_neural import EconomyActorCritic, FEATURES, load_economy
from .economy_training import economy_potential
from .model import WorldConfig
from .training import GAMMA, LAMBDA

EXTRA = 6
SCHEMA = 'economy-order-v1'


def order_observations(w, aware=True):
    ids, base = learner_observations(w)
    extra = base.new_zeros((len(ids), EXTRA))
    if aware:
        for j, aid in enumerate(ids):
            if aid in w.pending:
                side, good, price, posted = w.pending[aid]
                # Number of future clearing ticks before expiry, without replacement.
                remaining = max(0, w.ttl - (w.tick - posted) - 1)
                extra[j] = base.new_tensor([1, side == 'buy', good == GOODS[0],
                    good == GOODS[1], price / 4, remaining / w.ttl])
    return ids, torch.cat((base[:, :FEATURES], extra, base[:, FEATURES:]), dim=-1)


class OrderActorCritic(EconomyActorCritic):
    def __init__(self, base, aware):
        # Copy pretrained layers, zero-initialise only the new feature columns.
        nn.Module.__init__(self)
        self.aware = bool(aware)
        self.encoder = copy.deepcopy(base.encoder)
        self.actor = copy.deepcopy(base.actor)
        self.critic = copy.deepcopy(base.critic)
        old = self.encoder[0]
        new = nn.Linear(FEATURES + EXTRA, old.out_features)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, :FEATURES].copy_(old.weight)
            new.bias.copy_(old.bias)
        self.encoder[0] = new

    def forward(self, x):
        h = self.encoder(x[..., :FEATURES+EXTRA])
        return self.actor(h).masked_fill(x[..., FEATURES+EXTRA:] < .5, -1e9), self.critic(h).squeeze(-1)


def save_order(model, path, **metadata):
    torch.save(dict(schema=SCHEMA, actions=[a.value for a in ECON_ACTIONS],
        aware=model.aware, model=model.state_dict(), metadata=metadata), path)


def load_order(path):
    data = torch.load(path, map_location='cpu', weights_only=True)
    if data['schema'] == 'economy-v1':
        return load_economy(path)
    if data['schema'] != SCHEMA or data['actions'] != [a.value for a in ECON_ACTIONS]:
        raise ValueError('Unsupported checkpoint')
    model = OrderActorCritic(EconomyActorCritic(), data['aware'])
    model.load_state_dict(data['model'])
    return model.eval()


def observations_for(w, model):
    return order_observations(w, model.aware) if isinstance(model, OrderActorCritic) else learner_observations(w)


class OrderTrainer(HorizonTrainer):
    def __init__(self, seed, horizon, agents, warm_start, stage, ttl, entropy, lr,
                 learners, beta, gae_lambda, aware):
        super().__init__(seed,horizon,agents,warm_start,stage,ttl,entropy,lr,learners,beta,gae_lambda)
        self.model = OrderActorCritic(self.model, aware).train()
        self.reference = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)

    @torch.no_grad()
    def collect(self, ticks):
        rows = []
        for _ in range(ticks):
            w = self.world
            ids, obs = observations_for(w,self.model)
            logits, values = self.model(obs)
            dist = Categorical(logits=logits)
            actions = dist.sample(); logp = dist.log_prob(actions)
            previous = [economy_potential(w,i) for i in ids]
            joint = scripted_actions(w,self.benchmark)
            joint.update({i:ECON_ACTIONS[j] for i,j in zip(ids,actions.tolist())})
            w.step(joint)
            next_ids, next_obs = observations_for(w,self.model)
            boundary = not next_ids or w.tick >= self.horizon
            next_by_id = dict(zip(next_ids,self.model(next_obs)[1].tolist())) if next_ids else {}
            for j, aid in enumerate(ids):
                alive = aid in w.agents
                r = (.1+GAMMA*economy_potential(w,aid) if alive else -5.)-previous[j]
                if aid in w.last_food_waste: r -= .02+.08*w.last_food_waste[aid]/w.config.food_hunger_relief
                if aid in w.last_burn_waste: r -= .02+.08*w.last_burn_waste[aid]/w.economy.warmth_relief
                rows.append(dict(key=(self.episode,aid),obs=obs[j],action=actions[j],logp=logp[j],value=values[j].item(),reward=r,next_value=next_by_id.get(aid,0.),boundary=boundary or not alive))
            if boundary:
                self.completed.append(w.metrics()); self.episode+=1; self.world=self.new_world()
        return rows


class OrderPolicy(MixedPolicy):
    @torch.no_grad()
    def choose_actions(self,w):
        ids, obs = observations_for(w,self.neural.model)
        actions = scripted_actions(w,self.benchmark)
        if ids:
            logits,_ = self.neural.model(obs)
            idx = torch.multinomial(logits.softmax(-1),1,generator=self.neural.generator).squeeze(-1)
            actions.update({i:ECON_ACTIONS[j] for i,j in zip(ids,idx.tolist())})
        return actions


def simulate(seed, steps, agents, learners, model, trade=True, stage='bridge', ttl=12):
    specialised,reserve=STAGES[stage]
    w=MixedWorld(WorldConfig(seed=seed,population=agents),EconomyConfig(trade_enabled=trade,specialised=specialised),ttl,reserve,learners)
    p=OrderPolicy(model,seed)
    for _ in range(steps):
        if not w.agents: break
        w.step(p.choose_actions(w))
    return w

def train(a):
    # Validate the input before creating a results folder.
    if not a.warm_start.is_file():
        raise SystemExit(f'Missing warm-start checkpoint: {a.warm_start}')
    digest = hashlib.sha256(a.warm_start.read_bytes()).hexdigest()
    t = OrderTrainer(a.seed,a.horizon,a.agents,a.warm_start,a.stage,a.ttl,
                        a.entropy,a.lr,a.learners,a.beta,a.gae_lambda,a.observation=="aware")
    fresh(a.out)
    cfg = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    cfg.update(reference_sha256=digest, kl_direction='reference||policy', gamma=GAMMA,
               checkpoint_interval=a.save_every)
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    with (a.out/'training.csv').open('w',newline='',encoding='utf-8') as f, \
         (a.out/'episodes.jsonl').open('w',encoding='utf-8') as ef:
        wr = csv.writer(f)
        wr.writerow(['update','samples','episodes','recent_neural_survival',
            'recent_scripted_survival','recent_total_survival','recent_neural_lifetime',
            'recent_neural_bought_food','recent_neural_bought_wood',
            'recent_neural_sold_food','recent_neural_sold_wood',
            'recent_neural_to_scripted_sales','recent_estate_coins','recent_order_replacements','recent_valid_orders',
            'loss','policy_loss','value_loss','entropy','reference_kl'])
        for u in range(1,a.updates+1):
            before = len(t.completed)
            rows = t.collect(a.rollout)
            loss = t.update(rows)
            for m in t.completed[before:]:
                ef.write(json.dumps({'update':u,**m})+'\n')
            ef.flush()
            recent = t.completed[-10:]
            av = lambda fn: sum(fn(m) for m in recent)/len(recent) if recent else None
            record = [u,len(rows),len(t.completed),av(lambda m:m['neural_survival']),
                av(lambda m:m['scripted_survivors']/m['scripted_initial']) if a.learners<a.agents else None,
                av(lambda m:(m['neural_survivors']+m['scripted_survivors'])/a.agents),
                *[av(lambda m:m[k]) for k in ('neural_mean_lifetime','neural_bought_food',
                    'neural_bought_wood','neural_sold_food','neural_sold_wood')],
                av(lambda m:m['neural_sold_food']+m['neural_sold_wood']-m['neural_neural']),
                av(lambda m:m['estate_coins']),av(lambda m:m['order_events'].get('replaced',0)),av(lambda m:m['valid_orders']),*loss,t.last_kl]
            wr.writerow(record); f.flush()
            if u==1 or u%10==0 or u==a.updates:
                print(f'{u}/{a.updates} | neural={record[3]} | scripted={record[4]} | '
                      f'total={record[5]} | reference KL={t.last_kl:.5f}',flush=True)
            if u%a.save_every==0 or u==a.updates:
                for name in (f'update-{u:04d}.pt','latest.pt'):
                    save_order(t.model,a.out/name,update=u,stage=a.stage,seed=a.seed,
                        learners=a.learners,ttl=a.ttl,beta=a.beta,reference_sha256=digest,
                        gamma=GAMMA,gae_lambda=a.gae_lambda,observation=a.observation)


def evaluate(a):
    
    for _,path in a.checkpoint:
        if not Path(path).is_file(): raise SystemExit(f"Missing checkpoint: {path}")
    fresh(a.out); rows=[]
    with (a.out/'diagnostics.jsonl').open('w') as f:
        for label,path in a.checkpoint:
            model=load_order(path)
            for learners in a.learners:
                for trade in ([True,False] if a.ablate else [True]):
                    for seed in a.seeds:
                        w=simulate(seed,a.steps,a.agents,learners,model,trade,a.stage,a.ttl)
                        m=w.metrics(); prefix=dict(policy=label,learners=learners,trade_enabled=trade,seed=seed)
                        rows.append({**prefix,**{k:m[k] for k in FIELDS}, "order_replacements":m["order_events"].get("replaced",0), "valid_orders":m["valid_orders"], "estate_coins":m["estate_coins"]})
                        f.write(json.dumps({**prefix,**m})+'\n')
                        print(label,learners,trade,seed,m['neural_survivors'],m['trades'],flush=True)
    write_csv(a.out/'raw.csv',rows)
    summary=[]
    for key in dict.fromkeys((r['policy'],r['learners'],r['trade_enabled']) for r in rows):
        group=[r for r in rows if (r['policy'],r['learners'],r['trade_enabled'])==key]
        total=lambda k:sum(r[k] for r in group)
        n=total('neural_initial'); s=total('scripted_initial')
        summary.append(dict(policy=key[0],learners=key[1],trade_enabled=key[2],worlds=len(group),neural_survival=total('neural_survivors')/n,neural_mean_lifetime=total('neural_agent_ticks')/n,scripted_survival=total('scripted_survivors')/s if s else None,neural_food_survival=2*total('neural_food_survivors')/n,neural_wood_survival=2*total('neural_wood_survivors')/n,**{k:total(k) for k in FIELDS}, replacement_fraction=total("order_replacements")/total("valid_orders") if total("valid_orders") else None, mean_estate_coins=total("estate_coins")/len(group)))
    write_csv(a.out/'summary.csv',summary)
    (a.out/'config.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},indent=2))


def view(a):
    from .research_viewer import ResearchSession, run_viewer
    class OrderSession(ResearchSession):
        @torch.no_grad()
        def probabilities(self, aid):
            if aid not in self.world.agents or aid not in self.world.learners:
                return []
            model = self.policy.neural.model
            ids, obs = observations_for(self.world, model)
            logits, _ = model(obs[ids.index(aid):ids.index(aid)+1])
            probs = logits.softmax(-1)[0].tolist()
            return sorted(((act.value, p) for act, p in zip(ECON_ACTIONS, probs) if p > 0), key=lambda v: -v[1])
    model = load_order(a.checkpoint)
    specialised, reserve = STAGES[a.stage]
    world = MixedWorld(WorldConfig(seed=a.seed,population=a.agents), EconomyConfig(trade_enabled=not a.no_trade,specialised=specialised),a.ttl,reserve,a.learners)
    session = OrderSession(world, OrderPolicy(model,a.seed), a.steps)
    run_viewer(session, a.speed)
    print(json.dumps(world.metrics(),indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    q = sub.add_parser('train')
    q.add_argument('--stage',choices=STAGES,default='bridge')
    q.add_argument('--agents',type=int,default=20)
    q.add_argument('--learners',type=int,default=14)
    q.add_argument('--ttl',type=int,default=12)
    q.add_argument('--seed',type=int,default=22000)
    q.add_argument('--horizon',type=int,default=600)
    q.add_argument('--rollout',type=int,default=128)
    q.add_argument('--updates',type=int,default=100)
    q.add_argument('--save-every',type=int,default=25)
    q.add_argument('--lr',type=float,default=1e-4)
    q.add_argument('--entropy',type=float,default=.02)
    q.add_argument('--beta',type=float,default=1.)
    q.add_argument('--gae-lambda',type=float,default=LAMBDA)
    q.add_argument('--observation',choices=['blind','aware'],required=True)
    q.add_argument('--warm-start',type=Path,required=True)
    q.add_argument('--out',type=Path,required=True)
    v = sub.add_parser('evaluate')
    v.add_argument('--stage',choices=STAGES,default='bridge')
    v.add_argument('--agents',type=int,default=20)
    v.add_argument('--ttl',type=int,default=12)
    v.add_argument('--learners',type=int,nargs='+',default=[20])
    v.add_argument('--checkpoint',nargs=2,action='append',required=True)
    v.add_argument('--seeds',type=int,nargs='+',required=True)
    v.add_argument('--steps',type=int,default=600)
    v.add_argument('--ablate',action='store_true')
    v.add_argument('--out',type=Path,required=True)
    r = sub.add_parser('view')
    r.add_argument('--stage',choices=STAGES,default='bridge')
    r.add_argument('--agents',type=int,default=20)
    r.add_argument('--learners',type=int,default=20)
    r.add_argument('--ttl',type=int,default=12)
    r.add_argument('--seed',type=int,default=60000)
    r.add_argument('--steps',type=int,default=600)
    r.add_argument('--speed',type=int,default=15)
    r.add_argument('--no-trade',action='store_true')
    r.add_argument('--checkpoint',type=Path,required=True)
    a = p.parse_args()
    if a.command == 'view':
        if a.agents%2 or a.learners%2 or not 2<=a.learners<=a.agents or min(a.ttl,a.steps,a.speed)<1:
            p.error('Invalid viewer settings')
        torch.set_num_threads(1)
        view(a)
        return
    if a.command == 'evaluate':
        if a.agents%2 or min(a.ttl,a.steps)<1 or any(n%2 or not 2<=n<=a.agents for n in a.learners):
            p.error('Invalid evaluation settings')
        torch.set_num_threads(1)
        evaluate(a)
        return
    if (a.agents%2 or a.learners%2 or not 2<=a.learners<=a.agents or
        min(a.ttl,a.horizon,a.rollout,a.updates,a.save_every)<1 or
        not 0<a.lr<=.01 or not 0<=a.entropy<=1 or not 0<=a.beta<=100 or not 0<=a.gae_lambda<=1):
        p.error('Invalid training settings')
    torch.set_num_threads(1)
    train(a)


if __name__=='__main__':
    main()
