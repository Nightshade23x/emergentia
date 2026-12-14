"""Phase 6E.1: optional personal tools; food/wood market unchanged."""
import argparse
import copy
import csv
import hashlib
import json
from enum import Enum
from pathlib import Path
from collections import Counter

import torch
from torch import nn
from torch.distributions import Categorical

from .economy import ECON_ACTIONS, GOODS, MarketAction
from .economy_b import fresh, write_csv
from .economy_e import HorizonTrainer
from .economy_f import OrderActorCritic
from .economy_neural import EconomyActorCritic
from .economy_training import economy_potential
from .model import Action, Resource, WorldConfig
from .production import ProductionWorld
from .skills import SkillWorld, SkillModel, observations as skill_observations, load_model as load_skill, WINDOW
from .training import GAMMA

class CraftAction(str, Enum):
    CRAFT = 'craft_tool'

ACTIONS = ECON_ACTIONS + tuple(CraftAction)
SCHEMA = 'manufacturing-personal-v1'
MODES = ('control', 'tools')
WOOD_COST = 2
STONE_COST = 1
DURABILITY = 20


class ManufacturingWorld(SkillWorld):
    def __init__(self, config, mode='tools', ttl=12, trade=True, half=25, bonus=1.):
        if mode not in MODES:
            raise ValueError('Unknown manufacturing mode')
        super().__init__(config, 'skills', ttl, trade, half, bonus)
        self.manufacturing_mode = mode
        self.charges = dict.fromkeys(self.initial_ids, 0)
        self.crafts = Counter()
        self.craft_attempts = Counter()
        self.broken = Counter()
        self.tools_lost = Counter()
        self.charges_lost = Counter()
        self.tool_uses = Counter()
        self.tool_bonus = Counter()
        self._craft_this_tick = ()

    def can_gather(self, aid, resource):
        return (self.manufacturing_mode == 'tools' and resource == Resource.STONE) or super().can_gather(aid, resource)

    def can_craft(self, aid):
        if self.manufacturing_mode != 'tools' or aid not in self.agents or self.charges[aid]:
            return False
        inv = self.agents[aid].inventory
        return inv[Resource.WOOD] >= WOOD_COST and inv[Resource.STONE] >= STONE_COST

    def step(self, actions):
        if set(actions) - self.agents.keys() or any(not isinstance(a, (Action, MarketAction, CraftAction)) for a in actions.values()):
            raise ValueError('Unknown agent or action')
        self._craft_this_tick = tuple(sorted(i for i, a in actions.items() if a == CraftAction.CRAFT))
        # Crafting occupies a whole tick, without additional rest or movement.
        try:
            result = super().step({i: Action.WAIT if a == CraftAction.CRAFT else a for i,a in actions.items()})
        finally:
            self._craft_this_tick = ()
        for i in result.deaths:
            if self.charges[i]:
                self.tools_lost[i] += 1
                self.charges_lost[i] += self.charges[i]
                self.charges[i] = 0
        return result

    def _clear(self, actions):
        # Identical legacy food/wood clearing and order ageing. Then crafting,
        # then bonus extraction, then the ordinary one-unit harvest and survival.
        ProductionWorld._clear(self, actions)
        self._produce(actions)

    def _produce(self, actions):
        for i in self._craft_this_tick:
            self.craft_attempts[i] += 1
            if self.can_craft(i):
                inv = self.agents[i].inventory
                inv[Resource.WOOD] -= WOOD_COST
                inv[Resource.STONE] -= STONE_COST
                self.charges[i] = DURABILITY
                self.crafts[i] += 1
        for i, action in sorted(actions.items()):
            if action != Action.GATHER:
                continue
            agent = self.agents[i]
            tile = self.tiles[agent.position]
            good = tile.resource
            # Stone is finite and has unit yield; it receives no experience or tool bonus.
            if good not in GOODS or tile.quantity <= 0 or not self.can_gather(i, good):
                continue
            self.window_harvest[i, self.tick // WINDOW, good] += 1
            expected = self.bonus * self.experience(i, good)
            units = int(expected)
            # Preserve SkillWorld's RNG behavior, including the zero-bonus case.
            if self.bonus:
                units += int(self.bonus_rng.random() < expected - units)
            skill = min(units, tile.quantity - 1)
            tool = int(self.charges[i] > 0 and tile.quantity - 1 - skill > 0)
            if self.charges[i]:
                self.tool_uses[i] += 1
                self.charges[i] -= 1
                if self.charges[i] == 0:
                    self.broken[i] += 1
            extra = skill + tool
            tile.quantity -= extra
            agent.inventory[good] += extra
            self.total_gathered[good] += extra
            self.extra_harvest[i, good] += extra
            self.tool_bonus[i, good] += tool
            self._extra_this_tick[good] += extra

    def agent_rows(self):
        rows = super().agent_rows()
        for r in rows:
            i = r['agent_id']
            r.update(stone_gathered=self.harvest[i,Resource.STONE], tools_crafted=self.crafts[i],
                     craft_attempts=self.craft_attempts[i], tools_broken=self.broken[i],
                     tools_lost=self.tools_lost[i], tool_uses=self.tool_uses[i], charges_lost=self.charges_lost[i],
                     tool_charges=self.charges[i], food_tool_bonus=self.tool_bonus[i,Resource.FOOD],
                     wood_tool_bonus=self.tool_bonus[i,Resource.WOOD],
                     food_wood_window_actions=json.dumps([[self.window_harvest[i,j,g] for g in GOODS] for j in range(r['complete_windows'])],separators=(',',':')))
        return rows

    def metrics(self):
        m = super().metrics()
        crafts = sum(self.crafts.values())
        m.update(stone_gathered=m['total_gathered']['stone'], stone_inventory=m['agent_inventory']['stone'],
                 stone_lost=m['lost_inventory']['stone'], world_stone=m['world_resources']['stone'],
                 tools_crafted=crafts, craft_attempts=sum(self.craft_attempts.values()),
                 wood_crafted=crafts*WOOD_COST, stone_crafted=crafts*STONE_COST,
                 tools_broken=sum(self.broken.values()), tools_lost=sum(self.tools_lost.values()),
                 tools_active=sum(c>0 for c in self.charges.values()), tool_charges=sum(self.charges.values()),
                 tool_uses=sum(self.tool_uses.values()), charges_lost=sum(self.charges_lost.values()),
                 food_tool_bonus=sum(self.tool_bonus[i,Resource.FOOD] for i in self.initial_ids),
                 wood_tool_bonus=sum(self.tool_bonus[i,Resource.WOOD] for i in self.initial_ids))
        return m


class ManufacturingModel(SkillModel):
    def __init__(self, base):
        nn.Module.__init__(self)
        self.aware = base.aware
        self.encoder, self.actor, self.critic = copy.deepcopy(base.encoder), copy.deepcopy(base.actor), copy.deepcopy(base.critic)
        old = self.encoder[0]; new = nn.Linear(old.in_features+1, old.out_features)
        actor = nn.Linear(self.actor.in_features, len(ACTIONS))
        with torch.no_grad():
            new.weight.zero_(); new.weight[:,:-1].copy_(old.weight); new.bias.copy_(old.bias)
            actor.weight.zero_(); actor.bias.fill_(-2.)
            actor.weight[:-1].copy_(self.actor.weight); actor.bias[:-1].copy_(self.actor.bias)
        self.encoder[0] = new; self.actor = actor

    def forward(self, x):
        n = len(ACTIONS)
        h = self.encoder(x[...,:-n])
        return self.actor(h).masked_fill(x[...,-n:] < .5, -1e9), self.critic(h).squeeze(-1)


def observations(w, model):
    ids, obs = skill_observations(w, model)
    n = len(ECON_ACTIONS)
    extra = obs.new_tensor([[w.charges[i]/DURABILITY] for i in ids]).reshape(len(ids),1)
    mask = obs.new_tensor([[float(w.can_craft(i))] for i in ids]).reshape(len(ids),1)
    return ids, torch.cat((obs[:,:-n],extra,obs[:,-n:],mask),dim=-1)


def load_model(path):
    data = torch.load(path, map_location='cpu', weights_only=True)
    if data['schema'] != SCHEMA:
        base = load_skill(path)
        if not isinstance(base, OrderActorCritic):
            raise ValueError('Requires order or skill checkpoint')
        return ManufacturingModel(base if isinstance(base,SkillModel) else SkillModel(base)).eval()
    if data['actions'] != [a.value for a in ACTIONS]:
        raise ValueError('Incompatible actions')
    net = ManufacturingModel(SkillModel(OrderActorCritic(EconomyActorCritic(),data['aware'])))
    net.load_state_dict(data['model']); return net.eval()


def save_model(model,path,**metadata):
    torch.save(dict(schema=SCHEMA,actions=[a.value for a in ACTIONS],aware=model.aware,model=model.state_dict(),metadata=metadata),path)


class ManufacturingTrainer(HorizonTrainer):
    def __init__(self,a):
        torch.manual_seed(a.seed)
        self.model = load_model(a.warm_start).train()
        self.reference=copy.deepcopy(self.model).eval().requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=a.lr,eps=1e-5)
        self.a=a; self.horizon=a.horizon; self.entropy=a.entropy; self.beta=a.beta; self.gae_lambda=a.gae_lambda
        self.episode,self.completed,self.last_kl=0,[],0.; self.world=self.new_world()

    def new_world(self):
        a=self.a
        return ManufacturingWorld(WorldConfig(seed=a.seed+self.episode,population=a.agents),a.mode,a.ttl,True,a.half,a.bonus)

    @torch.no_grad()
    def collect(self,ticks):
        rows=[]
        for _ in range(ticks):
            w=self.world; ids,obs=observations(w,self.model)
            w.masked_opportunities+=sum(w.redundant_order(i) is not None for i in ids)
            logits,values=self.model(obs); dist=Categorical(logits=logits); actions=dist.sample(); logp=dist.log_prob(actions)
            previous=[economy_potential(w,i) for i in ids]
            w.step({i:ACTIONS[j] for i,j in zip(ids,actions.tolist())})
            next_ids,next_obs=observations(w,self.model); boundary=not next_ids or w.tick>=self.horizon
            next_by_id=dict(zip(next_ids,self.model(next_obs)[1].tolist())) if next_ids else {}
            for j,i in enumerate(ids):
                alive=i in w.agents; r=(.1+GAMMA*economy_potential(w,i) if alive else -5.)-previous[j]
                if i in w.last_food_waste: r-=.02+.08*w.last_food_waste[i]/w.config.food_hunger_relief
                if i in w.last_burn_waste: r-=.02+.08*w.last_burn_waste[i]/w.economy.warmth_relief
                rows.append(dict(key=(self.episode,i),obs=obs[j],action=actions[j],logp=logp[j],value=values[j].item(),reward=r,next_value=next_by_id.get(i,0.),boundary=boundary or not alive))
            if boundary:
                self.completed.append(w.metrics()); self.episode+=1; self.world=self.new_world()
        return rows


def configuration(a):
    return {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()} | dict(wood_cost=WOOD_COST,stone_cost=STONE_COST,durability=DURABILITY,torch_version=str(torch.__version__))


def train(a):
    t=ManufacturingTrainer(a); fresh(a.out)
    cfg=configuration(a)|dict(reference_sha256=hashlib.sha256(a.warm_start.read_bytes()).hexdigest())
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2))
    keys=('neural_survival','neural_mean_lifetime','trades','stone_gathered','tools_crafted','tool_uses','food_tool_bonus','wood_tool_bonus')
    with (a.out/'training.csv').open('w',newline='') as f,(a.out/'episodes.jsonl').open('w') as ef:
        wr=csv.writer(f); wr.writerow(['update','samples','episodes',*['recent_'+k for k in keys],'loss','policy_loss','value_loss','entropy','reference_kl'])
        for u in range(1,a.updates+1):
            before=len(t.completed); rows=t.collect(a.rollout); loss=t.update(rows)
            for m in t.completed[before:]: ef.write(json.dumps({'update':u,**m})+'\n')
            ef.flush(); recent=t.completed[-10:]
            record=[u,len(rows),len(t.completed),*[sum(m[k] for m in recent)/len(recent) if recent else None for k in keys],*loss,t.last_kl]
            wr.writerow(record); f.flush()
            if u==1 or u%10==0 or u==a.updates: print(a.mode,u,record[3:11],flush=True)
            if u%a.save_every==0 or u==a.updates:
                for name in (f'update-{u:04d}.pt','latest.pt'): save_model(t.model,a.out/name,**cfg,update=u)


FIELDS=('population','initial_population','agent_ticks','trades','food_actions','wood_actions','food_bonus','wood_bonus','stone_gathered','stone_inventory','stone_lost','world_stone','tools_crafted','craft_attempts','wood_crafted','stone_crafted','tools_broken','tools_lost','tools_active','tool_charges','tool_uses','charges_lost','food_tool_bonus','wood_tool_bonus','money_supply','cold_deaths')

def flat(w):
    m=w.metrics(); r={k:m[k] for k in FIELDS}
    for g in ('food','wood'):
        r[g+'_gathered']=m['total_gathered'][g]; r[g+'_inventory']=m['agent_inventory'][g]; r[g+'_lost']=m['lost_inventory'][g]
    r['food_consumed']=m['total_consumed_food']; r['wood_burned']=m['wood_burned']
    r['other_deaths']=m['deaths']-m['cold_deaths']
    return r


def check_accounting(r):
    checks={
        'food':r['food_gathered']==r['food_consumed']+r['food_inventory']+r['food_lost'],
        'wood':r['wood_gathered']==r['wood_burned']+r['wood_inventory']+r['wood_lost']+r['wood_crafted'],
        'stone':r['stone_gathered']==r['stone_inventory']+r['stone_lost']+r['stone_crafted'],
        'tools':r['tools_crafted']==r['tools_active']+r['tools_broken']+r['tools_lost'],
        'durability':DURABILITY*r['tools_crafted']==r['tool_uses']+r['tool_charges']+r['charges_lost'],
        'currency':r['money_supply']==100*r['initial_population'],
        **{g+'_yield':r[g+'_gathered']==r[g+'_actions']+r[g+'_bonus'] for g in ('food','wood')},
    }
    failed=[k for k,ok in checks.items() if not ok]
    if failed: raise RuntimeError('Accounting mismatch: '+', '.join(failed))


def run_horizons(seed,horizons,agents,net,mode,ttl,trade,half,bonus):
    w=ManufacturingWorld(WorldConfig(seed=seed,population=agents),mode,ttl,trade,half,bonus)
    rng=torch.Generator().manual_seed(seed+100000)
    for h in sorted(horizons):
        while w.tick<h and w.agents:
            with torch.no_grad():
                ids,x=observations(w,net); w.masked_opportunities+=sum(w.redundant_order(i) is not None for i in ids)
                idx=torch.multinomial(net(x)[0].softmax(-1),1,generator=rng).squeeze(-1)
            w.step({i:ACTIONS[j] for i,j in zip(ids,idx.tolist())})
        r=flat(w); check_accounting(r)
        yield h,r,w.agent_rows()


def evaluate(a):
    cases=[(label,load_model(Path(p)),mode) for label,p,mode in a.case]
    fresh(a.out); (a.out/'config.json').write_text(json.dumps(configuration(a)|dict(checkpoint_sha256={label:hashlib.sha256(Path(p).read_bytes()).hexdigest() for label,p,_ in a.case}),indent=2))
    rows=[]
    with (a.out/'raw.csv').open('w',newline='') as rf,(a.out/'agents.csv').open('w',newline='') as af:
        rw=aw=None
        for label,net,mode in cases:
            for trade in ([True,False] if a.ablate else [True]):
                for seed in a.seeds:
                    for h,r,people in run_horizons(seed,a.horizons,a.agents,net,mode,a.ttl,trade,a.half,a.bonus):
                        prefix=dict(policy=label,mode=mode,trade_enabled=trade,seed=seed,horizon=h)
                        row=prefix|r|dict(crafters=sum(p['tools_crafted']>0 for p in people),miners=sum(p['stone_gathered']>0 for p in people))
                        rows.append(row)
                        if rw is None: rw=csv.DictWriter(rf,fieldnames=list(row)); rw.writeheader()
                        rw.writerow(row); rf.flush()
                        for p in people:
                            entry=prefix|p
                            if aw is None: aw=csv.DictWriter(af,fieldnames=list(entry)); aw.writeheader()
                            aw.writerow(entry)
                        af.flush(); print(label,mode,trade,seed,h,r['population'],r['tools_crafted'],flush=True)
    keys=('policy','mode','trade_enabled','horizon'); summary=[]
    for key in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        group=[r for r in rows if tuple(r[k] for k in keys)==key]
        total={k:sum(r[k] for r in group) for k in group[0] if k not in keys+('seed',)}
        summary.append(dict(zip(keys,key))|dict(worlds=len(group),survival=total['population']/total['initial_population'],mean_lifetime=total['agent_ticks']/total['initial_population'])|total)
    write_csv(a.out/'summary.csv',summary)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train'); e=sub.add_parser('evaluate')
    for q in (t,e):
        q.add_argument('--agents',type=int,default=20); q.add_argument('--ttl',type=int,default=12); q.add_argument('--half',type=int,default=25); q.add_argument('--bonus',type=float,default=1.); q.add_argument('--out',type=Path,required=True)
    t.add_argument('--mode',choices=MODES,default='tools'); t.add_argument('--warm-start',type=Path,required=True)
    for k,v in [('seed',28000),('horizon',1000),('rollout',128),('updates',100),('save-every',25)]: t.add_argument('--'+k,type=int,default=v)
    for k,v in [('lr',.0001),('entropy',.02),('beta',1.),('gae-lambda',.98)]: t.add_argument('--'+k,type=float,default=v)
    e.add_argument('--case',nargs=3,action='append',required=True,metavar=('LABEL','CHECKPOINT','MODE')); e.add_argument('--seeds',type=int,nargs='+',required=True); e.add_argument('--horizons',type=int,nargs='+',default=[600,1000,2000]); e.add_argument('--ablate',action='store_true')
    a=p.parse_args(); torch.set_num_threads(1)
    if a.agents<2 or a.agents%2 or min(a.ttl,a.half)<1 or not 0<=a.bonus<=2: p.error('Invalid world settings')
    if a.command=='train':
        if min(a.horizon,a.rollout,a.updates,a.save_every)<1 or not 0<a.lr<=.01 or not 0<=a.beta<=100 or not 0<=a.entropy<=1 or not 0<=a.gae_lambda<=1: p.error('Invalid training settings')
        train(a)
    else:
        if min(a.horizons)<1 or any(mode not in MODES for _,_,mode in a.case) or any(len(x)!=len(set(x)) for x in (a.seeds,a.horizons,[label for label,_,_ in a.case])): p.error('Invalid evaluation settings')
        evaluate(a)

if __name__=='__main__': main()
