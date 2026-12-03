"""Phase 5B: persistent orders and staged economic learning; Phase 5A remains unchanged."""
import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import torch
from torch.distributions import Categorical
from .economy import EconomyWorld, EconomyConfig, GOODS, ORDERS, ECON_ACTIONS, MarketAction, Transaction, MarketBenchmark
from .economy_neural import economy_observations, load_economy, save_economy, EconomyNeuralPolicy
from .economy_training import EconomyTrainer, economy_potential
from .model import WorldConfig, Resource, Action
from .training import GAMMA, advantages

STAGES = {'warmup': (False, 2), 'bridge': (True, 4), 'target': (True, 0)}

class PersistentWorld(EconomyWorld):
    """One outstanding, one-unit order per agent; replacement, expiry, no escrow.
    Orders are checked again at clearing, so consumed inventory cannot be sold.
    """
    def __init__(self, config, economy=EconomyConfig(), ttl=12, reserve=0):
        super().__init__(config, economy)
        if ttl < 1 or reserve < 0: raise ValueError('Invalid ttl or reserve')
        self.ttl=ttl; self.reserve=reserve; self.pending={}
        self.order_events=Counter(); self.action_counts=Counter(); self.role_actions=Counter()
        for a in self.agents.values():
            for r in GOODS: a.inventory[r]=reserve

    def _valid(self, aid, side, good, price):
        return aid in self.agents and (self.coins[aid]>=price if side=='buy' else self.agents[aid].inventory[good]>0)

    def _clear(self, actions):
        now=self.tick+1
        for aid, action in sorted(actions.items()):
            self.action_counts[action.value]+=1
            self.role_actions[f'{self.capabilities[aid].value}:{action.value}']+=1
            if action not in ORDERS: continue
            self.order_attempts+=1
            if not self.economy.trade_enabled: continue
            side,good,price=ORDERS[action]
            if not self._valid(aid,side,good,price):
                self.order_events['invalid_submission']+=1; continue
            self.valid_orders+=1
            if aid in self.pending: self.order_events['replaced']+=1
            self.pending[aid]=(side,good,price,now)
        for aid,(side,good,price,posted) in list(self.pending.items()):
            if now-posted>=self.ttl:
                self.order_events['expired']+=1; del self.pending[aid]
            elif not self._valid(aid,side,good,price):
                self.order_events['invalidated']+=1; del self.pending[aid]
        if not self.economy.trade_enabled: self.pending.clear()
        for good in GOODS:
            bids=[(p,a,t) for a,(s,g,p,t) in self.pending.items() if s=='buy' and g==good]
            asks=[(p,a,t) for a,(s,g,p,t) in self.pending.items() if s=='sell' and g==good]
            self.rng.shuffle(bids); self.rng.shuffle(asks)
            bids.sort(key=lambda x:(-x[0],x[2])); asks.sort(key=lambda x:(x[0],x[2]))
            for (bid,buyer,_),(ask,seller,_) in zip(bids,asks):
                if bid<ask: break
                price=(bid+ask)//2
                self.coins[buyer]-=price; self.coins[seller]+=price
                self.agents[buyer].inventory[good]+=1; self.agents[seller].inventory[good]-=1
                self.last_price[good]=price
                self.ledger.append(Transaction(now,buyer,seller,good.value,price))
                self.traded_by_agent[buyer]+=1; self.traded_by_agent[seller]+=1
                del self.pending[buyer]; del self.pending[seller]
                self.order_events['matched']+=2
            self.last_bids[good]=max((p for s,g,p,t in self.pending.values() if s=='buy' and g==good),default=0)
            self.last_asks[good]=min((p for s,g,p,t in self.pending.values() if s=='sell' and g==good),default=0)

    def step(self, actions):
        result=super().step(actions)
        for aid in result.deaths:
            if aid in self.pending:
                del self.pending[aid]; self.order_events['death_cancelled']+=1
        # Inventory may have been used after clearing. Keep the next observation current.
        for aid,(side,good,price,posted) in list(self.pending.items()):
            if not self._valid(aid,side,good,price):
                del self.pending[aid]; self.order_events['invalidated']+=1
        for good in GOODS:
            self.last_bids[good]=max((p for s,g,p,t in self.pending.values() if s=='buy' and g==good),default=0)
            self.last_asks[good]=min((p for s,g,p,t in self.pending.values() if s=='sell' and g==good),default=0)
        return result

    def metrics(self):
        return {**super().metrics(), 'order_ttl':self.ttl, 'starting_reserve_per_good':self.reserve,
                'pending_orders':len(self.pending), 'order_events':dict(self.order_events),
                'action_counts':dict(self.action_counts), 'role_actions':dict(self.role_actions)}

class CurriculumTrainer(EconomyTrainer):
    def __init__(self, seed,horizon,agents,warm_start,stage,ttl,entropy,lr):
        specialised,self.reserve=STAGES[stage]; self.ttl=ttl; self.entropy=entropy
        super().__init__(seed,horizon,agents,warm_start,True,specialised)
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=lr,eps=1e-5)
    def new_world(self):
        return PersistentWorld(WorldConfig(seed=self.seed+self.episode,population=self.agents),self.economy,self.ttl,self.reserve)
    def update(self,rows,epochs=4,batch_size=256):
        obs=torch.stack([r['obs'] for r in rows]); acts=torch.stack([r['action'] for r in rows]); old=torch.stack([r['logp'] for r in rows])
        adv=advantages(rows); returns=adv+torch.tensor([r['value'] for r in rows]); adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
        totals=torch.zeros(4); batches=0
        for _ in range(epochs):
            for ix in torch.randperm(len(rows)).split(batch_size):
                logits,values=self.model(obs[ix]); dist=Categorical(logits=logits)
                ratio=(dist.log_prob(acts[ix])-old[ix]).exp()
                pl=-torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()
                vl=(values-returns[ix]).square().mean(); ent=dist.entropy().mean()
                loss=pl+.5*vl-self.entropy*ent
                self.optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(),.5); self.optimizer.step()
                totals+=torch.tensor([loss.item(),pl.item(),vl.item(),ent.item()]); batches+=1
        return (totals/batches).tolist()

def fresh(path):
    if path.exists() and any(path.iterdir()): raise SystemExit('Choose an empty output directory')
    path.mkdir(parents=True,exist_ok=True)

def simulate(seed,steps,agents,net,trade=True,market='persistent',stage='target',ttl=12,render=False):
    specialised,reserve=STAGES[stage]; cfg=WorldConfig(seed=seed,population=agents); ec=EconomyConfig(trade_enabled=trade,specialised=specialised)
    if market=='legacy':
        if stage!='target': raise ValueError('Legacy evaluation uses target only')
        w=EconomyWorld(cfg,ec)
    else: w=PersistentWorld(cfg,ec,ttl,reserve)
    p=MarketBenchmark(seed+100000) if net is None else EconomyNeuralPolicy(net,seed+100000)
    if render:
        from .viewer import run_viewer
        run_viewer(w,p,15)
    else:
        for _ in range(steps):
            if not w.agents: break
            w.step(p.choose_actions(w))
    return w

def row(w):
    m=w.metrics(); return dict(survivors=m['population'],initial_population=m['initial_population'],ticks=m['tick'],agent_ticks=m['agent_ticks'],trades=m['trades'],food_trades=m['food_trades'],wood_trades=m['wood_trades'],valid_orders=m['valid_orders'],cold_deaths=m['cold_deaths'],other_deaths=m['deaths']-m['cold_deaths'],food_consumed=m['total_consumed_food'],wood_burned=m['wood_burned'],money_supply=m['money_supply'],cash_gini=m['cash_gini'])

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def train(a):
    fresh(a.out); t=CurriculumTrainer(a.seed,a.horizon,a.agents,a.warm_start,a.stage,a.ttl,a.entropy,a.lr)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}; config['economy']=asdict(t.economy)
    (a.out/'config.json').write_text(json.dumps(config,indent=2))
    with (a.out/'training.csv').open('w',newline='') as f,(a.out/'episodes.jsonl').open('w') as ef:
        wr=csv.writer(f); wr.writerow(['update','episodes','recent_survival','recent_lifetime','recent_trades','recent_food_trades','recent_wood_trades','recent_cold_deaths','loss','policy_loss','value_loss','entropy'])
        for u in range(1,a.updates+1):
            before=len(t.completed); loss=t.update(t.collect(a.rollout))
            for m in t.completed[before:]: ef.write(json.dumps({'update':u,**m})+'\n')
            ef.flush(); recent=t.completed[-10:]
            av=lambda k: sum(m[k] for m in recent)/len(recent) if recent else None
            record=[u,len(t.completed),*[av(k) for k in ('survival_fraction','mean_lifetime_so_far','trades','food_trades','wood_trades','cold_deaths')],*loss]
            wr.writerow(record); f.flush()
            if u==1 or u%10==0 or u==a.updates: print(f'{a.stage} {u}/{a.updates} | survival={record[2]} | lifetime={record[3]} | trades={record[4]}',flush=True)
            if u%25==0 or u==a.updates:
                for name in (f'update-{u:04d}.pt','latest.pt'): save_economy(t.model,a.out/name,update=u,stage=a.stage,seed=a.seed,ttl=a.ttl)

def evaluate(a):
    fresh(a.out); rows=[]; details=[]
    nets=[(label,load_economy(path)) for label,path in a.checkpoint]
    if a.benchmark: nets=[('benchmark',None)]+nets
    for label,net in nets:
        for market in a.market:
            for trade in ([True,False] if a.ablate else [True]):
                for seed in a.seeds:
                    w=simulate(seed,a.steps,a.agents,net,trade,market,a.stage,a.ttl)
                    prefix=dict(policy=label,market=market,trade_enabled=trade,seed=seed)
                    rows.append({**prefix,**row(w)}); details.append({**prefix,**w.metrics()})
                    print(label,market,trade,seed,rows[-1]['survivors'],rows[-1]['trades'],flush=True)
    write_csv(a.out/'raw.csv',rows)
    summary=[]
    for key in dict.fromkeys((r['policy'],r['market'],r['trade_enabled']) for r in rows):
        g=[r for r in rows if (r['policy'],r['market'],r['trade_enabled'])==key]; total=lambda k:sum(r[k] for r in g)
        summary.append(dict(policy=key[0],market=key[1],trade_enabled=key[2],worlds=len(g),survival_fraction=total('survivors')/total('initial_population'),mean_lifetime=total('agent_ticks')/total('initial_population'),trades=total('trades'),food_trades=total('food_trades'),wood_trades=total('wood_trades'),valid_orders=total('valid_orders'),matched_order_fraction=2*total('trades')/total('valid_orders') if total('valid_orders') else None,cold_deaths=total('cold_deaths'),other_deaths=total('other_deaths'),food_consumed=total('food_consumed'),wood_burned=total('wood_burned')))
    write_csv(a.out/'summary.csv',summary)
    with (a.out/'diagnostics.jsonl').open('w') as f:
        for d in details: f.write(json.dumps(d)+'\n')
    (a.out/'config.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    for command in ('train','evaluate','run'):
        q=sub.add_parser(command); q.add_argument('--stage',choices=STAGES,default='target'); q.add_argument('--ttl',type=int,default=12); q.add_argument('--agents',type=int,default=20)
        if command=='train':
            q.add_argument('--seed',type=int,default=15000); q.add_argument('--horizon',type=int,default=600); q.add_argument('--updates',type=int,default=150); q.add_argument('--rollout',type=int,default=128); q.add_argument('--warm-start',type=Path); q.add_argument('--out',type=Path,required=True); q.add_argument('--entropy',type=float,default=.02); q.add_argument('--lr',type=float,default=3e-4)
        elif command=='evaluate':
            q.add_argument('--checkpoint',nargs=2,action='append',default=[],metavar=('LABEL','PATH')); q.add_argument('--benchmark',action='store_true'); q.add_argument('--market',nargs='+',choices=['legacy','persistent'],default=['persistent']); q.add_argument('--ablate',action='store_true'); q.add_argument('--seeds',type=int,nargs='+',default=list(range(50100,50110))); q.add_argument('--steps',type=int,default=1000); q.add_argument('--out',type=Path,required=True)
        else:
            q.add_argument('--checkpoint',type=Path); q.add_argument('--seed',type=int,default=50100); q.add_argument('--steps',type=int,default=1000); q.add_argument('--no-trade',action='store_true'); q.add_argument('--render',action='store_true')
    a=p.parse_args(); torch.set_num_threads(1)
    if min(a.agents,a.ttl)<1: p.error('Positive agents and ttl required')
    if a.command=='train':
        if min(a.horizon,a.updates,a.rollout)<1 or not 0<=a.entropy<=1 or not 0<a.lr<=.01: p.error('Invalid training settings')
        train(a)
    elif a.command=='evaluate':
        if not (a.checkpoint or a.benchmark) or a.steps<1 or ('legacy' in a.market and a.stage!='target'): p.error('Invalid evaluation settings')
        evaluate(a)
    else:
        if a.steps<1: p.error('Positive steps required')
        print(json.dumps(simulate(a.seed,a.steps,a.agents,load_economy(a.checkpoint) if a.checkpoint else None,not a.no_trade,stage=a.stage,ttl=a.ttl,render=a.render).metrics(),indent=2))
if __name__=='__main__': main()
