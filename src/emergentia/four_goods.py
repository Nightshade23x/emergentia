"""Phase 6F: transferable used tools and stone in the persistent monetary market."""
import argparse
import copy
import csv
import hashlib
import json
from collections import Counter
from enum import Enum
from pathlib import Path
import torch
from torch import nn
from torch.distributions import Categorical
from .economy import GOODS, ORDERS, Transaction, MarketAction
from .economy_b import fresh, write_csv
from .economy_f import order_observations
from .economy_training import economy_potential
from .manufacturing import (ManufacturingWorld, ManufacturingModel, ManufacturingTrainer, CraftAction, ACTIONS as OLD_ACTIONS,
    DURABILITY, WOOD_COST, STONE_COST, flat as old_flat, check_accounting, load_model as load_personal,
    configuration as old_configuration)
from .model import Action, Resource, WorldConfig
from .training import GAMMA

TOOL = 'tool'
NEW_GOODS = (Resource.STONE, TOOL)
PRICES = {Resource.STONE: (1,2,4), TOOL: (2,4,8)}
ExtraOrder = Enum('ExtraOrder', {f'{side.upper()}_{str(g.value if isinstance(g,Resource) else g).upper()}_{p}':
    f'{side}_{g.value if isinstance(g,Resource) else g}_{p}' for g in NEW_GOODS for side in ('buy','sell') for p in PRICES[g]}, type=str)
EXTRA_ORDERS = {a:(side,g,p) for a,(g,side,p) in zip(ExtraOrder, ((g,s,p) for g in NEW_GOODS for s in ('buy','sell') for p in PRICES[g]))}
ALL_ORDERS = ORDERS | EXTRA_ORDERS
ACTIONS = OLD_ACTIONS + tuple(ExtraOrder)
ORDER_INDEX = {v:ACTIONS.index(k) for k,v in ALL_ORDERS.items()}
MODES = ('personal','market')
SCHEMA = 'four-good-v1'
EXTRA_FEATURES = 9  # stone/tool price,bid,ask; pending stone/tool flags; best tool ask durability

class FourGoodWorld(ManufacturingWorld):
    def __init__(self, config, mode='market', ttl=12, trade=True, half=25, bonus=1.):
        if mode not in MODES: raise ValueError('Unknown market mode')
        super().__init__(config,'tools',ttl,trade,half,bonus)
        self.market_mode=mode
        self._extra_orders={}
        self.market_goods=GOODS+NEW_GOODS if mode=='market' else GOODS
        for g in NEW_GOODS:
            self.last_price[g]=2 if g==Resource.STONE else 4
            self.last_bids[g]=self.last_asks[g]=0
        self.tool_origin={}
        self.tool_serial={}
        self.external_uses=Counter()
        self.external_bonus=Counter()
        self.transfers=[]
        self.stone_purchase_stock=Counter()
        self.purchased_stone_crafted=Counter()
        self.new_buys=Counter(); self.new_sales=Counter()

    def _valid(self, aid, side, good, price):
        if good not in self.market_goods or aid not in self.agents: return False
        if good==TOOL:
            return (self.charges[aid]==0 and self.coins[aid]>=price) if side=='buy' else self.charges[aid]>0
        return super()._valid(aid,side,good,price)

    def step(self, actions):
        if set(actions)-self.agents.keys() or any(not isinstance(a,(Action,MarketAction,CraftAction,ExtraOrder)) for a in actions.values()):
            raise ValueError('Unknown agent or action')
        duplicates=sum(self.redundant_order(i) is not None and ALL_ORDERS.get(a)==self.redundant_order(i) for i,a in actions.items())
        if duplicates: raise ValueError('Redundant order must be masked')
        self._extra_orders={i:a for i,a in actions.items() if a in EXTRA_ORDERS}
        try:
            result=super().step({i:Action.WAIT if i in self._extra_orders else a for i,a in actions.items()})
        finally:
            self._extra_orders={}
        for i,a in actions.items():
            if a in EXTRA_ORDERS:
                role=self.capabilities[i].value
                self.learner_actions[f'{role}:wait']-=1
                self.learner_actions[f'{role}:{a.value}']+=1
        for i in self.initial_ids:
            if not self.charges[i]:
                self.tool_origin.pop(i,None); self.tool_serial.pop(i,None)
            if i not in self.agents: self.stone_purchase_stock.pop(i,None)
        self._quotes()
        return result

    def _quotes(self):
        for g in GOODS+NEW_GOODS:
            self.last_bids[g]=max((p for s,r,p,t in self.pending.values() if s=='buy' and r==g),default=0)
            self.last_asks[g]=min((p for s,r,p,t in self.pending.values() if s=='sell' and r==g),default=0)

    def _clear(self, actions):
        actions=actions | self._extra_orders
        now=self.tick+1
        for i,a in sorted(actions.items()):
            self.action_counts[a.value]+=1
            self.role_actions[f'{self.capabilities[i].value}:{a.value}']+=1
            if a not in ALL_ORDERS: continue
            self.order_attempts+=1
            if not self.economy.trade_enabled: continue
            s,g,p=ALL_ORDERS[a]
            if not self._valid(i,s,g,p):
                self.order_events['invalid_submission']+=1; continue
            self.valid_orders+=1
            if i in self.pending: self.order_events['replaced']+=1
            self.pending[i]=(s,g,p,now)
        for i,(s,g,p,t) in list(self.pending.items()):
            if now-t>=self.ttl:
                self.order_events['expired']+=1; del self.pending[i]
            elif not self._valid(i,s,g,p):
                self.order_events['invalidated']+=1; del self.pending[i]
        if not self.economy.trade_enabled: self.pending.clear()
        for g in self.market_goods:
            bids=[(p,i,t) for i,(s,r,p,t) in self.pending.items() if s=='buy' and r==g]
            asks=[(p,i,t) for i,(s,r,p,t) in self.pending.items() if s=='sell' and r==g]
            self.rng.shuffle(bids); self.rng.shuffle(asks)
            bids.sort(key=lambda x:(-x[0],x[2])); asks.sort(key=lambda x:(x[0],x[2]))
            for (bid,b,_),(ask,s,_) in zip(bids,asks):
                if bid<ask: break
                price=(bid+ask)//2
                self.coins[b]-=price; self.coins[s]+=price
                if g==TOOL:
                    charges=self.charges[s]
                    self.charges[b]=charges; self.charges[s]=0
                    self.tool_origin[b]=self.tool_origin.pop(s,s)
                    self.tool_serial[b]=self.tool_serial.pop(s)
                    self.transfers.append(dict(tick=now,buyer=b,seller=s,price=price,charges=charges,maker=self.tool_origin[b],tool_serial=self.tool_serial[b]))
                else:
                    self.agents[b].inventory[g]+=1; self.agents[s].inventory[g]-=1
                    if g==Resource.STONE:
                        # Purchased-first attribution; resold purchased units leave the stock.
                        self.stone_purchase_stock[b]+=1
                        self.stone_purchase_stock[s]=max(0,self.stone_purchase_stock[s]-1)
                name=g.value if isinstance(g,Resource) else g
                self.last_price[g]=price; self.ledger.append(Transaction(now,b,s,name,price))
                self.traded_by_agent[b]+=1; self.traded_by_agent[s]+=1
                if g in NEW_GOODS:
                    self.new_buys[b,g]+=1; self.new_sales[s,g]+=1
                del self.pending[b]; del self.pending[s]; self.order_events['matched']+=2
        self._quotes()
        before={i:self.crafts[i] for i in self._craft_this_tick}
        users={i:(self.tool_uses[i],sum(self.tool_bonus[i,g] for g in GOODS)) for i,a in actions.items()
               if a==Action.GATHER and self.charges[i] and self.tool_origin.get(i,i)!=i}
        self._produce(actions)
        for i,n in before.items():
            if self.crafts[i]>n:
                self.tool_origin[i]=i
                self.tool_serial[i]=f'{i}:{self.crafts[i]}'
                if self.stone_purchase_stock[i]>0:
                    self.stone_purchase_stock[i]-=1; self.purchased_stone_crafted[i]+=1
        for i,(uses,bonus) in users.items():
            self.external_uses[i]+=self.tool_uses[i]-uses
            self.external_bonus[i]+=sum(self.tool_bonus[i,g] for g in GOODS)-bonus

    def metrics(self):
        m=super().metrics()
        m.update(stone_trades=sum(self.new_buys[i,Resource.STONE] for i in self.initial_ids),tool_trades=len(self.transfers),
            unique_tools_traded=len({t['tool_serial'] for t in self.transfers}),charges_transferred=sum(t['charges'] for t in self.transfers),external_tool_uses=sum(self.external_uses.values()),
            external_tool_bonus=sum(self.external_bonus.values()),purchased_stone_crafted=sum(self.purchased_stone_crafted.values()),
            tool_buyers=sum(self.new_buys[i,TOOL]>0 for i in self.initial_ids),tool_sellers=sum(self.new_sales[i,TOOL]>0 for i in self.initial_ids),
            stone_buyers=sum(self.new_buys[i,Resource.STONE]>0 for i in self.initial_ids),stone_sellers=sum(self.new_sales[i,Resource.STONE]>0 for i in self.initial_ids),
            food_trades=m['food_trades'],wood_trades=m['wood_trades'],
            external_tool_users=sum(n>0 for n in self.external_uses.values()))
        return m

    def agent_rows(self):
        rows=super().agent_rows()
        for r in rows:
            i=r['agent_id']
            r.update(stone_bought=self.new_buys[i,Resource.STONE],stone_sold=self.new_sales[i,Resource.STONE],
                tools_bought=self.new_buys[i,TOOL],tools_sold=self.new_sales[i,TOOL],external_tool_uses=self.external_uses[i],
                external_tool_bonus=self.external_bonus[i],purchased_stone_crafted=self.purchased_stone_crafted[i])
        return rows

class FourGoodModel(ManufacturingModel):
    def __init__(self,base):
        nn.Module.__init__(self)
        self.aware=base.aware
        self.encoder,self.actor,self.critic=copy.deepcopy(base.encoder),copy.deepcopy(base.actor),copy.deepcopy(base.critic)
        old=self.encoder[0]; new=nn.Linear(old.in_features+EXTRA_FEATURES,old.out_features)
        actor=nn.Linear(self.actor.in_features,len(ACTIONS)); n=len(OLD_ACTIONS)
        with torch.no_grad():
            new.weight.zero_(); new.weight[:,:old.in_features].copy_(old.weight); new.bias.copy_(old.bias)
            actor.weight.zero_(); actor.bias.fill_(-3.)
            actor.weight[:n].copy_(self.actor.weight); actor.bias[:n].copy_(self.actor.bias)
        self.encoder[0]=new; self.actor=actor
    def forward(self,x):
        n=len(ACTIONS); h=self.encoder(x[...,:-n]); return self.actor(h).masked_fill(x[...,-n:]<.5,-1e9),self.critic(h).squeeze(-1)

def observations(w,model):
    ids,x=order_observations(w,model.aware); n=len(OLD_ACTIONS)-1
    old_features=x[:,:-n]; old_mask=x[:,-n:]
    personal=x.new_tensor([[w.experience(i,g) for g in GOODS]+[w.charges[i]/DURABILITY] for i in ids]).reshape(len(ids),3)
    craft=x.new_tensor([[float(w.can_craft(i))] for i in ids]).reshape(len(ids),1)
    best=w.last_asks[TOOL]
    offered=[w.charges[i]/DURABILITY for i,(s,g,p,t) in w.pending.items() if s=='sell' and g==TOOL and p==best]
    common=[v/max(PRICES[g]) for g in NEW_GOODS for v in (w.last_price[g],w.last_bids[g],w.last_asks[g])]
    extra=x.new_tensor([common+[float(i in w.pending and w.pending[i][1]==g) for g in NEW_GOODS]+[sum(offered)/len(offered) if offered else 0.] for i in ids]).reshape(len(ids),EXTRA_FEATURES)
    if w.market_mode=='personal': extra.zero_()
    mask=x.new_tensor([[float(w.economy.trade_enabled and w._valid(i,s,g,p)) for s,g,p in EXTRA_ORDERS.values()] for i in ids]).reshape(len(ids),len(EXTRA_ORDERS))
    full=torch.cat((old_mask,craft,mask),dim=-1)
    for j,i in enumerate(ids):
        pending=w.redundant_order(i)
        if pending is not None: full[j,ORDER_INDEX[pending]]=0
    return ids,torch.cat((old_features,personal,extra,full),dim=-1)

def load_model(path):
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data['schema']!=SCHEMA: return FourGoodModel(load_personal(path)).eval()
    if data['actions']!=[a.value for a in ACTIONS]: raise ValueError('Incompatible actions')
    from .skills import SkillModel
    from .economy_f import OrderActorCritic
    from .economy_neural import EconomyActorCritic
    net=FourGoodModel(ManufacturingModel(SkillModel(OrderActorCritic(EconomyActorCritic(),data['aware']))))
    net.load_state_dict(data['model']); return net.eval()

def save_model(model,path,**metadata):
    torch.save(dict(schema=SCHEMA,actions=[a.value for a in ACTIONS],aware=model.aware,model=model.state_dict(),metadata=metadata),path)

class FourGoodTrainer(ManufacturingTrainer):
    def __init__(self,a):
        torch.manual_seed(a.seed)
        self.model = load_model(a.warm_start).train()
        self.reference=copy.deepcopy(self.model).eval().requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=a.lr,eps=1e-5)
        self.a=a; self.horizon=a.horizon; self.entropy=a.entropy; self.beta=a.beta; self.gae_lambda=a.gae_lambda
        self.episode,self.completed,self.last_kl=0,[],0.; self.world=self.new_world()

    def new_world(self):
        a=self.a
        return FourGoodWorld(WorldConfig(seed=a.seed+self.episode,population=a.agents),a.mode,a.ttl,True,a.half,a.bonus)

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
    return old_configuration(a)|dict(stone_prices=PRICES[Resource.STONE],tool_prices=PRICES[TOOL],new_action_bias=-3.)

def train(a):
    t=FourGoodTrainer(a); fresh(a.out)
    cfg=configuration(a)|dict(reference_sha256=hashlib.sha256(a.warm_start.read_bytes()).hexdigest())
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2))
    keys=('neural_survival','neural_mean_lifetime','trades','stone_gathered','tools_crafted','tool_uses','food_tool_bonus','wood_tool_bonus','stone_trades','tool_trades','external_tool_uses','purchased_stone_crafted')
    with (a.out/'training.csv').open('w',newline='') as f,(a.out/'episodes.jsonl').open('w') as ef:
        wr=csv.writer(f); wr.writerow(['update','samples','episodes',*['recent_'+k for k in keys],'loss','policy_loss','value_loss','entropy','reference_kl'])
        for u in range(1,a.updates+1):
            before=len(t.completed); rows=t.collect(a.rollout); loss=t.update(rows)
            for m in t.completed[before:]: ef.write(json.dumps({'update':u,**m})+'\n')
            ef.flush(); recent=t.completed[-10:]
            record=[u,len(rows),len(t.completed),*[sum(m[k] for m in recent)/len(recent) if recent else None for k in keys],*loss,t.last_kl]
            wr.writerow(record); f.flush()
            if u==1 or u%10==0 or u==a.updates: print(a.mode,u,record[3:15],flush=True)
            if u%a.save_every==0 or u==a.updates:
                for name in (f'update-{u:04d}.pt','latest.pt'): save_model(t.model,a.out/name,**cfg,update=u)



NEW_FIELDS=('stone_trades','tool_trades','unique_tools_traded','charges_transferred','external_tool_uses','external_tool_bonus','purchased_stone_crafted','tool_buyers','tool_sellers','stone_buyers','stone_sellers','food_trades','wood_trades','external_tool_users')
def flat(w):
    r=old_flat(w); m=w.metrics(); r.update({k:m[k] for k in NEW_FIELDS})
    if r['trades']!=sum(r[g+'_trades'] for g in ('food','wood','stone','tool')): raise RuntimeError('Trade accounting mismatch')
    if not 0<=r['external_tool_bonus']<=r['external_tool_uses']<=r['tool_uses']: raise RuntimeError('External tool use accounting mismatch')
    if not 0<=r['purchased_stone_crafted']<=r['tools_crafted']: raise RuntimeError('Stone purchase attribution mismatch')
    return r

def run_horizons(seed,horizons,agents,net,mode,ttl,trade,half,bonus):
    w=FourGoodWorld(WorldConfig(seed=seed,population=agents),mode,ttl,trade,half,bonus)
    rng=torch.Generator().manual_seed(seed+100000)
    for h in sorted(horizons):
        while w.tick<h and w.agents:
            with torch.no_grad():
                ids,x=observations(w,net); w.masked_opportunities+=sum(w.redundant_order(i) is not None for i in ids)
                idx=torch.multinomial(net(x)[0].softmax(-1),1,generator=rng).squeeze(-1)
            w.step({i:ACTIONS[j] for i,j in zip(ids,idx.tolist())})
        r=flat(w); check_accounting(r)
        yield h,r,w.agent_rows(),list(w.transfers) if h==max(horizons) else []


def evaluate(a):
    cases=[(label,load_model(Path(p)),mode) for label,p,mode in a.case]
    fresh(a.out); (a.out/'config.json').write_text(json.dumps(configuration(a)|dict(checkpoint_sha256={label:hashlib.sha256(Path(p).read_bytes()).hexdigest() for label,p,_ in a.case}),indent=2))
    rows=[]
    with (a.out/'raw.csv').open('w',newline='') as rf,(a.out/'agents.csv').open('w',newline='') as af, (a.out/'tool_transfers.csv').open('w',newline='') as tf:
        rw=aw=None
        tw=csv.DictWriter(tf,fieldnames=['policy','mode','trade_enabled','seed','horizon','tick','buyer','seller','price','charges','maker','tool_serial']); tw.writeheader()
        for label,net,mode in cases:
            for trade in ([True,False] if a.ablate else [True]):
                for seed in a.seeds:
                    for h,r,people,transfers in run_horizons(seed,a.horizons,a.agents,net,mode,a.ttl,trade,a.half,a.bonus):
                        prefix=dict(policy=label,mode=mode,trade_enabled=trade,seed=seed,horizon=h)
                        row=prefix|r|dict(crafters=sum(p['tools_crafted']>0 for p in people),miners=sum(p['stone_gathered']>0 for p in people))
                        rows.append(row)
                        if rw is None: rw=csv.DictWriter(rf,fieldnames=list(row)); rw.writeheader()
                        rw.writerow(row); rf.flush()
                        for p in people:
                            entry=prefix|p
                            if aw is None: aw=csv.DictWriter(af,fieldnames=list(entry)); aw.writeheader()
                            aw.writerow(entry)
                        tw.writerows(prefix|t for t in transfers); tf.flush()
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
    t.add_argument('--mode',choices=MODES,default='market'); t.add_argument('--warm-start',type=Path,required=True)
    for k,v in [('seed',29000),('horizon',1000),('rollout',128),('updates',100),('save-every',25)]: t.add_argument('--'+k,type=int,default=v)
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
