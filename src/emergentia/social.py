"""Phase 7A: local social perception and encounter/trade network diagnostics.

The world dynamics and available actions remain those of Phase 6. No social reward,
interaction rule, memory policy or identity-specific learned embedding is introduced.
"""
import argparse
import copy
import csv
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import torch
from torch import nn

from .economy import MarketAction
from .economy_b import fresh, write_csv
from .four_goods import ACTIONS, ALL_ORDERS, FourGoodModel, configuration, flat, load_model as load_market, observations as market_observations
from .geography import RegionalWorld, LAYOUTS, persistent
from .manufacturing import CraftAction, ManufacturingModel, DURABILITY, check_accounting
from .model import Action, MOVEMENT, WorldConfig

RADIUS = 2  # Chebyshev radius, same square as the existing local resource sensor.
SLOTS = 4
CATEGORIES = ('unknown', 'move', 'gather', 'consume', 'order', 'craft', 'rest', 'wait')
FEATURES = ('present', 'dx', 'dy', 'health', 'hunger', 'warmth', 'tool_charges') + CATEGORIES
EXTRA = SLOTS * len(FEATURES)
SCHEMA = 'social-perception-v1'


def category(action):
    if action is None: return 'unknown'
    if action in MOVEMENT: return 'move'
    if action == Action.GATHER: return 'gather'
    if action in (Action.EAT, MarketAction.BURN): return 'consume'
    if action in ALL_ORDERS: return 'order'
    if action == CraftAction.CRAFT: return 'craft'
    if action == Action.REST: return 'rest'
    if action == Action.WAIT: return 'wait'
    raise ValueError('Unknown action')


def pair(a, b):
    return (min(a,b), max(a,b))


class SocialWorld(RegionalWorld):
    """Record identities without exposing arbitrary numeric IDs to the policy."""
    def __init__(self, config, mode='market', layout='dispersed', ttl=12, trade=True, half=25, bonus=1.):
        super().__init__(config, mode, layout, ttl, trade, half, bonus)
        self.last_actions = {}
        self.contact_ticks = Counter()
        self.adjacent_ticks = Counter()
        self.encounters = Counter()
        self.previous_contacts = set()
        self.pair_trades = Counter()
        self.local_trades = Counter()
        self.adjacent_trades = Counter()
        self.previously_met_trades = Counter()
        self.contact_agent_ticks = 0
        self.adjacent_agent_ticks = 0

    def nearby(self, aid):
        """Visible IDs ordered by squared distance, then relative y and x."""
        x,y = self.agents[aid].position
        neighbors = []
        for other, a in self.agents.items():
            if other == aid: continue
            dx,dy = a.position[0]-x, a.position[1]-y
            if max(abs(dx),abs(dy)) <= RADIUS:
                neighbors.append((dx*dx+dy*dy,dy,dx,other))
        return [i for _,_,_,i in sorted(neighbors)]

    def step(self, actions):
        # Observe pre-action positions, also the positions at market clearing.
        positions = {i:a.position for i,a in self.agents.items()}
        local,adjacent = set(),set()
        for a,b in combinations(sorted(positions),2):
            x,y = positions[a]; u,v = positions[b]
            dx,dy = abs(x-u),abs(y-v)
            if max(dx,dy)<=RADIUS: local.add((a,b))
            if dx+dy==1: adjacent.add((a,b))
        start = len(self.ledger)
        result = super().step(actions)
        # Only mutate diagnostics after a valid step. First contact this tick
        # does not count as a previously met trade.
        for t in self.ledger[start:]:
            p=pair(t.buyer,t.seller)
            self.pair_trades[p]+=1
            self.local_trades[p]+=int(p in local)
            self.adjacent_trades[p]+=int(p in adjacent)
            self.previously_met_trades[p]+=int(self.contact_ticks[p]>0)
        self.contact_ticks.update(local)
        self.adjacent_ticks.update(adjacent)
        self.encounters.update(local-self.previous_contacts)
        self.previous_contacts=local
        self.contact_agent_ticks+=len({i for p in local for i in p})
        self.adjacent_agent_ticks+=len({i for p in adjacent for i in p})
        # The previous attempted action is a simulated observable signal, not
        # a claim that the action succeeded or that a real agent could see it.
        self.last_actions={i:category(actions.get(i,Action.WAIT)) for i in self.agents}
        return result

    def social_metrics(self):
        contacted={p for p,n in self.contact_ticks.items() if n}
        traded={p for p,n in self.pair_trades.items() if n}
        return dict(contact_pairs=len(contacted),adjacent_pairs=sum(n>0 for n in self.adjacent_ticks.values()),
            contact_pair_ticks=sum(self.contact_ticks.values()),adjacent_pair_ticks=sum(self.adjacent_ticks.values()),
            contact_agent_ticks=self.contact_agent_ticks,adjacent_agent_ticks=self.adjacent_agent_ticks,
            encounter_episodes=sum(self.encounters.values()),repeated_encounter_pairs=sum(n>=2 for n in self.encounters.values()),
            trading_pairs=len(traded),repeated_trading_pairs=sum(n>=2 for n in self.pair_trades.values()),
            trading_pairs_ever_in_contact=len(contacted & traded),local_trades=sum(self.local_trades.values()),
            adjacent_trades=sum(self.adjacent_trades.values()),previously_met_trades=sum(self.previously_met_trades.values()))

    def pair_rows(self):
        for a,b in combinations(sorted(self.initial_ids),2):
            p=(a,b)
            yield dict(agent_a=a,agent_b=b,contact_ticks=self.contact_ticks[p],adjacent_ticks=self.adjacent_ticks[p],
                encounter_episodes=self.encounters[p],trades=self.pair_trades[p],local_trades=self.local_trades[p],
                adjacent_trades=self.adjacent_trades[p],previously_met_trades=self.previously_met_trades[p])


class SocialModel(FourGoodModel):
    """Expand only the input layer; all Phase 6 actions retain their indices."""
    def __init__(self, base):
        nn.Module.__init__(self)
        self.aware=base.aware
        self.encoder,self.actor,self.critic=copy.deepcopy(base.encoder),copy.deepcopy(base.actor),copy.deepcopy(base.critic)
        old=self.encoder[0]; new=nn.Linear(old.in_features+EXTRA,old.out_features)
        with torch.no_grad():
            new.weight.zero_(); new.weight[:,:old.in_features].copy_(old.weight); new.bias.copy_(old.bias)
        self.encoder[0]=new


def observations(w,model,social=True):
    ids,x=market_observations(w,model)
    extra=x.new_zeros((len(ids),EXTRA))
    if social:
        for row,i in enumerate(ids):
            x0,y0=w.agents[i].position
            for slot,j in enumerate(w.nearby(i)[:SLOTS]):
                a=w.agents[j]
                values=[1.,(a.position[0]-x0)/RADIUS,(a.position[1]-y0)/RADIUS,
                        a.health/100,a.hunger/100,w.warmth[j]/100,w.charges[j]/DURABILITY]
                last=w.last_actions.get(j,'unknown')
                values.extend(float(last==c) for c in CATEGORIES)
                extra[row,slot*len(FEATURES):(slot+1)*len(FEATURES)]=x.new_tensor(values)
    n=len(ACTIONS)
    return ids,torch.cat((x[:,:-n],extra,x[:,-n:]),dim=-1)


def save_model(model,path,**metadata):
    torch.save(dict(schema=SCHEMA,actions=[a.value for a in ACTIONS],features=list(FEATURES),slots=SLOTS,radius=RADIUS,
                    aware=model.aware,model=model.state_dict(),metadata=metadata),path)


def load_model(path):
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data['schema']!=SCHEMA: return SocialModel(load_market(path)).eval()
    if (data['actions']!=[a.value for a in ACTIONS] or data['features']!=list(FEATURES)
        or data['slots']!=SLOTS or data['radius']!=RADIUS): raise ValueError('Incompatible social checkpoint')
    from .skills import SkillModel
    from .economy_f import OrderActorCritic
    from .economy_neural import EconomyActorCritic
    net=SocialModel(FourGoodModel(ManufacturingModel(SkillModel(OrderActorCritic(EconomyActorCritic(),data['aware'])))))
    net.load_state_dict(data['model']); return net.eval()


def endpoint(w):
    r=flat(w); check_accounting(r)
    if r['world_stone']+r['stone_gathered']!=w.initial_stone: raise RuntimeError('World stone accounting mismatch')
    if sum(w.pair_trades.values())!=r['trades']: raise RuntimeError('Pair trade accounting mismatch')
    for p,n in w.pair_trades.items():
        if not 0<=w.adjacent_trades[p]<=w.local_trades[p]<=n or not 0<=w.previously_met_trades[p]<=n:
            raise RuntimeError('Contact trade accounting mismatch')
    if not 0<=w.adjacent_agent_ticks<=w.contact_agent_ticks<=r['agent_ticks']: raise RuntimeError('Contact exposure accounting mismatch')
    for p,n in w.contact_ticks.items():
        if not 0<=w.adjacent_ticks[p]<=n or not 0<=w.encounters[p]<=n: raise RuntimeError('Pair exposure mismatch')
    r.update(w.social_metrics(),initial_separation=w.initial_separation)
    people=w.agent_rows()
    for n in (3,5,10):r[f'eligible_{n}'],r[f'persistent_{n}']=persistent(people,n)
    return r


@torch.no_grad()
def run_horizons(seed,horizons,agents,net,layout,ttl,half,bonus,trade=True,social=True):
    w=SocialWorld(WorldConfig(seed=seed,population=agents),'market',layout,ttl,trade,half,bonus)
    rng=torch.Generator().manual_seed(seed+100000)
    for h in sorted(horizons):
        while w.tick<h and w.agents:
            ids,x=observations(w,net,social)
            w.masked_opportunities+=sum(w.redundant_order(i) is not None for i in ids)
            idx=torch.multinomial(net(x)[0].softmax(-1),1,generator=rng).squeeze(-1)
            w.step({i:ACTIONS[j] for i,j in zip(ids,idx.tolist())})
        yield h,endpoint(w),list(w.pair_rows())


def evaluate(a):
    cases=[(label,load_model(Path(p)),layout) for label,p,layout in a.case]
    fresh(a.out)
    cfg=configuration(a)|dict(schema=SCHEMA,social_features=list(FEATURES),slots=SLOTS,radius=RADIUS,
        checkpoint_sha256={label:hashlib.sha256(Path(p).read_bytes()).hexdigest() for label,p,_ in a.case},
        frozen=True,contact_definition='pre-action Chebyshev distance <=2',adjacency_definition='pre-action Manhattan distance =1',
        encounters_definition='consecutive contact interval, new episode after a gap')
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    rows=[]; total=len(cases)*len(a.seeds); completed=0
    with (a.out/'raw.csv').open('w',newline='',encoding='utf-8') as rf,(a.out/'pairs.csv').open('w',newline='',encoding='utf-8') as pf:
        rw=pw=None
        for label,net,layout in cases:
            for seed in a.seeds:
                for h,r,pairs in run_horizons(seed,a.horizons,a.agents,net,layout,a.ttl,a.half,a.bonus):
                    prefix=dict(policy=label,layout=layout,seed=seed,horizon=h)
                    row=prefix|r;rows.append(row)
                    if rw is None:rw=csv.DictWriter(rf,fieldnames=list(row));rw.writeheader()
                    rw.writerow(row);rf.flush()
                    for p in pairs:
                        entry=prefix|p
                        if pw is None:pw=csv.DictWriter(pf,fieldnames=list(entry));pw.writeheader()
                        pw.writerow(entry)
                    pf.flush()
                completed+=1
                print(f'{completed}/{total} {label} {layout} seed={seed} survivors={r["population"]} contact_pairs={r["contact_pairs"]} trades={r["trades"]}',flush=True)
    keys=('policy','layout','horizon');summary=[]
    for key in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        g=[r for r in rows if tuple(r[k] for k in keys)==key]
        sums={k:sum(r[k] for r in g) for k in g[0] if k not in keys+('seed','initial_separation')}
        ratio=lambda n,d:sums[n]/sums[d] if sums[d] else 0.
        summary.append(dict(zip(keys,key))|dict(worlds=len(g),survival=ratio('population','initial_population'),
            mean_lifetime=ratio('agent_ticks','initial_population'),contact_fraction=ratio('contact_agent_ticks','agent_ticks'),
            adjacent_fraction=ratio('adjacent_agent_ticks','agent_ticks'),local_trade_fraction=ratio('local_trades','trades'),
            adjacent_trade_fraction=ratio('adjacent_trades','trades'),previously_met_trade_fraction=ratio('previously_met_trades','trades'),
            mean_initial_separation=sum(r['initial_separation'] for r in g)/len(g))|sums)
    write_csv(a.out/'summary.csv',summary)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True);e=sub.add_parser('evaluate')
    e.add_argument('--case',nargs=3,action='append',required=True,metavar=('LABEL','CHECKPOINT','LAYOUT'))
    e.add_argument('--seeds',type=int,nargs='+',required=True);e.add_argument('--horizons',type=int,nargs='+',default=[1000,2000])
    e.add_argument('--agents',type=int,default=20);e.add_argument('--ttl',type=int,default=12);e.add_argument('--half',type=int,default=25)
    e.add_argument('--bonus',type=float,default=1.);e.add_argument('--out',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    if (a.agents<2 or a.agents%2 or min(a.ttl,a.half,*a.horizons)<1 or min(a.seeds)<0 or not 0<=a.bonus<=2
        or any(l not in LAYOUTS for _,_,l in a.case) or any(len(x)!=len(set(x)) for x in (a.seeds,a.horizons,[l for l,_,_ in a.case]))):p.error('Invalid settings')
    evaluate(a)

if __name__=='__main__':main()
