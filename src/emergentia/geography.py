"""Phase 6G: frozen-policy diagnostic of regional resource concentration."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from random import Random
import torch
from .economy_b import fresh, write_csv
from .four_goods import FourGoodWorld, ACTIONS, observations, load_model, flat, configuration, MODES
from .manufacturing import check_accounting
from .model import Resource, WorldConfig

LAYOUTS = ('dispersed', 'regional')
JITTER = .35

def regionalise(w):
    """Permute resource-bearing tiles only; water, empty cells and spawns stay put."""
    if w.tick or any(w.total_gathered.values()):
        raise ValueError('Regionalisation is only allowed at initialisation')
    rng = Random(w.config.seed + 671923)
    axis = rng.randrange(2)
    extent = (w.config.width, w.config.height)[axis]
    goods = list(Resource); rng.shuffle(goods)
    positions = sorted(p for p,t in w.tiles.items() if t.resource is not None)
    ranked = sorted(positions, key=lambda p:p[axis]+rng.uniform(-JITTER/2,JITTER/2)*extent)
    tiles = sorted((w.tiles[p] for p in positions),key=lambda t:goods.index(t.resource))
    for p,t in zip(ranked,tiles): w.tiles[p]=t
    return axis, [g.value for g in goods]


def separation(w):
    """Mean Manhattan distance from each food tile to nearest wood tile and reverse.
    Geometry statistic, not pathfinding distance; computed once at initialisation.
    """
    f=[p for p,t in w.tiles.items() if t.resource==Resource.FOOD]
    z=[p for p,t in w.tiles.items() if t.resource==Resource.WOOD]
    if not f or not z: raise ValueError('Both food and wood required')
    def mean(a,b):
        return sum(min(abs(x-u)+abs(y-v) for u,v in b) for x,y in a)/len(a)
    return (mean(f,z)+mean(z,f))/2


class RegionalWorld(FourGoodWorld):
    def __init__(self,config,mode='market',layout='dispersed',ttl=12,trade=True,half=25,bonus=1.):
        if layout not in LAYOUTS: raise ValueError('Unknown layout')
        super().__init__(config,mode,ttl,trade,half,bonus)
        self.layout=layout
        self.region_axis,self.region_order=regionalise(self) if layout=='regional' else (None,[])
        self.initial_stone=sum(t.quantity for t in self.tiles.values() if t.resource==Resource.STONE)
        self.initial_separation=separation(self)


def persistent(people,minimum):
    """Among surviving agents: latest 3 complete windows, >=80% same good."""
    eligible=focused=0
    for p in people:
        if not p['alive']: continue
        windows=json.loads(p['food_wood_window_actions'])[-3:]
        if len(windows)!=3 or any(sum(x)<minimum for x in windows): continue
        eligible+=1
        focused+=int(any(all(5*x[j]>=4*sum(x) for x in windows) for j in (0,1)))
    return eligible,focused


def run_horizons(seed,horizons,agents,net,mode,layout,ttl,half,bonus,trade=True):
    w=RegionalWorld(WorldConfig(seed=seed,population=agents),mode,layout,ttl,trade,half,bonus)
    rng=torch.Generator().manual_seed(seed+100000)
    for h in sorted(horizons):
        while w.tick<h and w.agents:
            with torch.no_grad():
                ids,x=observations(w,net)
                w.masked_opportunities+=sum(w.redundant_order(i) is not None for i in ids)
                idx=torch.multinomial(net(x)[0].softmax(-1),1,generator=rng).squeeze(-1)
            w.step({i:ACTIONS[j] for i,j in zip(ids,idx.tolist())})
        r=flat(w); check_accounting(r)
        if r['world_stone']+r['stone_gathered']!=w.initial_stone:
            raise RuntimeError('World stone accounting mismatch')
        people=w.agent_rows()
        r.update(crafters=sum(p['tools_crafted']>0 for p in people),miners=sum(p['stone_gathered']>0 for p in people),
            external_users_no_craft=sum(p['external_tool_uses']>0 and not p['tools_crafted'] for p in people),
            purchased_stone_crafters_no_mining=sum(p['purchased_stone_crafted']>0 and not p['stone_gathered'] for p in people),
            mixed_alive=sum(p['alive'] and p['action_class']=='mixed' for p in people),
            initial_separation=w.initial_separation)
        for n in (3,5,10):
            r[f'eligible_{n}'],r[f'persistent_{n}']=persistent(people,n)
        yield h,r,people,list(w.transfers) if h==max(horizons) else []


def evaluate(a):
    cases=[(label,load_model(Path(p)),mode) for label,p,mode in a.case]
    fresh(a.out)
    cfg=configuration(a)|dict(jitter_fraction=JITTER,layout_rule='resource tiles permuted along random axis; random good order',
        checkpoint_sha256={label:hashlib.sha256(Path(p).read_bytes()).hexdigest() for label,p,_ in a.case}, frozen=True)
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    rows=[]; trades=(True,False) if getattr(a,"ablate",False) else (True,); total=len(cases)*len(a.layouts)*len(a.seeds)*len(trades); completed=0
    with (a.out/'raw.csv').open('w',newline='',encoding='utf-8') as rf, (a.out/'agents.csv').open('w',newline='',encoding='utf-8') as af, (a.out/'tool_transfers.csv').open('w',newline='',encoding='utf-8') as tf:
        rw=aw=None
        keys=('policy','mode','layout','trade_enabled','seed','horizon')
        tw=csv.DictWriter(tf,fieldnames=[*keys,'tick','buyer','seller','price','charges','maker','tool_serial']);tw.writeheader()
        for label,net,mode in cases:
            for layout in a.layouts:
                for trade in trades:
                    for seed in a.seeds:
                        for h,r,people,transfers in run_horizons(seed,a.horizons,a.agents,net,mode,layout,a.ttl,a.half,a.bonus,trade):
                            prefix=dict(policy=label,mode=mode,layout=layout,trade_enabled=trade,seed=seed,horizon=h)
                            row=prefix|r;rows.append(row)
                            if rw is None: rw=csv.DictWriter(rf,fieldnames=list(row));rw.writeheader()
                            rw.writerow(row);rf.flush()
                            for person in people:
                                entry=prefix|person
                                if aw is None:aw=csv.DictWriter(af,fieldnames=list(entry));aw.writeheader()
                                aw.writerow(entry)
                            af.flush();tw.writerows(prefix|t for t in transfers);tf.flush()
                        completed+=1
                        print(f'{completed}/{total} {label} {layout} trade={trade} seed={seed} survivors={r["population"]} stone={r["stone_trades"]} tools={r["tool_trades"]}',flush=True)
    keys=('policy','mode','layout','trade_enabled','horizon'); summary=[]
    for key in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        g=[r for r in rows if tuple(r[k] for k in keys)==key]
        totals={k:sum(r[k] for r in g) for k in g[0] if k not in keys+('seed','initial_separation')}
        summary.append(dict(zip(keys,key))|dict(worlds=len(g),survival=totals['population']/totals['initial_population'],
            mean_lifetime=totals['agent_ticks']/totals['initial_population'],mean_initial_separation=sum(r['initial_separation'] for r in g)/len(g))|totals)
    write_csv(a.out/'summary.csv',summary)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True);e=sub.add_parser('evaluate')
    e.add_argument('--case',nargs=3,action='append',required=True,metavar=('LABEL','CHECKPOINT','MODE'))
    e.add_argument('--layouts',nargs='+',choices=LAYOUTS,default=list(LAYOUTS))
    e.add_argument('--seeds',type=int,nargs='+',required=True);e.add_argument('--horizons',type=int,nargs='+',default=[1000,2000])
    e.add_argument('--agents',type=int,default=20);e.add_argument('--ttl',type=int,default=12);e.add_argument('--half',type=int,default=25);e.add_argument('--bonus',type=float,default=1.)
    e.add_argument('--out',type=Path,required=True);e.add_argument('--ablate',action='store_true',help='Evaluate trade on and off on the same seeds')
    a=p.parse_args();torch.set_num_threads(1)
    if a.agents<2 or a.agents%2 or min(a.ttl,a.half,*a.horizons)<1 or not 0<=a.bonus<=2 or any(m not in MODES for _,_,m in a.case) or any(len(x)!=len(set(x)) for x in (a.seeds,a.horizons,a.layouts,[l for l,_,_ in a.case])):p.error('Invalid evaluation settings')
    evaluate(a)

if __name__=='__main__':main()
