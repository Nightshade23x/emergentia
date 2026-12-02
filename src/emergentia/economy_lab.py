"""Run or evaluate a Phase 5 society, with optional graphical viewer."""
import argparse, csv, json
from dataclasses import asdict
from pathlib import Path
import torch
from .economy import EconomyWorld, EconomyConfig, MarketBenchmark
from .economy_neural import EconomyNeuralPolicy, load_economy
from .model import WorldConfig

def run(seed,steps,agents,model=None,trade=True,specialised=True,render=False,speed=15):
    world=EconomyWorld(WorldConfig(seed=seed,population=agents),EconomyConfig(trade_enabled=trade,specialised=specialised))
    policy=EconomyNeuralPolicy(model,seed+100000) if model is not None else MarketBenchmark(seed+100000)
    if render:
        from .viewer import run_viewer
        run_viewer(world,policy,speed)
    else:
        for _ in range(steps):
            if not world.agents: break
            world.step(policy.choose_actions(world))
    return world

def write_csv(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def evaluate(a):
    if a.out.exists() and any(a.out.iterdir()): raise SystemExit('Choose an empty output directory')
    a.out.mkdir(parents=True,exist_ok=True)
    model=load_economy(a.checkpoint)
    rows=[]; ledger=[]
    for seed in a.seeds:
        for label,net in [('benchmark',None),('neural',model)]:
            for trade in (True,False):
                w=run(seed,a.steps,a.agents,net,trade,not a.unrestricted)
                m=w.metrics(); row=dict(policy=label,trade_enabled=trade,seed=seed,ticks=w.tick,initial_population=a.agents,survivors=m['population'],agent_ticks=m['agent_ticks'],trades=m['trades'],food_trades=m['food_trades'],wood_trades=m['wood_trades'],traded_agents=m['traded_agents'],volume_coins=m['volume_coins'],cash_gini=m['cash_gini'],food_consumed=m['total_consumed_food'],wood_burned=m['wood_burned'],money_supply=m['money_supply'],cold_deaths=m['cold_deaths'])
                rows.append(row)
                ledger.extend(dict(policy=label,trade_enabled=trade,seed=seed,**asdict(t)) for t in w.ledger)
                print(f'{label} | trade={trade} | seed={seed} | survivors={m["population"]}/{a.agents} | trades={m["trades"]}',flush=True)
    write_csv(a.out/'raw.csv',rows,list(rows[0])); write_csv(a.out/'transactions.csv',ledger,['policy','trade_enabled','seed','tick','buyer','seller','good','price'])
    summary=[]
    for label in ('benchmark','neural'):
        for trade in (True,False):
            group=[r for r in rows if r['policy']==label and r['trade_enabled']==trade]
            total=lambda k:sum(r[k] for r in group)
            ginis=[r['cash_gini'] for r in group if r['cash_gini'] is not None]
            summary.append(dict(policy=label,trade_enabled=trade,worlds=len(group),initial_population=total('initial_population'),survivors=total('survivors'),survival_fraction=total('survivors')/total('initial_population'),mean_lifetime=total('agent_ticks')/total('initial_population'),trades=total('trades'),food_trades=total('food_trades'),wood_trades=total('wood_trades'),mean_traded_agents=total('traded_agents')/len(group),volume_coins=total('volume_coins'),mean_cash_gini=sum(ginis)/len(ginis) if ginis else None,gini_defined_worlds=len(ginis),food_consumed=total('food_consumed'),wood_burned=total('wood_burned')))
    write_csv(a.out/'summary.csv',summary,list(summary[0]))
    (a.out/'config.json').write_text(json.dumps({'checkpoint':str(a.checkpoint),'steps':a.steps,'agents':a.agents,'seeds':a.seeds,'specialised':not a.unrestricted},indent=2))
    print('Saved',a.out/'summary.csv',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    for name in ('run','evaluate'):
        s=sub.add_parser(name); s.add_argument('--checkpoint',type=Path,required=name=='evaluate'); s.add_argument('--agents',type=int,default=20); s.add_argument('--steps',type=int,default=1000); s.add_argument('--unrestricted',action='store_true')
        if name=='run':
            s.add_argument('--seed',type=int,default=40100); s.add_argument('--no-trade',action='store_true'); s.add_argument('--render',action='store_true'); s.add_argument('--speed',type=int,default=15)
        else:
            s.add_argument('--seeds',type=int,nargs='+',default=list(range(40100,40110))); s.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); torch.set_num_threads(1)
    if min(a.agents,a.steps)<1 or (a.command=='run' and a.speed<1): p.error('Positive counts required')
    if a.command=='evaluate': evaluate(a)
    else:
        w=run(a.seed,a.steps,a.agents,load_economy(a.checkpoint) if a.checkpoint else None,not a.no_trade,not a.unrestricted,a.render,a.speed)
        print(json.dumps(w.metrics(),indent=2))
if __name__=='__main__': main()
