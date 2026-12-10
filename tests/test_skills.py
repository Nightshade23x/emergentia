import csv
from argparse import Namespace
import math
import torch
from emergentia.economy import GOODS, ECON_ACTIONS
from emergentia.economy_f import OrderActorCritic, save_order
from emergentia.economy_neural import EconomyActorCritic
from emergentia.model import Action, Resource, WorldConfig
from emergentia.production import run_horizons as old_run
from emergentia.skills import SkillWorld, SkillModel, observations, run_horizons, SkillTrainer, train, evaluate, load_model


def test_control_regression():
    torch.set_num_threads(1)
    net=OrderActorCritic(EconomyActorCritic(),True)
    for trade in (True,False):
        for (_,old,people),(_,new,updated) in zip(old_run(42,[40,200],4,net,'generalist',12,trade),run_horizons(42,[40,200],4,net,'control',12,trade,25,1.)):
            assert all(new[k]==v for k,v in old.items())
            assert all(all(b[k]==v for k,v in a.items()) for a,b in zip(people,updated))


def test_bonus_conservation_and_death():
    w=SkillWorld(WorldConfig(seed=42,population=4),'skills',bonus=2.)
    a=w.agents[0]; occupied={x.position for x in w.agents.values()}
    a.position=next(p for p,t in w.tiles.items() if p not in occupied and t.resource==Resource.FOOD)
    tile=w.tiles[a.position]; tile.quantity=3
    w.harvest[0,Resource.FOOD]=25 # 2*0.5 = exactly one bonus unit
    a.hunger=100; a.health=1
    r=w.step({0:Action.GATHER})
    assert 0 in r.deaths and r.gathered[Resource.FOOD]==2
    assert w.lost_inventory[Resource.FOOD]==2 and w.total_gathered[Resource.FOOD]==2
    assert tile.quantity==1 and w.extra_harvest[0,Resource.FOOD]==1
    assert w.harvest[0,Resource.FOOD]==26
    assert w.window_harvest[0,0,Resource.FOOD]==1


def test_cap_and_zero_experience():
    w=SkillWorld(WorldConfig(seed=42,population=4),'skills',bonus=2.)
    a=w.agents[0]; occupied={x.position for x in w.agents.values()}
    a.position=next(p for p,t in w.tiles.items() if p not in occupied and t.resource==Resource.WOOD)
    tile=w.tiles[a.position]; tile.quantity=3
    assert w.step({0:Action.GATHER}).gathered[Resource.WOOD]==1
    w.harvest[0,Resource.WOOD]=100; tile.quantity=1
    assert w.step({0:Action.GATHER}).gathered[Resource.WOOD]==1
    assert tile.quantity==0 and w.extra_harvest[0,Resource.WOOD]==0


def test_windows_and_action_output_differ():
    w=SkillWorld(WorldConfig(seed=42,population=4),'skills')
    w.lived_ticks[0]=600; w.harvest[0,Resource.FOOD]=30; w.harvest[0,Resource.WOOD]=9
    w.extra_harvest[0,Resource.FOOD]=15
    for j in range(3):
        w.window_harvest[0,j,Resource.FOOD]=8; w.window_harvest[0,j,Resource.WOOD]=2
    r=w.agent_rows()[0]
    assert r['action_class']=='mixed' and r['production_class']=='food_focused'
    assert r['persistent_class']=='food_focused'
    w.window_harvest[0,2,Resource.WOOD]=8
    assert w.agent_rows()[0]['persistent_class']=='not_persistent'


def test_expansion_and_training(tmp_path):
    torch.set_num_threads(1)
    base=OrderActorCritic(EconomyActorCritic(),True); p=tmp_path/'base.pt'; save_order(base,p)
    for mode in ('control','skills'):
        a=Namespace(warm_start=p,seed=42,agents=4,horizon=20,ttl=12,half=25,bonus=1.,mode=mode,lr=1e-4,entropy=.02,beta=1.,gae_lambda=.98,out=tmp_path/mode,updates=2,rollout=20,save_every=1,command='train')
        t=SkillTrainer(a); _,x=observations(t.world,base); _,y=observations(t.world,t.model)
        assert torch.allclose(base(x)[0],t.model(y)[0],atol=1e-5)
        ref={k:v.clone() for k,v in t.reference.state_dict().items()}
        rows=t.collect(40); assert t.episode==2 and not t.world.harvest
        assert all(r['obs'][-len(ECON_ACTIONS)+r['action'].item()]==1 for r in rows)
        assert all(math.isfinite(x) for x in t.update(rows))
        assert all(torch.equal(v,t.reference.state_dict()[k]) for k,v in ref.items())
        train(a); assert isinstance(load_model(a.out/'latest.pt'),SkillModel)
    e=Namespace(case=[('control',str(tmp_path/'control/latest.pt'),'control'),('skills',str(tmp_path/'skills/latest.pt'),'skills')],agents=4,ttl=12,half=25,bonus=1.,seeds=[43,44],horizons=[20,80],ablate=True,out=tmp_path/'eval',command='evaluate')
    evaluate(e)
    with (e.out/'raw.csv').open() as f: rows=list(csv.DictReader(f))
    with (e.out/'agents.csv').open() as f: people=list(csv.DictReader(f))
    assert len(rows)==16 and len(people)==64
    for r in rows:
        group=[p for p in people if all(p[k]==r[k] for k in ('policy','condition','trade_enabled','seed','horizon'))]
        for good,used in [('food','food_consumed'),('wood','wood_burned')]:
            assert int(r[good+'_gathered'])==sum(int(r[k]) for k in (used,good+'_lost',good+'_inventory'))
            assert int(r[good+'_gathered'])==sum(int(p[good+'_gathered']) for p in group)
            assert int(r[good+'_gathered'])==int(r[good+'_actions'])+int(r[good+'_bonus'])
        assert int(r['money_supply'])==400
        if r['trade_enabled']=='False': assert int(r['trades'])==0
