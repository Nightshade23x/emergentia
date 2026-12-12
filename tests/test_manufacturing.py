import csv
from argparse import Namespace
import torch
from emergentia.model import Action, Resource, WorldConfig
from emergentia.economy import ECON_ACTIONS
from emergentia.economy_f import OrderActorCritic
from emergentia.economy_neural import EconomyActorCritic
from emergentia.skills import SkillWorld, SkillModel, save_model as save_skill, observations as skill_obs
from emergentia.manufacturing import (ManufacturingWorld, ManufacturingModel, CraftAction, ACTIONS, DURABILITY, observations, flat, check_accounting, train, evaluate, load_model)


def place(w, aid, good):
    a=w.agents[aid]; a.position=next(p for p,t in w.tiles.items() if t.resource==good and p not in {x.position for i,x in w.agents.items() if i!=aid})
    return w.tiles[a.position]


def gather(w,aid,good):
    place(w,aid,good); return w.step({aid:Action.GATHER})


def craft(w):
    gather(w,0,Resource.STONE); gather(w,0,Resource.WOOD); gather(w,0,Resource.WOOD)
    assert w.can_craft(0); w.step({0:CraftAction.CRAFT}); assert w.charges[0]==DURABILITY


def test_recipe_and_tool_wear():
    w=ManufacturingWorld(WorldConfig(seed=42,population=4),bonus=0.)
    w.step({0:CraftAction.CRAFT}); assert not w.crafts[0]
    craft(w); assert w.agents[0].inventory[Resource.WOOD]==0 and w.agents[0].inventory[Resource.STONE]==0
    assert not w.can_craft(0)
    tile=place(w,0,Resource.FOOD); tile.quantity=1
    assert w.step({0:Action.GATHER}).gathered[Resource.FOOD]==1
    assert w.charges[0]==DURABILITY-1
    for _ in range(DURABILITY-1):
        tile=place(w,0,Resource.FOOD); tile.quantity=2
        assert w.step({0:Action.GATHER}).gathered[Resource.FOOD]==2
    assert w.broken[0]==1 and w.charges[0]==0
    assert w.tool_bonus[0,Resource.FOOD]==DURABILITY-1
    check_accounting(flat(w))


def test_tool_loss_on_death():
    w=ManufacturingWorld(WorldConfig(seed=42,population=4),bonus=0.)
    craft(w); tile=place(w,0,Resource.FOOD); tile.quantity=2
    w.agents[0].hunger=100; w.agents[0].health=1
    r=w.step({0:Action.GATHER})
    assert 0 in r.deaths and r.gathered[Resource.FOOD]==2
    assert w.tools_lost[0]==1 and w.charges_lost[0]==DURABILITY-1
    check_accounting(flat(w))


def test_control_regression_and_expansion():
    torch.set_num_threads(1)
    cfg=WorldConfig(seed=42,population=4)
    old=SkillWorld(cfg,'skills'); w=ManufacturingWorld(cfg,'control')
    base=SkillModel(OrderActorCritic(EconomyActorCritic(),True)); net=ManufacturingModel(base)
    for _ in range(80):
        ids,x=skill_obs(old,base); ids2,y=observations(w,net)
        assert ids==ids2 and torch.allclose(base(x)[0],net(y)[0][:,:-1],atol=1e-5)
        assert torch.all(y[:,-1]==0)
        if not ids: break
        acts={i:ECON_ACTIONS[j] for i,j in zip(ids,base(x)[0].argmax(-1).tolist())}
        assert old.step(acts)==w.step(acts)
    assert all(w.metrics()[k]==v for k,v in old.metrics().items())
    check_accounting(flat(w))


def test_checkpoint_training_evaluation(tmp_path):
    torch.set_num_threads(1)
    p=tmp_path/'base.pt'; save_skill(SkillModel(OrderActorCritic(EconomyActorCritic(),True)),p)
    a=Namespace(warm_start=p,seed=42,agents=4,horizon=40,ttl=12,half=25,bonus=1.,mode='tools',lr=1e-4,entropy=.02,beta=1.,gae_lambda=.98,out=tmp_path/'train',updates=2,rollout=40,save_every=1,command='train')
    train(a); assert isinstance(load_model(a.out/'latest.pt'),ManufacturingModel)
    e=Namespace(case=[('frozen',str(p),'control'),('trained',str(a.out/'latest.pt'),'tools')],agents=4,ttl=12,half=25,bonus=1.,seeds=[43,44],horizons=[20,80],ablate=True,out=tmp_path/'eval',command='evaluate')
    evaluate(e)
    with (e.out/'raw.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==16
    for r in rows:
        if r['mode']=='control': assert int(r['stone_gathered'])==int(r['tools_crafted'])==0
        if r['trade_enabled']=='False': assert int(r['trades'])==0


def test_pending_sale_revalidates_recipe():
    from emergentia.economy import MarketAction
    w=ManufacturingWorld(WorldConfig(seed=42,population=4),bonus=0.)
    gather(w,0,Resource.STONE); gather(w,0,Resource.WOOD); gather(w,0,Resource.WOOD)
    w.step({0:MarketAction.SELL_WOOD_2})
    assert w.can_craft(0)
    w.step({0:CraftAction.CRAFT,1:MarketAction.BUY_WOOD_2})
    assert w.crafts[0]==0 and w.craft_attempts[0]==1
    assert w.agents[0].inventory[Resource.WOOD]==1 and w.agents[0].inventory[Resource.STONE]==1
    assert len(w.ledger)==1
    check_accounting(flat(w))
