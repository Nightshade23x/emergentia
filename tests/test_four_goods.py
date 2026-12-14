import csv
from argparse import Namespace
import pytest
import torch
from emergentia.model import Action,Resource,WorldConfig
from emergentia.manufacturing import ManufacturingWorld, ManufacturingModel, CraftAction, observations as old_obs, save_model as save_personal, check_accounting
from emergentia.skills import SkillModel
from emergentia.economy_f import OrderActorCritic
from emergentia.economy_neural import EconomyActorCritic
from emergentia.four_goods import (FourGoodWorld,FourGoodModel,ExtraOrder,ACTIONS,OLD_ACTIONS,TOOL,observations,flat,train,evaluate,load_model)
from test_manufacturing import gather,craft,place


def test_stone_purchase_crafting_and_resale():
    w=FourGoodWorld(WorldConfig(seed=42,population=4),bonus=0.)
    gather(w,0,Resource.STONE); gather(w,1,Resource.WOOD); gather(w,1,Resource.WOOD)
    w.step({0:ExtraOrder.SELL_STONE_2,1:ExtraOrder.BUY_STONE_2})
    assert w.agents[1].inventory[Resource.STONE]==1
    assert w.coins[0]==102 and w.coins[1]==98
    w.step({1:CraftAction.CRAFT}); assert w.purchased_stone_crafted[1]==1
    gather(w,1,Resource.FOOD); assert w.charges[1]==19
    w.step({1:ExtraOrder.SELL_TOOL_4,2:ExtraOrder.BUY_TOOL_4})
    assert w.charges[1]==0 and w.charges[2]==19
    assert w.transfers[-1]['maker']==1 and w.transfers[-1]['charges']==19
    gather(w,2,Resource.FOOD); assert w.external_uses[2]==1
    w.step({2:ExtraOrder.SELL_TOOL_4,3:ExtraOrder.BUY_TOOL_4})
    assert w.tool_origin[3]==1 and w.charges[3]==18
    gather(w,3,Resource.WOOD); assert w.external_uses[3]==1
    r=flat(w); check_accounting(r); assert r['tool_trades']==2 and r['stone_trades']==1


def test_pending_tool_validity_and_mask():
    w=FourGoodWorld(WorldConfig(seed=42,population=4),bonus=0.)
    craft(w); w.step({0:ExtraOrder.SELL_TOOL_4})
    net=FourGoodModel(ManufacturingModel(SkillModel(OrderActorCritic(EconomyActorCritic(),True))))
    ids,x=observations(w,net); mask=x[:,-len(ACTIONS):]
    assert mask[ids.index(0),ACTIONS.index(ExtraOrder.SELL_TOOL_4)]==0
    assert mask[ids.index(0),ACTIONS.index(ExtraOrder.BUY_TOOL_4)]==0
    with pytest.raises(ValueError): w.step({0:ExtraOrder.SELL_TOOL_4})
    # Pending sell order expires or is cancelled when the tool breaks.
    for _ in range(20):
        place(w,0,Resource.FOOD).quantity=2; w.step({0:Action.GATHER})
    assert 0 not in w.pending and w.charges[0]==0
    check_accounting(flat(w))


def test_tool_trade_before_harvest_and_death():
    w=FourGoodWorld(WorldConfig(seed=42,population=4),bonus=0.)
    craft(w); w.step({1:ExtraOrder.BUY_TOOL_4})
    place(w,1,Resource.FOOD).quantity=2
    w.agents[1].health=1; w.agents[1].hunger=100
    r=w.step({0:ExtraOrder.SELL_TOOL_4,1:Action.GATHER})
    assert 1 in r.deaths and w.external_uses[1]==1 and w.charges_lost[1]==19
    check_accounting(flat(w))


def test_personal_legacy_regression():
    torch.set_num_threads(1)
    cfg=WorldConfig(seed=42,population=4); old=ManufacturingWorld(cfg); w=FourGoodWorld(cfg,'personal')
    base=ManufacturingModel(SkillModel(OrderActorCritic(EconomyActorCritic(),True))); net=FourGoodModel(base)
    rng=torch.Generator().manual_seed(7)
    for _ in range(200):
        ids,x=old_obs(old,base); ids2,y=observations(w,net)
        assert ids==ids2 and torch.allclose(base(x)[0],net(y)[0][:,:len(OLD_ACTIONS)],atol=1e-5)
        assert not y[:,-12:].any()
        if not ids: break
        acts={i:OLD_ACTIONS[j] for i,j in zip(ids,torch.multinomial(base(x)[0].softmax(-1),1,generator=rng).flatten().tolist())}
        assert old.step(acts)==w.step(acts)
    assert all(w.metrics()[k]==v for k,v in old.metrics().items())
    check_accounting(flat(w))


def test_checkpoint_training_evaluation(tmp_path):
    torch.set_num_threads(1)
    p=tmp_path/'base.pt'; save_personal(ManufacturingModel(SkillModel(OrderActorCritic(EconomyActorCritic(),True))),p)
    a=Namespace(warm_start=p,seed=42,agents=4,horizon=40,ttl=12,half=25,bonus=1.,mode='market',lr=1e-4,entropy=.02,beta=1.,gae_lambda=.98,out=tmp_path/'train',updates=2,rollout=40,save_every=1,command='train')
    train(a); assert isinstance(load_model(a.out/'latest.pt'),FourGoodModel)
    e=Namespace(case=[('frozen',str(p),'personal'),('trained',str(a.out/'latest.pt'),'market')],agents=4,ttl=12,half=25,bonus=1.,seeds=[43,44],horizons=[20,80],ablate=True,out=tmp_path/'eval',command='evaluate')
    evaluate(e)
    with (e.out/'raw.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==16
    for r in rows:
        if r['mode']=='personal' or r['trade_enabled']=='False': assert int(r['stone_trades'])==int(r['tool_trades'])==0


def test_pending_buy_invalidated_by_crafting_and_sell_by_break():
    w=FourGoodWorld(WorldConfig(seed=42,population=4),ttl=50,bonus=0.)
    gather(w,0,Resource.STONE); gather(w,0,Resource.WOOD); gather(w,0,Resource.WOOD)
    w.step({0:ExtraOrder.BUY_TOOL_4}); assert 0 in w.pending
    w.step({0:CraftAction.CRAFT}); assert 0 not in w.pending
    w.step({0:ExtraOrder.SELL_TOOL_4}); assert 0 in w.pending
    for _ in range(20):
        place(w,0,Resource.FOOD).quantity=2; w.step({0:Action.GATHER})
    assert 0 not in w.pending and not w.charges[0]
    check_accounting(flat(w))
