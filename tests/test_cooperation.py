import csv
from argparse import Namespace
import torch
import pytest
from emergentia.model import Action, Resource, WorldConfig
from emergentia.economy import MarketAction
from emergentia.economy_neural import EconomyActorCritic
from emergentia.economy_f import OrderActorCritic
from emergentia.skills import SkillModel
from emergentia.manufacturing import ManufacturingModel
from emergentia.four_goods import FourGoodModel, save_model as save_market
from emergentia.social import SocialModel, SocialWorld, observations as social_obs, endpoint as social_endpoint
from emergentia.cooperation import CooperationModel, CooperationWorld, GiftAction, GIFTS, ACTIONS, OLD_ACTIONS, observations, save_model, load_model, endpoint, train, evaluate


def base():
    torch.set_num_threads(1);torch.manual_seed(7)
    return FourGoodModel(ManufacturingModel(SkillModel(OrderActorCritic(EconomyActorCritic(),True))))


def adjacent(w):
    p,q=next((p,q) for p,t in w.tiles.items() if t.resource==Resource.FOOD and t.quantity>=2 for q in w.tiles if q==(p[0]+1,p[1]) and w.is_walkable(q))
    w.agents[0].position=p;w.agents[1].position=q


def test_gift_conservation_and_same_tick_consumption():
    w=CooperationWorld(WorldConfig(seed=5,population=2),layout='dispersed')
    adjacent(w);w.step({0:Action.GATHER});w.agents[1].hunger=65
    before=w.agents[0].inventory[Resource.FOOD];coins=w.coins.copy()
    w.step({0:GiftAction.GIVE_FOOD_EAST,1:Action.EAT})
    assert w.agents[0].inventory[Resource.FOOD]==before-1
    assert w.agents[1].inventory[Resource.FOOD]==0 and w.agents[1].hunger<65
    assert w.coins==coins and len(w.ledger)==0
    r=endpoint(w);assert r['gifts']==r['need_gifts']==r['empty_stock_gifts']==1
    assert w.gift_events[0]['recipient']==1 and w.last_actions[0]=='unknown'


def test_snapshot_and_mask():
    w=CooperationWorld(WorldConfig(seed=5,population=2),layout='dispersed');adjacent(w)
    w.step({0:Action.GATHER});n=CooperationModel(SocialModel(base()));ids,x=observations(w,n)
    assert x[0,-len(ACTIONS)+ACTIONS.index(GiftAction.GIVE_FOOD_EAST)]==1
    assert x[1,-len(GIFTS):].sum()==0
    before=w.agents[0].inventory.copy();tick=w.tick
    with pytest.raises(ValueError):w.step({0:GiftAction.GIVE_FOOD_EAST,1:GiftAction.GIVE_FOOD_WEST})
    assert w.tick==tick and w.agents[0].inventory==before and not w.gift_events
    w.step({0:GiftAction.GIVE_FOOD_EAST});w.step({1:GiftAction.GIVE_FOOD_WEST})
    assert endpoint(w)['reciprocal_gift_pairs']==1
    w.gift_mode='control';assert not w.gift_targets(0)
    with pytest.raises(ValueError):w.step({0:GiftAction.GIVE_FOOD_EAST})


def test_pending_order_invalidated_by_gift():
    w=CooperationWorld(WorldConfig(seed=5,population=2),layout='dispersed',bonus=0);adjacent(w)
    w.step({0:Action.GATHER});w.step({0:MarketAction.SELL_FOOD_2})
    assert 0 in w.pending
    w.step({0:GiftAction.GIVE_FOOD_EAST,1:MarketAction.BUY_FOOD_2})
    assert 0 not in w.pending and not w.ledger
    assert endpoint(w)['gifts']==1


def test_control_regression_and_roundtrip(tmp_path):
    model=SocialModel(base());net=CooperationModel(model);cfg=WorldConfig(seed=8,population=4)
    w=CooperationWorld(cfg,mode='control');s=SocialWorld(cfg,layout='regional')
    rng=torch.Generator().manual_seed(7)
    for _ in range(25):
        ids,x=social_obs(s,model);_,y=observations(w,net)
        a,b=model(x),net(y);torch.testing.assert_close(a[0],b[0][:,:len(OLD_ACTIONS)]);torch.testing.assert_close(a[1],b[1])
        assert (b[0][:,-len(GIFTS):]==-1e9).all()
        idx=torch.multinomial(a[0].softmax(-1),1,generator=rng).squeeze(-1);acts={i:OLD_ACTIONS[j] for i,j in zip(ids,idx.tolist())}
        assert w.step(acts)==s.step(acts)
    assert all(endpoint(w)[k]==v for k,v in social_endpoint(s).items())
    p=tmp_path/'new.pt';save_model(net,p);loaded=load_model(p)
    assert all(torch.equal(v,loaded.state_dict()[k]) for k,v in net.state_dict().items())


def test_train_evaluate(tmp_path):
    p=tmp_path/'old.pt';save_market(base(),p)
    a=Namespace(seed=7,horizon=16,agents=4,ttl=12,half=25,bonus=1.,layout='dispersed',mode='gifts',warm_start=p,out=tmp_path/'train',lr=.0001,entropy=.02,beta=1.,gae_lambda=.98,updates=2,rollout=16,command='train')
    train(a);p=a.out/'latest.pt';assert p.exists()
    a=Namespace(case=[('control',str(p),'control'),('gifts',str(p),'gifts')],layout='dispersed',agents=4,seeds=[10,11],horizons=[20,40],ttl=12,half=25,bonus=1.,out=tmp_path/'eval',command='evaluate')
    evaluate(a)
    with (a.out/'summary.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==4 and all(int(r['gifts'])==0 for r in rows if r['mode']=='control')
    with (a.out/'gifts.csv').open() as f:events=list(csv.DictReader(f))
    assert len(events)==sum(int(r['gifts']) for r in rows if r['horizon']=='40')
