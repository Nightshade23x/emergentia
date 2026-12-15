import csv
from argparse import Namespace
import torch
from emergentia.model import Action, Resource, WorldConfig
from emergentia.social import SocialModel
from emergentia.cooperation import CooperationModel, CooperationWorld, GiftAction, observations as old_obs, endpoint as old_endpoint, save_model as save_cooperation
from emergentia.memory import (MemoryModel, MemoryWorld, ACTIONS, FEATURES, EXTRA, observations, endpoint, save_model, load_model, train, evaluate)
from test_cooperation import base, adjacent


def test_history_direction_and_blind_features():
    w=MemoryWorld(WorldConfig(seed=5,population=2),layout='dispersed');adjacent(w)
    net=MemoryModel(CooperationModel(SocialModel(base())))
    w.step({0:Action.GATHER});w.step({0:GiftAction.GIVE_FOOD_EAST})
    ids,x=observations(w,net);idx=ids.index(1);m=x[idx,-len(ACTIONS)-EXTRA:-len(ACTIONS)]
    assert m[FEATURES.index('food_received')]>0 and m[FEATURES.index('food_given')]==0
    assert m[FEATURES.index('gift_received_recency')]==1
    w.memory_mode='blind';_,y=observations(w,net);b=y[idx,-len(ACTIONS)-EXTRA:-len(ACTIONS)]
    assert torch.equal(m[:2],b[:2]) and b[2:].sum()==0
    w.step({1:GiftAction.GIVE_FOOD_WEST});r=endpoint(w)
    assert r['gifts_to_prior_givers']==1 and r['gifts_to_other_recipients']==1
    assert w.history_events[1]['prior_received']==1
    assert r['prior_giver_opportunities']>=1


def test_simultaneous_gifts_not_returns():
    w=MemoryWorld(WorldConfig(seed=5,population=2),layout='dispersed');adjacent(w)
    for a in w.agents.values():a.inventory[Resource.FOOD]=1
    w.step({0:GiftAction.GIVE_FOOD_EAST,1:GiftAction.GIVE_FOOD_WEST})
    assert [e['prior_received'] for e in w.history_events]==[0,0]
    assert w.memory_metrics()['gifts_to_prior_givers']==0
    assert w.received_from(0,1)==w.received_from(1,0)==1


def test_transfer_and_world_regression(tmp_path):
    b=CooperationModel(SocialModel(base()));m=MemoryModel(b)
    cfg=WorldConfig(seed=9,population=4);w=MemoryWorld(cfg,layout='dispersed');v=CooperationWorld(cfg,layout='dispersed')
    rng=torch.Generator().manual_seed(7)
    for _ in range(60):
        ids,x=old_obs(v,b);_,y=observations(w,m)
        z,q=b(x),m(y);torch.testing.assert_close(z[0],q[0]);torch.testing.assert_close(z[1],q[1])
        idx=torch.multinomial(z[0].softmax(-1),1,generator=rng).squeeze(-1);acts={i:ACTIONS[j] for i,j in zip(ids,idx.tolist())}
        assert w.step(acts)==v.step(acts)
    assert all(endpoint(w)[k]==val for k,val in old_endpoint(v).items())
    p=tmp_path/'new.pt';save_model(m,p);l=load_model(p)
    assert all(torch.equal(t,l.state_dict()[k]) for k,t in m.state_dict().items())


def test_training_eval(tmp_path):
    p=tmp_path/'old.pt';save_cooperation(CooperationModel(SocialModel(base())),p)
    a=Namespace(seed=7,horizon=16,agents=4,ttl=12,half=25,bonus=1.,layout='dispersed',mode='memory',warm_start=p,out=tmp_path/'train',lr=.0001,entropy=.02,beta=1.,gae_lambda=.98,updates=2,rollout=16,command='train')
    train(a);p=a.out/'latest.pt';assert p.exists()
    a=Namespace(case=[('blind',str(p),'blind'),('memory',str(p),'memory')],layout='dispersed',agents=4,seeds=[10,11],horizons=[20,40],ttl=12,half=25,bonus=1.,out=tmp_path/'eval',command='evaluate')
    evaluate(a)
    with (a.out/'summary.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==4 and all(int(r['gift_action_opportunities'])==int(r['prior_giver_opportunities'])+int(r['other_recipient_opportunities']) for r in rows)
    with (a.out/'gifts.csv').open() as f:events=list(csv.DictReader(f))
    assert len(events)==sum(int(r['gifts']) for r in rows if r['horizon']=='40')
