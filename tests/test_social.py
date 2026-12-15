import csv
from argparse import Namespace
import torch
from emergentia.model import Action, Resource, WorldConfig
from emergentia.economy import MarketAction
from emergentia.economy_neural import EconomyActorCritic
from emergentia.economy_f import OrderActorCritic
from emergentia.skills import SkillModel
from emergentia.manufacturing import ManufacturingModel
from emergentia.four_goods import FourGoodModel, save_model as save_market, observations as market_obs, flat
from emergentia.geography import RegionalWorld
from emergentia.social import SocialWorld, SocialModel, observations, save_model, load_model, endpoint, evaluate, FEATURES, EXTRA, ACTIONS


def base():
    torch.set_num_threads(1);torch.manual_seed(7)
    return FourGoodModel(ManufacturingModel(SkillModel(OrderActorCritic(EconomyActorCritic(),True))))


def test_social_observations_and_transfer(tmp_path):
    net=base(); model=SocialModel(net)
    w=SocialWorld(WorldConfig(seed=5,population=4))
    for i,p in enumerate(((3,3),(4,3),(5,5),(12,12))):w.agents[i].position=p
    ids,x=observations(w,model); _,blind=observations(w,model,False); _,old=market_obs(w,net)
    n=len(ACTIONS); start=old.shape[1]-n; slots=x[:,start:start+EXTRA].reshape(4,4,len(FEATURES))
    assert w.nearby(0)==[1,2]
    assert slots[0,0,:3].tolist()==[1.,.5,0.]
    assert slots[0,1,:3].tolist()==[1.,1.,1.]
    assert slots[0,2:].count_nonzero()==0 and slots[3].count_nonzero()==0
    assert slots[0,0,FEATURES.index('unknown')]==1
    assert blind[:,start:start+EXTRA].count_nonzero()==0
    assert torch.equal(x[:,-n:],old[:,-n:])
    for a,b in zip(net(old),model(x)):torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
    for a,b in zip(model(blind),model(x)):torch.testing.assert_close(a,b)
    p=tmp_path/'old.pt';save_market(net,p);from_old=load_model(p)
    for k,v in model.state_dict().items():torch.testing.assert_close(v,from_old.state_dict()[k])
    p=tmp_path/'new.pt';save_model(model,p);loaded=load_model(p)
    for k,v in model.state_dict().items():assert torch.equal(v,loaded.state_dict()[k])


def test_encounters_and_prior_contact():
    w=SocialWorld(WorldConfig(seed=42,population=2))
    w.agents[0].position=(3,3);w.agents[1].position=(4,3)
    # Use real gathering to seed inventory; find two neighboring walkable tiles.
    p,q=next((p,q) for p,t in w.tiles.items() if t.resource==Resource.FOOD and t.quantity>=2 for q in w.tiles if abs(q[0]-p[0])+abs(q[1]-p[1])==1 and w.is_walkable(q))
    w.agents[0].position=p;w.agents[1].position=q
    w.step({0:Action.GATHER,1:Action.WAIT})
    w.step({0:MarketAction.SELL_FOOD_2,1:MarketAction.BUY_FOOD_2})
    assert w.contact_ticks[0,1]==2 and w.encounters[0,1]==1
    assert w.adjacent_trades[0,1]==w.local_trades[0,1]==w.previously_met_trades[0,1]==1
    assert w.last_actions[0]=='order'
    far=next(z for z in w.tiles if w.is_walkable(z) and max(abs(z[0]-p[0]),abs(z[1]-p[1]))>2)
    w.agents[1].position=far;w.step({});w.agents[1].position=q;w.step({})
    assert w.encounters[0,1]==2 and w.contact_ticks[0,1]==3
    assert endpoint(w)['trades']==1


def test_world_unchanged():
    net=base();cfg=WorldConfig(seed=17,population=4)
    original=RegionalWorld(cfg,layout='regional');social=SocialWorld(cfg,layout='regional')
    rng=torch.Generator().manual_seed(4)
    for _ in range(50):
        ids,x=market_obs(original,net)
        idx=torch.multinomial(net(x)[0].softmax(-1),1,generator=rng).squeeze(-1)
        acts={i:ACTIONS[j] for i,j in zip(ids,idx.tolist())}
        assert original.step(acts)==social.step(acts)
        assert original.agents==social.agents and original.tiles==social.tiles and original.ledger==social.ledger
    assert flat(original)==flat(social)
    endpoint(social)


def test_evaluation(tmp_path):
    p=tmp_path/'base.pt';save_market(base(),p)
    a=Namespace(case=[('pilot',str(p),'dispersed')],seeds=[7,8],horizons=[20,40],agents=4,ttl=12,half=25,bonus=1.,out=tmp_path/'eval')
    evaluate(a)
    with (a.out/'pairs.csv').open() as f: pairs=list(csv.DictReader(f))
    assert len(pairs)==24
    with (a.out/'summary.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==2 and all(0<=float(r['adjacent_fraction'])<=float(r['contact_fraction'])<=1 for r in rows)
    assert all(int(r['trades'])==sum(int(p['trades']) for p in pairs if p['horizon']==r['horizon']) for r in rows)
