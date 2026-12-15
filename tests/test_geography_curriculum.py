import csv
import json
from collections import Counter
from argparse import Namespace
import torch
from emergentia.model import WorldConfig
from emergentia.geography import RegionalWorld, evaluate
from emergentia.geography_train import RegionalTrainer
from emergentia.geography_curriculum import concentration, concentrate, GeographyCurriculumTrainer, train
from emergentia.four_goods import FourGoodModel, save_model, load_model, flat
from emergentia.manufacturing import ManufacturingModel, check_accounting
from emergentia.skills import SkillModel
from emergentia.economy_f import OrderActorCritic
from emergentia.economy_neural import EconomyActorCritic


def test_concentration_preserves_and_matches_endpoints():
    means=[]
    for strength in (0.,.35,.65,1.):
        ds=[]
        for seed in range(10):
            cfg=WorldConfig(seed=seed,population=20)
            original=RegionalWorld(cfg); w=RegionalWorld(cfg); other=RegionalWorld(cfg)
            concentrate(w,strength); concentrate(other,strength)
            sig=lambda x:Counter((t.resource,t.terrain,t.quantity,t.capacity) for t in x.tiles.values())
            assert sig(w)==sig(original) and w.agents==original.agents
            assert w.tiles==other.tiles
            assert all(w.is_walkable(p)==original.is_walkable(p) for p in w.tiles)
            assert all((w.tiles[p].resource is None)==(original.tiles[p].resource is None) for p in w.tiles)
            if strength in (0.,1.):
                target=RegionalWorld(cfg,layout='regional' if strength else 'dispersed')
                assert target.tiles==w.tiles and target.initial_separation==w.initial_separation
            check_accounting(flat(w));ds.append(w.initial_separation)
        means.append(sum(ds)/len(ds))
    assert means==sorted(means)


def args(tmp_path,schedule):
    torch.set_num_threads(1); p=tmp_path/'base.pt'
    if not p.exists():
        torch.manual_seed(8); save_model(FourGoodModel(ManufacturingModel(SkillModel(OrderActorCritic(EconomyActorCritic(),True)))),p)
    return Namespace(command='train',layout='dispersed',schedule=schedule,stage_episodes=1,mode='market',warm_start=p,out=tmp_path/schedule,agents=4,ttl=12,half=25,bonus=1.,seed=42,horizon=20,rollout=20,updates=5,save_every=1,lr=1e-4,entropy=.02,beta=1.,gae_lambda=.98)


def test_schedule_and_episode_boundaries(tmp_path):
    assert [concentration(i,'curriculum') for i in range(12)]==[0.]*3+[.35]*3+[.65]*3+[1.]*3
    a=args(tmp_path,'curriculum'); t=GeographyCurriculumTrainer(a)
    ref={k:v.clone() for k,v in t.reference.state_dict().items()}
    for strength in (0.,.35,.65,1.):
        assert t.world.concentration==strength
        assert t.world.config.seed==a.seed+t.episode
        t.update(t.collect(20))
        assert t.completed[-1]['concentration']==strength
    assert all(torch.equal(v,t.reference.state_dict()[k]) for k,v in ref.items())


def test_fixed_regional_matches_previous_trainer(tmp_path):
    a=args(tmp_path,'regional'); a.layout='regional'
    old=RegionalTrainer(a); x=old.collect(20); loss=old.update(x)
    a.layout='dispersed'; new=GeographyCurriculumTrainer(a); y=new.collect(20); loss2=new.update(y)
    assert len(x)==len(y)
    for p,q in zip(x,y):
        for k in p:
            assert torch.equal(p[k],q[k]) if torch.is_tensor(p[k]) else p[k]==q[k]
    assert loss==loss2 and flat(old.world)==flat(new.world)
    assert all(torch.equal(v,new.model.state_dict()[k]) for k,v in old.model.state_dict().items())


def test_train_and_trade_ablation(tmp_path):
    a=args(tmp_path,'curriculum');train(a)
    records=[json.loads(line) for line in (a.out/'episodes.jsonl').read_text().splitlines()]
    assert [r['concentration'] for r in records]==[0.,.35,.65,1.,1.]
    with (a.out/'training.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==5 and rows[-1]['recent_same_stage_episodes']=='2'
    assert isinstance(load_model(a.out/'latest.pt'),FourGoodModel)
    e=Namespace(command='evaluate',case=[('trained',str(a.out/'latest.pt'),'market')],layouts=['regional'],seeds=[43],horizons=[20,40],agents=4,ttl=12,half=25,bonus=1.,out=tmp_path/'eval',ablate=True)
    evaluate(e)
    with (e.out/'raw.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==4 and {r['trade_enabled'] for r in rows}=={'True','False'}
    assert all(int(r['trades'])==0 for r in rows if r['trade_enabled']=='False')
    assert len({r['initial_separation'] for r in rows})==1
