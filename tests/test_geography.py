import csv
from collections import Counter
from argparse import Namespace
import torch
from emergentia.model import WorldConfig,Resource,Action
from emergentia.four_goods import FourGoodWorld,FourGoodModel,flat,save_model
from emergentia.manufacturing import ManufacturingModel,check_accounting
from emergentia.skills import SkillModel
from emergentia.economy_f import OrderActorCritic
from emergentia.economy_neural import EconomyActorCritic
from emergentia.geography import RegionalWorld,persistent,evaluate


def test_layout_preserves_stocks_spawns_and_walkability():
    for seed in range(10):
        cfg=WorldConfig(seed=seed,population=20)
        d=RegionalWorld(cfg,layout='dispersed');r=RegionalWorld(cfg,layout='regional');r2=RegionalWorld(cfg,layout='regional')
        signature=lambda w:Counter((t.resource,t.terrain,t.quantity,t.capacity) for t in w.tiles.values())
        assert signature(d)==signature(r)
        assert d.agents==r.agents
        assert all(d.is_walkable(p)==r.is_walkable(p) for p in d.tiles)
        assert all((d.tiles[p].resource is None)==(r.tiles[p].resource is None) for p in d.tiles)
        assert r.tiles==r2.tiles
        assert r.initial_separation>d.initial_separation
        check_accounting(flat(r))


def test_dispersed_is_original():
    cfg=WorldConfig(seed=42,population=4)
    a=FourGoodWorld(cfg);b=RegionalWorld(cfg)
    assert a.tiles==b.tiles and a.agents==b.agents
    for _ in range(60):
        actions={i:Action.GATHER for i in a.agents}
        assert a.step(actions)==b.step(actions)
    assert flat(a)==flat(b) and a.agent_rows()==b.agent_rows()


def test_persistent_sensitivity():
    rows=[dict(alive=True,food_wood_window_actions='[[4,1],[5,0],[4,1]]'),dict(alive=True,food_wood_window_actions='[[5,0],[0,5],[5,0]]'),dict(alive=False,food_wood_window_actions='[[5,0],[5,0],[5,0]]')]
    assert persistent(rows,5)==(2,1)
    assert persistent(rows,10)==(0,0)


def test_evaluation(tmp_path):
    torch.set_num_threads(1)
    net=FourGoodModel(ManufacturingModel(SkillModel(OrderActorCritic(EconomyActorCritic(),True))))
    p=tmp_path/'model.pt';save_model(net,p)
    a=Namespace(case=[('p',str(p),'personal'),('m',str(p),'market')],layouts=['dispersed','regional'],seeds=[10,11],horizons=[20,40],agents=4,ttl=12,half=25,bonus=1.,out=tmp_path/'out',command='evaluate')
    evaluate(a)
    with (a.out/'raw.csv').open() as f:raw=list(csv.DictReader(f))
    with (a.out/'agents.csv').open() as f:agents=list(csv.DictReader(f))
    with (a.out/'summary.csv').open() as f:summary=list(csv.DictReader(f))
    assert len(raw)==16 and len(agents)==64 and len(summary)==8
    assert all(int(r['stone_trades'])==int(r['tool_trades'])==0 for r in raw if r['mode']=='personal')
