import csv
import json
from argparse import Namespace
import torch
from emergentia.economy_neural import EconomyActorCritic
from emergentia.economy_f import OrderActorCritic
from emergentia.skills import SkillModel
from emergentia.manufacturing import ManufacturingModel
from emergentia.four_goods import FourGoodModel, FourGoodTrainer, save_model, load_model, flat
from emergentia.geography import RegionalWorld, evaluate
from emergentia.geography_train import RegionalTrainer, train


def args(tmp_path, layout):
    torch.set_num_threads(1)
    p = tmp_path/'base.pt'
    if not p.exists():
        torch.manual_seed(8)
        save_model(FourGoodModel(ManufacturingModel(SkillModel(OrderActorCritic(EconomyActorCritic(),True)))),p)
    return Namespace(command='train', layout=layout, mode='market', warm_start=p, out=tmp_path/layout,
                     agents=4, ttl=12, half=25, bonus=1., seed=42, horizon=40, rollout=40,
                     updates=2, save_every=1, lr=1e-4, entropy=.02, beta=1., gae_lambda=.98)


def test_dispersed_training_matches_old(tmp_path):
    a = args(tmp_path,'dispersed')
    old = FourGoodTrainer(a); x = old.collect(40); loss = old.update(x)
    new = RegionalTrainer(a); y = new.collect(40); loss2 = new.update(y)
    assert len(x)==len(y)
    for p,q in zip(x,y):
        for k in p:
            assert torch.equal(p[k],q[k]) if torch.is_tensor(p[k]) else p[k]==q[k]
    assert loss==loss2
    assert all(torch.equal(v,new.model.state_dict()[k]) for k,v in old.model.state_dict().items())
    assert flat(old.world)==flat(new.world)


def test_regional_reset_and_fixed_reference(tmp_path):
    a=args(tmp_path,'regional'); t=RegionalTrainer(a)
    assert isinstance(t.world,RegionalWorld) and t.world.layout=='regional'
    original=t.world
    ref={k:v.clone() for k,v in t.reference.state_dict().items()}
    rows=t.collect(40); t.update(rows)
    assert t.episode==1 and t.world is not original and t.world.layout=='regional'
    assert t.world.config.seed==a.seed+1
    assert t.completed[0]['initial_separation']==original.initial_separation
    assert t.completed[0]['persistent_5']==0
    assert all(torch.equal(v,t.reference.state_dict()[k]) for k,v in ref.items())


def test_training_checkpoints_and_crossed_eval(tmp_path):
    for layout in ('dispersed','regional'):
        a=args(tmp_path,layout); train(a)
        with (a.out/'training.csv').open() as f: rows=list(csv.DictReader(f))
        assert len(rows)==2 and rows[-1]['episodes']=='2'
        cfg=json.loads((a.out/'config.json').read_text())
        assert cfg['training_layout']==layout and cfg['reference_sha256']
        assert isinstance(load_model(a.out/'latest.pt'),FourGoodModel)
    e=Namespace(command='evaluate',case=[(l,str(tmp_path/l/'latest.pt'),'market') for l in ('dispersed','regional')],
        layouts=['dispersed','regional'],seeds=[43],horizons=[20,40],agents=4,ttl=12,half=25,bonus=1.,out=tmp_path/'eval')
    evaluate(e)
    with (e.out/'raw.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==8
    assert all(int(r['persistent_5'])==0 for r in rows)
