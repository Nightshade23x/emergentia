import csv
import math
from argparse import Namespace
import pytest
import torch
from emergentia.economy import ECON_ACTIONS
from emergentia.economy_f import OrderActorCritic, load_order, save_order
from emergentia.economy_neural import EconomyActorCritic
from emergentia.economy_g import mechanism_observations
from emergentia.model import Resource
from emergentia.production import ProductionWorld
from emergentia.production_train import GeneralistTrainer, evaluate, train


@pytest.fixture
def checkpoint(tmp_path):
    torch.set_num_threads(1)
    p=tmp_path/'initial.pt'
    save_order(OrderActorCritic(EconomyActorCritic(),True),p)
    return p


def test_generalist_training_masks_reference_and_reset(checkpoint):
    t=GeneralistTrainer(42,32,4,checkpoint,12,.02,1e-4,1,.98)
    reference={k:v.clone() for k,v in t.reference.state_dict().items()}
    assert all(torch.equal(v,t.model.state_dict()[k]) for k,v in reference.items())
    assert isinstance(t.world,ProductionWorld) and t.world.mode=='generalist'
    for i in t.world.agents:
        assert t.world.can_gather(i,Resource.FOOD) and t.world.can_gather(i,Resource.WOOD)
        assert not t.world.can_gather(i,Resource.STONE)
        assert all(v==0 for v in t.world.agents[i].inventory.values())
    rows=t.collect(64)
    assert t.episode==2 and t.world.tick==0 and not t.world.harvest
    assert t.world.mode=='generalist' and not t.world.economy.specialised
    assert all(m['money_supply']==400 and m['identical_resubmissions']==0 for m in t.completed)
    assert all(r['obs'][-len(ECON_ACTIONS)+r['action'].item()]==1 for r in rows)
    assert all(math.isfinite(x) for x in t.update(rows))
    assert math.isfinite(t.last_kl)
    assert all(torch.equal(v,t.reference.state_dict()[k]) for k,v in reference.items())
    assert any(not torch.equal(v,t.model.state_dict()[k]) for k,v in reference.items())


def test_training_artifacts_and_reload(checkpoint,tmp_path):
    a=Namespace(warm_start=checkpoint,seed=42,horizon=16,agents=4,ttl=12,entropy=.02,
                lr=1e-4,beta=1.,gae_lambda=.98,out=tmp_path/'training',updates=2,
                rollout=16,save_every=1,command='train')
    train(a)
    assert (a.out/'update-0001.pt').is_file()
    model=load_order(a.out/'latest.pt')
    t=GeneralistTrainer(42,16,4,a.out/'latest.pt',12,.02,1e-4,1,.98)
    _,obs=mechanism_observations(t.world,t.model)
    assert torch.equal(t.model(obs)[0],model(obs)[0])
    assert 'recent_food_survival' not in (a.out/'training.csv').read_text()
    assert 'neural_food_survivors' not in (a.out/'episodes.jsonl').read_text()


def test_evaluation_labels_accounting_and_ablation(checkpoint,tmp_path):
    a=Namespace(checkpoint=[('first',str(checkpoint)),('second',str(checkpoint))],
                modes=['generalist'],agents=4,ttl=12,horizons=[20,40],seeds=[43,44],
                ablate=True,out=tmp_path/'evaluation',command='evaluate')
    evaluate(a)
    with (a.out/'raw.csv').open() as f: raw=list(csv.DictReader(f))
    with (a.out/'agents.csv').open() as f: people=list(csv.DictReader(f))
    with (a.out/'summary.csv').open() as f: summary=list(csv.DictReader(f))
    assert len(raw)==16 and len(people)==64 and len(summary)==8
    for r in raw:
        g=[p for p in people if all(p[k]==r[k] for k in ('policy','condition','trade_enabled','seed','horizon'))]
        assert len(g)==4 and sum(p['alive']=='True' for p in g)==int(r['population'])
        assert not r['neural_food_survivors'] and not r['neural_wood_survivors']
        assert int(r['money_supply'])==400
        for good in ('food','wood'):
            assert sum(int(p[f'{good}_gathered']) for p in g)==int(r[f'{good}_gathered'])
            assert sum(int(p[f'{good}_bought']) for p in g)==int(r[f'{good}_trades'])
            assert sum(int(p[f'{good}_sold']) for p in g)==int(r[f'{good}_trades'])
            used='food_consumed' if good=='food' else 'wood_burned'
            assert int(r[f'{good}_gathered'])==sum(int(r[k]) for k in (used,f'{good}_lost',f'{good}_inventory'))
        if r['trade_enabled']=='False': assert int(r['trades'])==0
    assert all(not r['food_producer_survival'] and not r['wood_producer_survival'] for r in summary)
    first=[{k:v for k,v in r.items() if k!='policy'} for r in raw if r['policy']=='first']
    second=[{k:v for k,v in r.items() if k!='policy'} for r in raw if r['policy']=='second']
    assert first==second


def test_preflight_missing_checkpoint(checkpoint,tmp_path):
    a=Namespace(checkpoint=[('valid',str(checkpoint)),('missing',str(tmp_path/'missing.pt'))],out=tmp_path/'output')
    with pytest.raises(SystemExit,match='Missing checkpoint'): evaluate(a)
    assert not a.out.exists()
