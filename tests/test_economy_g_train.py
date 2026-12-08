import math
import torch
import pytest
from emergentia.economy import ECON_ACTIONS
from emergentia.economy_f import OrderActorCritic, load_order, save_order
from emergentia.economy_neural import EconomyActorCritic
from emergentia.economy_g_train import MechanismTrainer
from emergentia.economy_g import mechanism_observations


def make_trainer(tmp_path, condition='dedupe'):
    torch.set_num_threads(1)
    path=tmp_path/'initial.pt'
    save_order(OrderActorCritic(EconomyActorCritic(),True),path)
    return MechanismTrainer(42,32,4,path,'bridge',12,.02,1e-4,1,.98,condition),path


def test_direct_warm_start_and_masked_reference(tmp_path):
    t,path=make_trainer(tmp_path)
    old=load_order(path)
    assert all(torch.equal(v,old.state_dict()[k]) for k,v in t.model.state_dict().items())
    reference={k:v.clone() for k,v in t.reference.state_dict().items()}
    rows=t.collect(64)
    assert t.episode==2 and all(m['identical_resubmissions']==0 for m in t.completed)
    assert sum(m['masked_opportunities'] for m in t.completed)>0
    assert all(r['obs'][-len(ECON_ACTIONS)+r['action'].item()]==1 for r in rows)
    assert all(math.isfinite(x) for x in t.update(rows))
    assert math.isfinite(t.last_kl)
    assert all(torch.equal(v,t.reference.state_dict()[k]) for k,v in reference.items())
    assert any(not torch.equal(v,t.model.state_dict()[k]) for k,v in reference.items())
    path=tmp_path/'trained.pt'; save_order(t.model,path,condition='dedupe')
    loaded=load_order(path)
    _,obs=mechanism_observations(t.world,t.model)
    assert torch.equal(t.model(obs)[0],loaded(obs)[0])


def test_recirculating_trainer_and_episode_reset(tmp_path):
    t,_=make_trainer(tmp_path,'combined')
    t.collect(96)
    assert t.episode==3 and t.world.tick==0
    assert all(m['money_supply']==400 for m in t.completed)
    assert all(m['identical_resubmissions']==0 for m in t.completed)


def test_reject_legacy_checkpoint(tmp_path):
    from emergentia.economy_neural import save_economy
    path=tmp_path/'old.pt'; save_economy(EconomyActorCritic(),path)
    with pytest.raises(ValueError,match='Phase 5F'):
        MechanismTrainer(42,32,4,path,'bridge',12,.02,1e-4,1,.98,'dedupe')
