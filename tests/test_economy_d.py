import torch
from emergentia.economy_c import AssistedTrainer, learner_observations
from emergentia.economy_d import AnchoredTrainer, reference_kl
from emergentia.economy_neural import EconomyActorCritic, save_economy, load_economy


def test_kl_equal_masked_and_changed():
    ref = torch.tensor([[1.,2.,-1e9]])
    assert reference_kl(ref,ref).abs()<1e-7
    policy = torch.tensor([[2.,1.,-1e9]],requires_grad=True)
    kl = reference_kl(ref,policy)
    assert kl>0 and torch.isfinite(kl)
    kl.backward()
    assert torch.isfinite(policy.grad).all() and policy.grad[0,2]==0


def test_zero_beta_matches_existing_ppo(tmp_path):
    torch.set_num_threads(1)
    path=tmp_path/'start.pt'; save_economy(EconomyActorCritic(),path)
    args=(42,8,4,path,'bridge',12,.02,1e-4,2)
    a=AssistedTrainer(*args); rows=a.collect(8); loss=a.update(rows)
    b=AnchoredTrainer(*args,0.); other=b.collect(8); new_loss=b.update(other)
    assert loss==new_loss
    assert all(torch.equal(v,b.model.state_dict()[k]) for k,v in a.model.state_dict().items())
    assert a.completed==b.completed


def test_reference_frozen_and_compatible(tmp_path):
    torch.set_num_threads(1)
    path=tmp_path/'start.pt'; save_economy(EconomyActorCritic(),path)
    t=AnchoredTrainer(42,8,4,path,'bridge',12,.02,1e-4,2,1.)
    before={k:v.clone() for k,v in t.reference.state_dict().items()}
    assert not any(p.requires_grad for p in t.reference.parameters())
    for _ in range(2):
        assert torch.isfinite(torch.tensor(t.update(t.collect(8)))).all()
    assert t.last_kl>=0 and all(torch.equal(v,t.reference.state_dict()[k]) for k,v in before.items())
    assert all(p.grad is None for p in t.reference.parameters())
    assert any(not torch.equal(v,t.model.state_dict()[k]) for k,v in before.items())
    out=tmp_path/'new.pt'; save_economy(t.model,out)
    _,obs=learner_observations(t.world)
    assert torch.equal(t.model(obs)[0],load_economy(out)(obs)[0])
