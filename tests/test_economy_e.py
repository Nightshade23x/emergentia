import torch
from emergentia.economy_d import AnchoredTrainer
from emergentia.economy_e import HorizonTrainer, horizon_advantages
from emergentia.economy_neural import EconomyActorCritic, save_economy, load_economy
from emergentia.training import advantages, GAMMA


def test_gae_longer_horizon_and_boundaries():
    rows = [dict(key=(0, 0), reward=0., next_value=0., value=0., boundary=False),
            dict(key=(0, 1), reward=8., next_value=0., value=0., boundary=True),
            dict(key=(0, 0), reward=1., next_value=0., value=0., boundary=True),
            dict(key=(1, 0), reward=5., next_value=0., value=0., boundary=True)]
    assert torch.equal(horizon_advantages(rows), advantages(rows))
    longer = horizon_advantages(rows, .98)
    assert torch.allclose(longer, torch.tensor([GAMMA*.98, 8., 1., 5.]))
    assert longer[0] > advantages(rows)[0]


def test_control_matches_anchored_trainer(tmp_path):
    torch.set_num_threads(1)
    path = tmp_path/'start.pt'; save_economy(EconomyActorCritic(), path)
    args = (42, 8, 4, path, 'bridge', 12, .02, 1e-4, 2, 1.)
    a = AnchoredTrainer(*args); loss = a.update(a.collect(8))
    b = HorizonTrainer(*args, .95); new_loss = b.update(b.collect(8))
    assert loss == new_loss and a.last_kl == b.last_kl
    assert all(torch.equal(v, b.model.state_dict()[k]) for k,v in a.model.state_dict().items())
    assert a.completed == b.completed


def test_experimental_finite_and_compatible(tmp_path):
    torch.set_num_threads(1)
    path = tmp_path/'start.pt'; save_economy(EconomyActorCritic(), path)
    t = HorizonTrainer(42,8,4,path,'bridge',12,.02,1e-4,2,1.,.98)
    ref = {k:v.clone() for k,v in t.reference.state_dict().items()}
    assert torch.isfinite(torch.tensor(t.update(t.collect(8)))).all()
    assert all(torch.equal(v,t.reference.state_dict()[k]) for k,v in ref.items())
    p = tmp_path/'new.pt'; save_economy(t.model,p,gae_lambda=.98)
    assert all(torch.equal(v,load_economy(p).state_dict()[k]) for k,v in t.model.state_dict().items())
