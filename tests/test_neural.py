import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("numpy")
from emergentia.model import WorldConfig, Resource
from emergentia.world import World
from emergentia.neural import ActorCritic, observations, OBS_DIM, ACTIONS, NeuralPolicy, save_checkpoint, load_checkpoint
from emergentia.training import Trainer, advantages, reward, potential, GAMMA, LAMBDA

@pytest.fixture(autouse=True)
def one_thread(): torch.set_num_threads(1)


def test_observations_and_policy():
    w=World(WorldConfig(population=3))
    ids,x=observations(w)
    assert ids==[0,1,2] and x.shape==(3,OBS_DIM)
    assert torch.all((x>=0)&(x<=1))
    model=ActorCritic()
    logits,v=model(x)
    assert logits.shape==(3,len(ACTIONS)) and v.shape==(3,)
    assert set(NeuralPolicy(model).choose_actions(w))==set(ids)
    w.agents.clear()
    assert NeuralPolicy(model).choose_actions(w)=={}


def test_checkpoint(tmp_path):
    model=ActorCritic()
    path=tmp_path/'model.pt'
    save_checkpoint(model,path,update=1)
    new=load_checkpoint(path)
    x=torch.zeros(2,OBS_DIM)
    assert torch.equal(model(x)[0],new(x)[0])


def test_advantage_boundaries():
    base=dict(value=0.,next_value=0.,reward=1.)
    rows=[dict(base,key=(0,0),boundary=False),dict(base,key=(0,1),boundary=True),dict(base,key=(0,0),boundary=True),dict(base,key=(1,0),boundary=True)]
    assert advantages(rows).tolist()==pytest.approx([1+GAMMA*LAMBDA,1,1,1])
    assert advantages([dict(base,key=(0,0),next_value=2.,boundary=True)]).item()==pytest.approx(1+2*GAMMA)


def test_reward_and_training():
    t=Trainer(WorldConfig(population=4),10000,horizon=8)
    a=t.world.agents[0]
    old=potential(a)
    assert reward(old,None)<-5
    before=t.model.actor.weight.detach().clone()
    rows=t.collect(16)
    assert len(t.completed)==2 and len(rows)==64
    assert all(torch.isfinite(torch.tensor(t.update(rows))))
    assert not torch.equal(before,t.model.actor.weight)
