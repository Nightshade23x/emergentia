import torch
from emergentia.economy import EconomyConfig, MarketAction
from emergentia.economy_c import MixedWorld, learner_observations, simulate as old_simulate
from emergentia.economy_f import (OrderActorCritic, OrderTrainer, order_observations,
    save_order, load_order, simulate, EXTRA)
from emergentia.economy_neural import EconomyActorCritic, FEATURES, save_economy
from emergentia.model import WorldConfig


def test_order_features_mask_and_initial_policy():
    torch.set_num_threads(1)
    w = MixedWorld(WorldConfig(population=4), EconomyConfig(),12,4,4)
    w.step({0:MarketAction.BUY_FOOD_4})
    ids, x = learner_observations(w)
    _, aware = order_observations(w)
    _, blind = order_observations(w,False)
    assert torch.allclose(aware[ids.index(0),FEATURES:FEATURES+EXTRA],torch.tensor([1,1,1,0,1,11/12]))
    assert not blind[:,FEATURES:FEATURES+EXTRA].any()
    assert torch.equal(aware[:,FEATURES+EXTRA:], x[:,FEATURES:])
    base=EconomyActorCritic(); model=OrderActorCritic(base,True)
    for a,b in zip(base(x), model(aware)): assert torch.allclose(a,b,atol=1e-6)
    for a,b in zip(model(blind),model(aware)): assert torch.allclose(a,b,atol=1e-6)


def test_order_expiry_and_empty():
    w=MixedWorld(WorldConfig(population=4),EconomyConfig(),2,4,4)
    w.step({0:MarketAction.BUY_FOOD_1})
    _,x=order_observations(w); assert x[0,FEATURES+5]==.5
    w.step({}); _,x=order_observations(w); assert x[0,FEATURES]==1 and x[0,FEATURES+5]==0
    w.step({}); _,x=order_observations(w); assert not x[:,FEATURES:FEATURES+EXTRA].any()
    w.agents.clear(); ids,x=order_observations(w); assert not ids and x.shape[0]==0


def test_train_and_roundtrip(tmp_path):
    torch.set_num_threads(1)
    path=tmp_path/'old.pt'; save_economy(EconomyActorCritic(),path)
    for aware in (False,True):
        t=OrderTrainer(42,8,4,path,'bridge',12,.02,1e-4,4,1.,.98,aware)
        ref={k:v.clone() for k,v in t.reference.state_dict().items()}
        rows=t.collect(16); assert len(rows)==64
        assert torch.isfinite(torch.tensor(t.update(rows))).all()
        assert all(torch.equal(v,t.reference.state_dict()[k]) for k,v in ref.items())
        if not aware: assert not t.model.encoder[0].weight[:,FEATURES:].any()
        new=tmp_path/'new.pt'; save_order(t.model,new)
        restored=load_order(new); assert restored.aware==aware
        assert all(torch.equal(v,restored.state_dict()[k]) for k,v in t.model.state_dict().items())
        assert simulate(1,20,4,4,restored).metrics()==simulate(1,20,4,4,t.model).metrics()
    base=load_order(path)
    assert simulate(42,40,4,2,base).metrics()==old_simulate(42,40,4,2,base).metrics()


def test_viewer_adapter(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from emergentia import research_viewer
    from emergentia.economy_f import view
    torch.set_num_threads(1)
    model=OrderActorCritic(EconomyActorCritic(),True)
    path=tmp_path/'aware.pt'; save_order(model,path)
    def inspect(session,speed):
        while not session.finished:
            for i in session.world.agents:
                probs=session.probabilities(i)
                if i in session.world.learners: assert abs(sum(v for _,v in probs)-1)<1e-6
                else: assert probs==[]
            session.advance()
        other=simulate(42,40,4,2,model)
        assert session.world.metrics()==other.metrics()
        assert session.world.ledger==other.ledger
    monkeypatch.setattr(research_viewer,'run_viewer',inspect)
    view(SimpleNamespace(checkpoint=path,stage='bridge',agents=4,learners=2,seed=42,ttl=12,steps=40,speed=15,no_trade=False))
