import torch
from emergentia.economy import EconomyConfig
from emergentia.economy_c import MixedWorld, MixedPolicy, simulate
from emergentia.economy_neural import EconomyActorCritic
from emergentia.model import WorldConfig
from emergentia.research_viewer import ResearchSession


def test_monitoring_does_not_change_trajectory():
    torch.set_num_threads(1)
    seed=42; model=EconomyActorCritic()
    w=MixedWorld(WorldConfig(seed=seed,population=4),EconomyConfig(),12,4,2)
    p=MixedPolicy(model,seed); s=ResearchSession(w,p,80)
    while not s.finished:
        for i in w.agents:
            probs=s.probabilities(i)
            if i in w.learners: assert abs(sum(v for _,v in probs)-1)<1e-6
            else: assert probs==[]
        assert s.advance()
    other=simulate(seed,80,4,2,model)
    assert w.metrics()==other.metrics() and w.ledger==other.ledger and w.agents==other.agents
    assert not s.advance() and w.tick<=80
    last=s.history[-1]
    assert last['circulating_coins']+last['estate_coins']==400
    assert sum(last[f'{a}_to_{b}_{r}'] for a in ('neural','scripted') for b in ('neural','scripted') for r in ('food','wood'))==len(w.ledger)
    assert sum(last[f'{a}_to_{b}_coins'] for a in ('neural','scripted') for b in ('neural','scripted'))==sum(t.price for t in w.ledger)


def test_trace_initial_and_finish():
    torch.set_num_threads(1)
    w=MixedWorld(WorldConfig(population=4),EconomyConfig(),12,4,2)
    s=ResearchSession(w,MixedPolicy(EconomyActorCritic(),42),1)
    assert s.history[0]['tick']==0 and s.history[0]['neural_alive']==2
    assert s.advance() and s.finished and len(s.history)==2
    assert set(s.actions)==w.initial_ids
