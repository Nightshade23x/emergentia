import csv
from argparse import Namespace

import torch

from emergentia.model import Action, WorldConfig
from emergentia.social import SocialModel
from emergentia.cooperation import CooperationModel
from emergentia.memory import (MemoryModel, MemoryWorld, observations as old_obs,
                               save_model as save_memory)
from emergentia.conflict import (ConflictAction, ConflictModel, ConflictWorld, ACTIONS,
                                OLD_ACTIONS, FEATURES, EXTRA, observations, save_model,
                                load_model, train, evaluate)
from test_cooperation import base, adjacent


def memory_model():
    return MemoryModel(CooperationModel(SocialModel(base())))


def test_control_model_transfer_and_checkpoint(tmp_path):
    b = memory_model()
    m = ConflictModel(b)
    cfg = WorldConfig(seed=5, population=4)
    w, v = ConflictWorld(cfg, mode='control'), MemoryWorld(cfg)
    _, x = old_obs(v, b)
    _, y = observations(w, m)
    q, z = b(x), m(y)
    torch.testing.assert_close(q[0], z[0][:, :len(OLD_ACTIONS)])
    torch.testing.assert_close(q[1], z[1])
    assert (z[0][:, len(OLD_ACTIONS):] == -1e9).all()
    assert len(ACTIONS) == len(OLD_ACTIONS)+13
    p = tmp_path/'old.pt'
    save_memory(b, p)
    transferred = load_model(p)
    assert all(torch.equal(t, transferred.state_dict()[k]) for k, t in m.state_dict().items())
    p = tmp_path/'new.pt'
    save_model(m, p)
    loaded = load_model(p)
    assert all(torch.equal(t, loaded.state_dict()[k]) for k, t in m.state_dict().items())


def test_mask_and_private_hostility_memory():
    w = ConflictWorld(WorldConfig(seed=5, population=2), layout='dispersed', bonus=0)
    adjacent(w)
    net = ConflictModel(memory_model())
    i = ACTIONS.index(ConflictAction.STEAL_FOOD_WEST)
    ids, x = observations(w, net)
    assert x[ids.index(1), -len(ACTIONS)+i] == 0
    w.step({0: Action.GATHER})
    ids, x = observations(w, net)
    assert x[ids.index(1), -len(ACTIONS)+i] == 1
    w.step({1: ConflictAction.STEAL_FOOD_WEST})
    ids, x = observations(w, net)
    hist = x[ids.index(0), -len(ACTIONS)-EXTRA:-len(ACTIONS)]
    assert hist[FEATURES.index('attempts_received')] > 0
    assert hist[FEATURES.index('attempts_made')] == 0
    assert hist[FEATURES.index('last_hostility_received_recency')] == 1
    w.conflict_mode = 'blind'
    _, blind = observations(w, net)
    assert blind[:, -len(ACTIONS)-EXTRA:-len(ACTIONS)].sum() == 0
    assert torch.equal(blind[:, :-len(ACTIONS)-EXTRA], x[:, :-len(ACTIONS)-EXTRA])
    assert torch.equal(blind[:, -len(ACTIONS):], x[:, -len(ACTIONS):])


def test_training_eval(tmp_path):
    p = tmp_path/'old.pt'
    save_memory(memory_model(), p)
    a = Namespace(seed=7, horizon=16, agents=4, ttl=12, half=25, bonus=1.,
                  layout='dispersed', mode='conflict', warm_start=p,
                  out=tmp_path/'train', lr=.0001, entropy=.02, beta=1.,
                  gae_lambda=.98, updates=2, rollout=16, command='train')
    train(a)
    p = a.out/'latest.pt'
    assert p.exists()
    a = Namespace(case=[('control', str(p), 'control'), ('blind', str(p), 'blind'),
                        ('conflict', str(p), 'conflict')], layout='dispersed',
                  agents=4, seeds=[10, 11], horizons=[20, 40], ttl=12, half=25,
                  bonus=1., out=tmp_path/'eval', command='evaluate')
    evaluate(a)
    with (a.out/'summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    assert all(int(r['hostile_attempts']) == 0 for r in rows if r['mode'] == 'control')
    for r in rows:
        assert int(r['hostile_attempts']) == int(r['theft_attempts'])+int(r['strike_attempts'])
    with (a.out/'conflicts.csv').open() as f:
        events = list(csv.DictReader(f))
    assert len(events) == sum(int(r['hostile_attempts']) for r in rows if r['horizon'] == '40')
    with (a.out/'pairs.csv').open() as f:
        pair_rows = list(csv.DictReader(f))
    assert len(pair_rows) == 3*2*2*6
