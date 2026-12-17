import csv
from argparse import Namespace

import torch

from emergentia.alliances import AllianceWorld, evaluate
from emergentia.conflict import ConflictModel, ConflictWorld, observations, save_model
from emergentia.cooperation import GiftAction
from emergentia.memory import FEATURES, EXTRA as MEMORY_EXTRA
from emergentia.conflict import ACTIONS, EXTRA as CONFLICT_EXTRA
from emergentia.model import Action, WorldConfig
from test_cooperation import adjacent
from test_conflict import memory_model


def test_observation_compatibility_and_memory_ablation():
    cfg = WorldConfig(seed=5, population=2)
    net = ConflictModel(memory_model())
    w = AllianceWorld(cfg, layout='dispersed', bonus=0.)
    v = ConflictWorld(cfg, layout='dispersed', bonus=0.)
    adjacent(w)
    adjacent(v)
    for actions in [{0: Action.GATHER}, {0: GiftAction.GIVE_FOOD_EAST}]:
        w.step(actions)
        v.step(actions)
    ids, x = observations(w, net)
    v_ids, y = observations(v, net)
    assert ids == v_ids
    assert torch.equal(x, y)
    w.memory_mode = 'blind'
    w.conflict_mode = 'blind'
    _, blind = observations(w, net)
    n = len(ACTIONS)
    mem = x[:, -n-CONFLICT_EXTRA-MEMORY_EXTRA:-n-CONFLICT_EXTRA]
    blind_mem = blind[:, -n-CONFLICT_EXTRA-MEMORY_EXTRA:-n-CONFLICT_EXTRA]
    assert (mem != blind_mem).any()
    assert torch.equal(mem[:, :2], blind_mem[:, :2])
    assert blind_mem[ids.index(1), FEATURES.index('food_received')] == 0
    assert torch.equal(x[:, -n:], blind[:, -n:])


def test_eval_exports_and_null_counts(tmp_path):
    p = tmp_path/'checkpoint.pt'
    save_model(ConflictModel(memory_model()), p)
    modes = ['full', 'hostile_blind', 'all_blind', 'peaceful']
    a = Namespace(case=[(m, str(p), m) for m in modes], layout='dispersed',
                  agents=4, seeds=[10, 11], horizons=[20, 40], ttl=12, half=25,
                  bonus=1., window=10, null_draws=9, out=tmp_path/'eval')
    evaluate(a)
    for fname in ('raw', 'summary', 'pairs', 'groups', 'windows', 'null_draws', 'gift_choices'):
        assert (a.out/(fname+'.csv')).exists()
    with (a.out/'summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    assert all(int(r['null_replicates']) == 9 for r in rows)
    assert all(int(r['hostile_attempts']) == 0 for r in rows if r['mode'] == 'peaceful')
    with (a.out/'null_draws.csv').open() as f:
        assert len(list(csv.DictReader(f))) == 4*2*2*9
    with (a.out/'gift_choices.csv').open() as f:
        assert len(list(csv.DictReader(f))) == sum(int(r['gifts']) for r in rows if r['horizon']=='40')
    with (a.out/'windows.csv').open() as f:
        assert len(list(csv.DictReader(f))) == 4*2*(2+4)
