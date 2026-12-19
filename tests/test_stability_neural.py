"""Real PyTorch checkpoint and exporter smoke test (requires project's venv)."""
import csv
from argparse import Namespace

from emergentia.conflict import ConflictModel, save_model
from emergentia.stability import evaluate
from test_conflict import memory_model


def test_frozen_checkpoint_exports(tmp_path):
    p = tmp_path/'checkpoint.pt'
    save_model(ConflictModel(memory_model()),p)
    a = Namespace(checkpoint=p,out=tmp_path/'eval',seeds=[10,11],modes=['full','all_blind'],
                  shocks=['control','food','wood','combined'],horizons=[20,30],onset=10,
                  duration=5,loss=80,sample=5,agents=4,layout='regional',ttl=12,half=25,bonus=1.)
    evaluate(a)
    for name in ('raw','timeline','periods','summary','paired','recovery'):
        assert (a.out/(name+'.csv')).exists()
    with (a.out/'summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==16
    assert all(int(r['worlds'])==2 for r in rows)
    assert all(float(r['mean_control_survival_gap'])==0 for r in rows if r['shock']=='control')
    with (a.out/'timeline.csv').open() as f:
        timeline = list(csv.DictReader(f))
    for mode in a.modes:
        for seed in a.seeds:
            before = [r for r in timeline if r['mode']==mode and int(r['seed'])==seed and r['tick']=='10']
            assert len(before)==4
            assert len({tuple((k,v) for k,v in r.items() if k!='shock') for r in before})==1
    with (a.out/'raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert all(int(r['money_supply'])==400 for r in rows)
