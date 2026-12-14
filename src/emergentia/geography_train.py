"""Phase 6G.2: matched PPO adaptation to dispersed and regional resources."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import torch
from .economy_b import fresh
from .four_goods import FourGoodTrainer, MODES, configuration, save_model
from .geography import RegionalWorld, LAYOUTS, JITTER, persistent
from .manufacturing import check_accounting
from .four_goods import flat
from .model import WorldConfig


class RegionalTrainer(FourGoodTrainer):
    """Use exactly the Phase 6F policy, reward, collection and PPO update."""
    def new_world(self):
        a = self.a
        if self.episode:
            # The inherited collector records the completed episode before resetting.
            old = self.world
            r = flat(old)
            check_accounting(r)
            if r['world_stone'] + r['stone_gathered'] != old.initial_stone:
                raise RuntimeError('World stone accounting mismatch')
            people = old.agent_rows()
            self.completed[-1]['initial_separation'] = old.initial_separation
            for n in (3, 5, 10):
                eligible, focused = persistent(people, n)
                self.completed[-1].update({f'eligible_{n}': eligible, f'persistent_{n}': focused})
        return RegionalWorld(WorldConfig(seed=a.seed+self.episode, population=a.agents),
                             a.mode, a.layout, a.ttl, True, a.half, a.bonus)


KEYS = ('neural_survival', 'neural_mean_lifetime', 'trades', 'stone_gathered',
        'tools_crafted', 'tool_uses', 'food_tool_bonus', 'wood_tool_bonus',
        'stone_trades', 'tool_trades', 'external_tool_uses', 'purchased_stone_crafted',
        'initial_separation', 'eligible_5', 'persistent_5')


def train(a):
    t = RegionalTrainer(a)
    fresh(a.out)
    cfg = configuration(a) | dict(reference_sha256=hashlib.sha256(a.warm_start.read_bytes()).hexdigest(),
        jitter_fraction=JITTER, layout_rule='resource tiles permuted along random axis; random good order',
        checkpoint_schema='four-good-v1', reward='unchanged Phase 6F', training_layout=a.layout)
    (a.out/'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    with (a.out/'training.csv').open('w', newline='', encoding='utf-8') as f, \
         (a.out/'episodes.jsonl').open('w', encoding='utf-8') as ef:
        wr = csv.writer(f)
        wr.writerow(['update', 'samples', 'episodes', *['recent_'+k for k in KEYS],
                     'loss', 'policy_loss', 'value_loss', 'entropy', 'reference_kl'])
        for u in range(1, a.updates+1):
            before = len(t.completed)
            rows = t.collect(a.rollout)
            loss = t.update(rows)
            for m in t.completed[before:]:
                ef.write(json.dumps({'update': u, 'layout': a.layout, **m})+'\n')
            ef.flush()
            recent = t.completed[-10:]
            av = lambda k: sum(m[k] for m in recent)/len(recent) if recent else None
            record = [u, len(rows), len(t.completed), *[av(k) for k in KEYS], *loss, t.last_kl]
            wr.writerow(record); f.flush()
            if u == 1 or u % 10 == 0 or u == a.updates:
                print(f'{a.layout} {a.mode} {u}/{a.updates} | survival={av("neural_survival")} | '
                      f'tools={av("tools_crafted")} | stone trades={av("stone_trades")} | '
                      f'tool trades={av("tool_trades")} | persistent5={av("persistent_5")}', flush=True)
            if u % a.save_every == 0 or u == a.updates:
                for name in (f'update-{u:04d}.pt', 'latest.pt'):
                    save_model(t.model, a.out/name, **cfg, update=u)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('train')
    q.add_argument('--layout', choices=LAYOUTS, required=True)
    q.add_argument('--mode', choices=MODES, default='market')
    q.add_argument('--warm-start', type=Path, required=True)
    q.add_argument('--out', type=Path, required=True)
    for k,v in [('agents',20),('ttl',12),('half',25),('seed',30000),('horizon',1000),
                ('rollout',128),('updates',100),('save-every',25)]:
        q.add_argument('--'+k, type=int, default=v)
    for k,v in [('bonus',1.),('lr',.0001),('entropy',.02),('beta',1.),('gae-lambda',.98)]:
        q.add_argument('--'+k, type=float, default=v)
    a = p.parse_args()
    if (a.agents < 2 or a.agents % 2 or min(a.ttl,a.half,a.horizon,a.rollout,a.updates,a.save_every)<1
        or a.seed<0 or not 0<=a.bonus<=2 or not 0<a.lr<=.01 or not 0<=a.beta<=100
        or not 0<=a.entropy<=1 or not 0<=a.gae_lambda<=1):
        p.error('Invalid training settings')
    torch.set_num_threads(1)
    train(a)


if __name__ == '__main__':
    main()
