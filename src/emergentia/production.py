"""Phase 6A: frozen-policy comparison of assigned versus unrestricted production."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from .economy import GOODS, EconomyConfig
from .economy_b import fresh, write_csv
from .economy_f import load_order
from .economy_g import MechanismWorld, MechanismPolicy, flat_row, summarise
from .model import Action, Resource, WorldConfig

MODES = ('assigned', 'generalist')
CLASSES = ('food_focused', 'wood_focused', 'mixed', 'insufficient')


def production_class(food, wood):
    """Descriptive lifetime output classification, not a profession or reward."""
    total = food + wood
    if total < 10:
        return 'insufficient'
    if 5 * food >= 4 * total:
        return 'food_focused'
    if 5 * wood >= 4 * total:
        return 'wood_focused'
    return 'mixed'


class ProductionWorld(MechanismWorld):
    def __init__(self, config, mode='generalist', ttl=12, trade=True):
        if mode not in MODES:
            raise ValueError('Unknown production mode')
        super().__init__(config, EconomyConfig(trade_enabled=trade,
                         specialised=mode == 'assigned'), ttl, 0, 'dedupe')
        self.mode = mode
        self.harvest = Counter()
        self.lived_ticks = Counter()

    def can_gather(self, aid, resource):
        # Unrestricted food/wood only. Stone belongs to a later intervention.
        return resource in GOODS and super().can_gather(aid, resource)

    def step(self, actions):
        # A gather action cannot also move. Market clearing changes inventory,
        # not tile stock; positions are unique and harvest is one unit per tick.
        # Include agents that gather successfully and die later in this tick.
        gathered = [(aid, tile.resource) for aid, agent in self.agents.items()
                    if actions.get(aid) == Action.GATHER
                    for tile in (self.tiles[agent.position],)
                    if tile.quantity > 0 and self.can_gather(aid, tile.resource)]
        living = tuple(self.agents)
        result = super().step(actions)
        expected = Counter(good for _, good in gathered)
        if any(result.gathered[r] != expected[r] for r in Resource):
            raise RuntimeError('Per-agent harvest accounting mismatch')
        self.harvest.update(gathered)
        self.lived_ticks.update(living)
        return result

    def agent_rows(self):
        buys, sales = Counter(), Counter()
        for t in self.ledger:
            buys[t.buyer, t.good] += 1
            sales[t.seller, t.good] += 1
        rows = []
        for aid in sorted(self.initial_ids):
            food, wood = (self.harvest[aid, r] for r in GOODS)
            rows.append(dict(agent_id=aid, alive=aid in self.agents,
                lived_ticks=self.lived_ticks[aid],
                assigned_role=self.capabilities[aid].value if self.mode == 'assigned' else '',
                food_gathered=food, wood_gathered=wood,
                food_share=food/(food+wood) if food+wood else None,
                production_class=production_class(food, wood),
                food_bought=buys[aid, 'food'], wood_bought=buys[aid, 'wood'],
                food_sold=sales[aid, 'food'], wood_sold=sales[aid, 'wood']))
        return rows


def run_horizons(seed, horizons, agents, model, mode, ttl=12, trade=True):
    w = ProductionWorld(WorldConfig(seed=seed, population=agents), mode, ttl, trade)
    p = MechanismPolicy(model, seed)
    for horizon in sorted(set(horizons)):
        while w.tick < horizon and w.agents:
            w.step(p.choose_actions(w))
        yield horizon, w.metrics(), w.agent_rows()


def production_summary(rows):
    # Reuse economic aggregation, but never report the unused internal cohort
    # labels as production roles for generalists.
    output = []
    for row in summarise(rows):
        row['mode'] = row.pop('condition')
        if row['mode'] == 'generalist':
            row['food_producer_survival'] = None
            row['wood_producer_survival'] = None
        group = [r for r in rows if (r['policy'], r['condition'], r['trade_enabled'], r['horizon']) ==
                 (row['policy'], row['mode'], row['trade_enabled'], row['horizon'])]
        for cls in CLASSES:
            for cohort in ('all', 'alive'):
                k = f'{cohort}_{cls}'
                row[k] = sum(r[k] for r in group)
        n = row['initial_population'] - row['all_insufficient']
        alive = row['survivors'] - row['alive_insufficient']
        row['focused_fraction_classifiable'] = (row['all_food_focused']+row['all_wood_focused'])/n if n else None
        row['focused_fraction_classifiable_alive'] = (row['alive_food_focused']+row['alive_wood_focused'])/alive if alive else None
        output.append(row)
    return output


def evaluate(a):
    model = load_order(a.checkpoint)
    digest = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    fresh(a.out)
    cfg = {k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items()}
    cfg.update(checkpoint_sha256=digest, condition='dedupe', reserve=0,
               frozen_policy=True, resources=['food','wood'],
               classification_min_harvest=10, classification_focus_share=.8,
               torch_version=str(torch.__version__))
    (a.out/'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    rows = []
    with (a.out/'raw.csv').open('w', newline='', encoding='utf-8') as raw, \
         (a.out/'agents.csv').open('w', newline='', encoding='utf-8') as agents:
        rw = aw = None
        for mode in a.modes:
            for trade in ([True, False] if a.ablate else [True]):
                for seed in a.seeds:
                    for h,m,individuals in run_horizons(seed,a.horizons,a.agents,model,mode,a.ttl,trade):
                        prefix = dict(policy='phase5_final',condition=mode,trade_enabled=trade,seed=seed,horizon=h)
                        row = flat_row(prefix,m)
                        # condition column represents production mode in raw.csv;
                        # the market mechanism is fixed and recorded in config.
                        if mode == 'generalist':
                            # Internal randomly assigned labels are not professions.
                            # Use zero placeholders solely for legacy aggregator;
                            # publish blank values for the role fields below.
                            row['neural_food_survivors'] = row['neural_wood_survivors'] = 0
                        for cls in CLASSES:
                            row[f'all_{cls}'] = sum(r['production_class']==cls for r in individuals)
                            row[f'alive_{cls}'] = sum(r['alive'] and r['production_class']==cls for r in individuals)
                        rows.append(row)
                        published = dict(row)
                        if mode == 'generalist':
                            published['neural_food_survivors'] = published['neural_wood_survivors'] = None
                        if rw is None:
                            rw = csv.DictWriter(raw,fieldnames=list(published)); rw.writeheader()
                        rw.writerow(published); raw.flush()
                        for person in individuals:
                            entry = {**prefix, **person}
                            if aw is None:
                                aw = csv.DictWriter(agents,fieldnames=list(entry)); aw.writeheader()
                            aw.writerow(entry)
                        agents.flush()
                        print(mode,trade,seed,h,m['population'],m['trades'],flush=True)
    write_csv(a.out/'summary.csv',production_summary(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    q = p.add_subparsers(dest='command',required=True).add_parser('evaluate')
    q.add_argument('--checkpoint',type=Path,required=True)
    q.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES))
    q.add_argument('--agents',type=int,default=20)
    q.add_argument('--ttl',type=int,default=12)
    q.add_argument('--horizons',type=int,nargs='+',default=[600,1000,2000])
    q.add_argument('--seeds',type=int,nargs='+',required=True)
    q.add_argument('--ablate',action='store_true')
    q.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    if a.agents<2 or a.agents%2 or min(a.ttl,*a.horizons)<1:
        p.error('Positive horizons and TTL, even population >=2 required')
    if any(len(x)!=len(set(x)) for x in (a.modes,a.horizons,a.seeds)):
        p.error('Duplicate modes, horizons or seeds')
    torch.set_num_threads(1)
    evaluate(a)


if __name__ == '__main__':
    main()
