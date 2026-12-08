"""Phase 5G: frozen-policy factorial tests of market rules and estate recirculation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from .economy import ECON_ACTIONS, ORDERS, EconomyConfig
from .economy_b import STAGES, fresh, write_csv
from .economy_c import MixedWorld
from .economy_f import OrderPolicy, load_order, observations_for
from .model import WorldConfig, Resource

CONDITIONS = {'baseline': (False, False), 'dedupe': (True, False),
              'recirculate': (False, True), 'combined': (True, True)}
ORDER_INDEX = {order: ECON_ACTIONS.index(action) for action, order in ORDERS.items()}


class MechanismWorld(MixedWorld):
    def __init__(self, config, economy, ttl, reserve, condition='baseline'):
        super().__init__(config, economy, ttl, reserve, config.population)
        self.condition = condition
        self.dedupe, self.recirculate = CONDITIONS[condition]
        self.redistributed_coins = 0
        self.identical_resubmissions = 0
        self.masked_opportunities = 0

    def redundant_order(self, aid):
        """An identical order is redundant only if it survives the next clearing."""
        if aid not in self.pending or not self.economy.trade_enabled:
            return None
        side, good, price, posted = self.pending[aid]
        if self.tick + 1 - posted >= self.ttl or not self._valid(aid, side, good, price):
            return None
        return side, good, price

    def step(self, actions):
        # Count actual identical resubmissions, independent of price-changing replacements.
        duplicates = sum(self.redundant_order(aid) is not None and
                         ORDERS.get(action) == self.redundant_order(aid)
                         for aid, action in actions.items())
        if self.dedupe and duplicates:
            raise ValueError('Redundant order must be masked before sampling')
        result = super().step(actions)
        self.identical_resubmissions += duplicates
        if self.recirculate and self.agents and self.dead_coins:
            # Equal integer shares; rotate remainder recipients by tick, no random draws.
            ids = sorted(self.agents)
            q, r = divmod(self.dead_coins, len(ids))
            offset = self.tick % len(ids)
            for i, aid in enumerate(ids[offset:] + ids[:offset]):
                self.coins[aid] += q + (i < r)
            self.redistributed_coins += self.dead_coins
            self.dead_coins = 0
        return result

    def metrics(self):
        return {**super().metrics(), 'condition': self.condition,
                'redistributed_coins': self.redistributed_coins,
                'identical_resubmissions': self.identical_resubmissions,
                'masked_opportunities': self.masked_opportunities,
                'no_coins': sum(v == 0 for v in self.coins.values()),
                'no_food': sum(a.inventory[Resource.FOOD] == 0 for a in self.agents.values()),
                'no_wood': sum(a.inventory[Resource.WOOD] == 0 for a in self.agents.values())}


def mechanism_observations(w, model):
    ids, obs = observations_for(w, model)
    if w.dedupe:
        # Both checkpoint schemas place the same action mask at the end.
        for j, aid in enumerate(ids):
            pending = w.redundant_order(aid)
            if pending is not None:
                obs[j, -len(ECON_ACTIONS) + ORDER_INDEX[pending]] = 0
    return ids, obs


class MechanismPolicy(OrderPolicy):
    @torch.no_grad()
    def choose_actions(self, w):
        if not w.dedupe:
            return super().choose_actions(w)
        ids, obs = mechanism_observations(w, self.neural.model)
        if not ids:
            return {}
        w.masked_opportunities += sum(w.redundant_order(aid) is not None for aid in ids)
        logits, _ = self.neural.model(obs)
        idx = torch.multinomial(logits.softmax(-1), 1,
                                generator=self.neural.generator).squeeze(-1)
        return {aid: ECON_ACTIONS[j] for aid, j in zip(ids, idx.tolist())}


def make_world(seed, agents, stage, ttl, condition, trade=True):
    specialised, reserve = STAGES[stage]
    return MechanismWorld(WorldConfig(seed=seed, population=agents),
                          EconomyConfig(trade_enabled=trade, specialised=specialised),
                          ttl, reserve, condition)


def run_horizons(seed, horizons, agents, model, condition, stage='bridge', ttl=12, trade=True):
    """One trajectory per seed/condition, with snapshots at requested horizons."""
    w = make_world(seed, agents, stage, ttl, condition, trade)
    p = MechanismPolicy(model, seed)
    for horizon in sorted(set(horizons)):
        while w.tick < horizon and w.agents:
            w.step(p.choose_actions(w))
        yield horizon, w.metrics()


def flat_row(prefix, m):
    return {**prefix, **{k: m[k] for k in (
        'tick', 'population', 'initial_population', 'agent_ticks', 'neural_food_survivors',
        'neural_wood_survivors', 'trades', 'food_trades', 'wood_trades', 'valid_orders',
        'order_attempts', 'identical_resubmissions', 'masked_opportunities',
        'estate_coins', 'circulating_coins', 'money_supply', 'redistributed_coins',
        'cold_deaths', 'no_coins', 'no_food', 'no_wood', 'wood_burned')},
        'other_deaths': m['deaths']-m['cold_deaths'],
        'order_replacements': m['order_events'].get('replaced', 0),
        'food_gathered': m['total_gathered']['food'],
        'wood_gathered': m['total_gathered']['wood'],
        'food_consumed': m['total_consumed_food'],
        'food_inventory': m['agent_inventory']['food'],
        'wood_inventory': m['agent_inventory']['wood'],
        'world_food': m['world_resources']['food'],
        'world_wood': m['world_resources']['wood'],
        'food_lost': m['lost_inventory']['food'],
        'wood_lost': m['lost_inventory']['wood']}


def summarise(rows):
    summary = []
    keys = ('policy', 'condition', 'trade_enabled', 'horizon')
    for key in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        group = [r for r in rows if tuple(r[k] for k in keys) == key]
        total = lambda k: sum(r[k] for r in group)
        n, worlds = total('initial_population'), len(group)
        orders = total('valid_orders')
        ticks = total('agent_ticks')
        summary.append(dict(zip(keys, key)) | dict(
            worlds=worlds, initial_population=n, survivors=total('population'),
            survival=total('population')/n, mean_lifetime=ticks/n,
            food_producer_survival=2*total('neural_food_survivors')/n,
            wood_producer_survival=2*total('neural_wood_survivors')/n,
            trades=total('trades'), food_trades=total('food_trades'), wood_trades=total('wood_trades'),
            replacement_fraction=total('order_replacements')/orders if orders else None,
            identical_resubmission_fraction=total('identical_resubmissions')/orders if orders else None,
            valid_orders=orders, masked_opportunities=total('masked_opportunities'),
            mean_estate_coins=total('estate_coins')/worlds,
            mean_circulating_coins=total('circulating_coins')/worlds,
            mean_redistributed_coins=total('redistributed_coins')/worlds,
            cold_deaths=total('cold_deaths'), other_deaths=total('other_deaths'),
            food_gathered_per_100_ticks=100*total('food_gathered')/ticks if ticks else None,
            wood_gathered_per_100_ticks=100*total('wood_gathered')/ticks if ticks else None,
            trades_per_100_ticks=100*total('trades')/ticks if ticks else None,
            **{k: total(k) for k in ('food_gathered','wood_gathered','food_consumed','wood_burned',
                                      'food_lost','wood_lost','food_inventory','wood_inventory',
                                      'no_coins','no_food','no_wood')},
            mean_world_food=total('world_food')/worlds, mean_world_wood=total('world_wood')/worlds))
    return summary


def evaluate(a):
    # Preflight every checkpoint, including schema compatibility, before touching output.
    models = []
    for label, path in a.checkpoint:
        path = Path(path)
        if not path.is_file():
            raise SystemExit(f'Missing checkpoint: {path}')
        models.append((label, load_order(path), hashlib.sha256(path.read_bytes()).hexdigest()))
    fresh(a.out)
    config = {k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items()}
    config.update(checkpoint_sha256={label:digest for label,_,digest in models},
                  horizon_snapshots=True, frozen_policy=True,
                  remainder_rule='rotate sorted living ids by tick', torch_version=str(torch.__version__))
    (a.out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    rows = []
    # Incrementally persist raw rows so a stopped experiment retains completed data.
    with (a.out/'raw.csv').open('w',newline='',encoding='utf-8') as raw, \
         (a.out/'diagnostics.jsonl').open('w',encoding='utf-8') as diag:
        writer = None
        for label, model, _ in models:
            for condition in a.conditions:
                for trade in ([True,False] if a.ablate else [True]):
                    for seed in a.seeds:
                        for horizon, m in run_horizons(seed,a.horizons,a.agents,model,condition,a.stage,a.ttl,trade):
                            prefix = dict(policy=label,condition=condition,trade_enabled=trade,seed=seed,horizon=horizon)
                            row = flat_row(prefix,m)
                            if writer is None:
                                writer = csv.DictWriter(raw,fieldnames=list(row)); writer.writeheader()
                            writer.writerow(row); raw.flush(); rows.append(row)
                            diag.write(json.dumps({**m,**prefix})+'\n'); diag.flush()
                            print(label,condition,trade,seed,horizon,m['population'],m['trades'],flush=True)
    write_csv(a.out/'summary.csv',summarise(rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('evaluate')
    q.add_argument('--stage',choices=STAGES,default='bridge')
    q.add_argument('--agents',type=int,default=20)
    q.add_argument('--ttl',type=int,default=12)
    q.add_argument('--checkpoint',nargs=2,action='append',required=True,metavar=('LABEL','PATH'))
    q.add_argument('--conditions',nargs='+',choices=CONDITIONS,default=list(CONDITIONS))
    q.add_argument('--horizons',type=int,nargs='+',default=[600,1000])
    q.add_argument('--seeds',type=int,nargs='+',required=True)
    q.add_argument('--ablate',action='store_true')
    q.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.agents<2 or a.agents%2 or min(a.ttl,*a.horizons)<1:
        p.error('Positive horizons and TTL, even population >=2 required')
    for values in (a.conditions,a.horizons,a.seeds,[label for label,_ in a.checkpoint]):
        if len(set(values))!=len(values): p.error('Duplicate conditions, horizons, seeds or checkpoint labels')
    torch.set_num_threads(1)
    evaluate(a)


if __name__=='__main__':
    main()
