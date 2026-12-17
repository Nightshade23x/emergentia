"""Phase 7E: frozen-policy diagnostics of emerging association and support groups."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch

from .alliance_analysis import (CONTACT_THRESHOLD, MIN_JOINT_FRACTION, NULL_METRICS,
                                GiftChoice, conditional_null, empirical_comparison,
                                pair, spatial_network, support_network)
from .conflict import (ACTIONS, ConflictWorld, endpoint as conflict_endpoint,
                       load_model, observations)
from .cooperation import GIFTS
from .economy_b import fresh, write_csv
from .four_goods import configuration
from .geography import LAYOUTS
from .model import WorldConfig

MODES = ('full', 'hostile_blind', 'all_blind', 'peaceful')
SCHEMA = 'emergent-association-v1'
DEFAULT_WINDOW = 200
DEFAULT_DRAWS = 199


class AllianceWorld(ConflictWorld):
    """Instrumentation only; no rule, observation vector or reward is added."""
    def __init__(self, config, layout='regional', mode='full', ttl=12,
                 trade=True, half=25, bonus=1., window=DEFAULT_WINDOW):
        if mode not in MODES or window < 1:
            raise ValueError('Invalid alliance diagnostic setting')
        conflict_mode = ('conflict' if mode == 'full' else
                         'control' if mode == 'peaceful' else 'blind')
        super().__init__(config, layout, conflict_mode, ttl, trade, half, bonus)
        self.alliance_mode = mode
        if mode == 'all_blind':
            # Current neighbor inventory remains visible; only history is zeroed.
            self.memory_mode = 'blind'
        self.window = window
        self.contact_windows = Counter()
        self.gift_choices = []

    def step(self, actions):
        # Record feasible alternatives only for actual selected gifts, before
        # any parent mutates the world. Match on good and recipient need flag.
        pre = {}
        for i, action in actions.items():
            if i not in self.agents or action not in GIFTS:
                continue
            targets = self.gift_targets(i)
            if action not in targets:
                continue  # parent performs authoritative validation
            good, _ = GIFTS[action]
            target = targets[action]
            need = self.need(target, good)
            alternatives = tuple(sorted({j for a, j in targets.items()
                                         if GIFTS[a][0] == good and self.need(j, good) == need}))
            pre[i] = GiftChoice(self.tick+1, i, target, good.value, need, alternatives)
        before = len(self.gift_events)
        result = super().step(actions)
        observed = self.gift_events[before:]
        if len(observed) != len(pre):
            raise RuntimeError('Gift-choice instrumentation mismatch')
        for e in observed:
            choice = pre[e['donor']]
            if (choice.tick, choice.recipient, choice.good, choice.recipient_in_need) != (
                    e['tick'], e['recipient'], e['good'], e['recipient_in_need']):
                raise RuntimeError('Gift-choice snapshot mismatch')
            self.gift_choices.append(choice)
        # SocialWorld.previous_contacts describes this tick's pre-action positions.
        self.contact_windows.update(((self.tick-1)//self.window, i, j)
                                    for i, j in self.previous_contacts)
        return result

    def snapshot(self, horizon):
        base = conflict_endpoint(self)
        living = set(self.agents)
        lifetime = {i: self.lived_ticks[i] for i in self.initial_ids}
        if sum(self.contact_windows.values()) != base['contact_pair_ticks']:
            raise RuntimeError('Window contact accounting mismatch')
        if len(self.gift_choices) != base['gifts']:
            raise RuntimeError('Gift choice accounting mismatch')
        (support, gifts, gift_windows, support_ties, support_groups,
         live_support_groups) = support_network(self.gift_choices, self.conflict_events,
                                               horizon, self.window, living)
        (spatial, assoc_windows, association_ties, association_groups,
         live_association_groups, windows) = spatial_network(
            self.contact_windows, lifetime, horizon, self.window, living)
        if (support['reciprocal_gift_pairs'] != base['reciprocal_gift_pairs']
                or support['repeated_gift_edges'] != base['repeated_gift_edges']
                or support['return_gifts'] != base['gifts_to_prior_givers']):
            raise RuntimeError('Existing social-history accounting mismatch')
        pairs = []
        for p in self.pair_rows():
            i, j = p['agent_a'], p['agent_b']
            key = pair(i, j)
            pairs.append(p | dict(joint_lived_ticks=min(lifetime[i], lifetime[j]),
                                  both_alive=int(i in living and j in living),
                                  gifts_a_to_b=gifts[i, j], gifts_b_to_a=gifts[j, i],
                                  gift_windows=len(gift_windows.get(key, ())),
                                  association_windows=len(assoc_windows.get(key, ())),
                                  persistent_support=int(key in support_ties),
                                  persistent_association=int(key in association_ties)))
        groups = []
        for kind, members in (
                ('support', support_groups), ('live_support', live_support_groups),
                ('association', association_groups), ('live_association', live_association_groups)):
            for idx, group in enumerate(members, 1):
                groups.append(dict(network=kind, component=idx, size=len(group),
                                   members=json.dumps(group, separators=(',', ':')),
                                   group_3plus=int(len(group) >= 3)))
        r = base | support | spatial | dict(
            informative_gifts=sum(len(g.alternatives) > 1 for g in self.gift_choices),
            gift_choice_alternatives=sum(len(g.alternatives) for g in self.gift_choices))
        return r, pairs, groups, windows


@torch.no_grad()
def run_horizons(seed, horizons, agents, net, layout, mode, ttl, half, bonus, window, draws):
    w = AllianceWorld(WorldConfig(seed=seed, population=agents), layout, mode,
                      ttl, True, half, bonus, window)
    rng = torch.Generator().manual_seed(seed+100000)
    for h in sorted(horizons):
        while w.tick < h and w.agents:
            ids, x = observations(w, net)
            w.masked_opportunities += sum(w.redundant_order(i) is not None for i in ids)
            idx = torch.multinomial(net(x)[0].softmax(-1), 1, generator=rng).squeeze(-1)
            w.step({i: ACTIONS[j] for i, j in zip(ids, idx.tolist())})
        r, pairs, groups, windows = w.snapshot(h)
        null = list(conditional_null(w.gift_choices, w.conflict_events, h, window,
                                     set(w.agents), draws, seed+170003*h))
        final = h == max(horizons)
        yield h, r, pairs, groups, windows, null, list(w.gift_choices) if final else []


SUMMARY_COUNTS = (
    'population', 'initial_population', 'agent_ticks', 'trades', 'gifts',
    'informative_gifts', 'gift_choice_alternatives', 'need_gifts',
    'hostile_attempts', 'successful_thefts', 'successful_strikes', 'guard_actions',
    'mutual_hostile_pairs', 'repeat_gifts', 'return_gifts', 'repeated_gift_edges',
    'reciprocal_gift_pairs', 'persistent_support_ties', 'live_support_ties',
    'support_components', 'support_groups', 'support_group_agents', 'live_support_groups',
    'association_pairs', 'persistent_association_pairs', 'live_association_pairs',
    'association_components', 'association_groups', 'association_group_agents',
    'live_association_groups', 'association_jaccard_comparisons',
)


def summarise(rows, null_rows):
    """Aggregate null draws across worlds at common replicate indices."""
    keys = ('policy', 'mode', 'layout', 'horizon')
    result = []
    null_by_key = {}
    for r in null_rows:
        key = tuple(r[k] for k in keys)
        draw = r['replicate']
        acc = null_by_key.setdefault(key, {}).setdefault(draw, Counter())
        acc.update({k: r[k] for k in NULL_METRICS})
    for key in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        worlds = [r for r in rows if tuple(r[k] for k in keys) == key]
        total = lambda k: sum(r[k] for r in worlds)
        ratio = lambda n, d: total(n)/total(d) if total(d) else None
        row = dict(zip(keys, key)) | dict(
            worlds=len(worlds), survival=ratio('population', 'initial_population'),
            mean_lifetime=ratio('agent_ticks', 'initial_population'),
            gift_rate=ratio('gifts', 'gift_opportunity_ticks'),
            informative_gift_fraction=ratio('informative_gifts', 'gifts'),
            mean_choice_set_size=ratio('gift_choice_alternatives', 'gifts'),
            contact_fraction=ratio('contact_agent_ticks', 'agent_ticks'),
            mean_association_jaccard=ratio('association_jaccard_sum', 'association_jaccard_comparisons'),
            mean_largest_support_component=total('support_largest_component')/len(worlds),
            mean_largest_association_component=total('association_largest_component')/len(worlds),
        )
        row.update({k: total(k) for k in SUMMARY_COUNTS})
        draws = null_by_key[key]
        row['null_replicates'] = len(draws)
        for k in NULL_METRICS:
            expected, tail = empirical_comparison(total(k), [v[k] for v in draws.values()])
            row[f'{k}_null_mean'] = expected
            row[f'{k}_null_upper_tail'] = tail
        result.append(row)
    return result


def evaluate(a):
    # Load and hash every input before creating a nonempty output directory.
    cases = [(label, load_model(Path(path)), mode) for label, path, mode in a.case]
    cfg = configuration(a) | dict(schema=SCHEMA, frozen=True,
        contact_threshold=CONTACT_THRESHOLD, min_joint_fraction=MIN_JOINT_FRACTION,
        support_definition='mutual gifts across >=2 complete windows, no hostile attempts in either direction during complete windows',
        association_definition='contact >=20% of jointly lived ticks, joint exposure >=half a window; persistent over >=2 consecutive full windows',
        null_definition='uniform eligible recipient of same good and observed need flag; fixed donor, tick and realized trajectory',
        checkpoint_sha256={l: hashlib.sha256(Path(p).read_bytes()).hexdigest() for l, p, _ in a.case})
    fresh(a.out)
    (a.out/'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    from contextlib import ExitStack
    rows, null_rows = [], []
    keys = ('policy', 'mode', 'layout', 'horizon', 'seed')
    done, total = 0, len(cases)*len(a.seeds)
    with ExitStack() as stack:
        files = {name: stack.enter_context((a.out/(name+'.csv')).open(
            'w', newline='', encoding='utf-8')) for name in (
                'raw', 'pairs', 'groups', 'windows', 'null_draws', 'gift_choices')}
        writers = {}
        # Explicit headers for possibly empty outputs.
        for name, fields in (
            ('groups', ('network', 'component', 'size', 'members', 'group_3plus')),
            ('gift_choices', ('tick', 'donor', 'recipient', 'good', 'recipient_in_need', 'alternatives')),
            ('null_draws', ('replicate', *NULL_METRICS)),
            ('windows', ('window', 'start_tick', 'end_tick', 'eligible_pairs', 'association_pairs',
                         'association_components', 'association_groups', 'association_group_agents',
                         'association_largest_component'))):
            writers[name] = csv.DictWriter(files[name], fieldnames=[*keys, *fields])
            writers[name].writeheader()

        def append(name, prefix, items):
            for item in items:
                entry = prefix | item
                if name not in writers:
                    writers[name] = csv.DictWriter(files[name], fieldnames=list(entry))
                    writers[name].writeheader()
                writers[name].writerow(entry)

        for label, net, mode in cases:
            for seed in a.seeds:
                for h, r, pairs, groups, windows, draws, choices in run_horizons(
                        seed, a.horizons, a.agents, net, a.layout, mode,
                        a.ttl, a.half, a.bonus, a.window, a.null_draws):
                    prefix = dict(policy=label, mode=mode, layout=a.layout, horizon=h, seed=seed)
                    rows.append(prefix | r)
                    null = [dict(replicate=i, **d) for i, d in enumerate(draws)]
                    null_rows.extend(prefix | d for d in null)
                    append('raw', prefix, [r])
                    append('pairs', prefix, pairs)
                    append('groups', prefix, groups)
                    append('windows', prefix, windows)
                    append('null_draws', prefix, null)
                    append('gift_choices', prefix, [
                        asdict(g) | dict(alternatives=json.dumps(g.alternatives, separators=(',', ':')))
                        for g in choices])
                    for f in files.values():
                        f.flush()
                done += 1
                print(f'{done}/{total} {label} {seed} survival={r["population"]} '
                      f'gifts={r["gifts"]} reciprocal={r["reciprocal_gift_pairs"]} '
                      f'support_ties={r["persistent_support_ties"]} '
                      f'support_groups={r["support_groups"]} '
                      f'association_groups={r["association_groups"]}', flush=True)
    write_csv(a.out/'summary.csv', summarise(rows, null_rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', nargs=3, action='append', required=True,
                   metavar=('LABEL', 'CHECKPOINT', 'MODE'))
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--horizons', type=int, nargs='+', default=[1000, 2000])
    p.add_argument('--agents', type=int, default=20)
    p.add_argument('--layout', choices=LAYOUTS, default='regional')
    p.add_argument('--ttl', type=int, default=12)
    p.add_argument('--half', type=int, default=25)
    p.add_argument('--bonus', type=float, default=1.)
    p.add_argument('--window', type=int, default=DEFAULT_WINDOW)
    p.add_argument('--null-draws', type=int, default=DEFAULT_DRAWS)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    if (a.agents < 2 or a.agents % 2 or min(a.ttl, a.half, a.window, a.null_draws, *a.horizons) < 1
            or min(a.seeds) < 0 or not 0 <= a.bonus <= 2
            or any(m not in MODES for _, _, m in a.case)
            or any(len(x) != len(set(x)) for x in (a.seeds, a.horizons, [l for l, _, _ in a.case]))):
        p.error('Invalid settings')
    evaluate(a)


if __name__ == '__main__':
    main()
