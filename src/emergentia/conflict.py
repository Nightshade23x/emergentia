"""Phase 7D: local theft, bounded strikes, guarding and private hostility memory."""
import argparse
import copy
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical

from .conflict_rules import ConflictAction, Intent, STRIKE_DAMAGE, STRIKES, THEFTS, resolve
from .cooperation import GIFTS, GOODS, CooperationModel
from .memory import (MemoryModel, MemoryWorld, MemoryTrainer, ACTIONS as OLD_ACTIONS,
                     load_model as load_memory, observations as memory_obs,
                     endpoint as memory_endpoint, bounded, recency)
from .social import SocialModel, SLOTS
from .model import Action, MOVEMENT, WorldConfig
from .economy_b import fresh, write_csv
from .economy_training import economy_potential
from .four_goods import ALL_ORDERS, FourGoodModel, configuration
from .geography import LAYOUTS
from .training import GAMMA

ACTIONS = OLD_ACTIONS + tuple(ConflictAction)
MODES = ('control', 'blind', 'conflict')
SCHEMA = 'local-conflict-v1'
NEW_BIAS = -3.
FEATURES = ('attempts_received', 'attempts_made', 'successes_received',
            'successes_made', 'last_hostility_received_recency')
EXTRA = SLOTS * len(FEATURES)
EVENT_FIELDS = ('tick', 'actor', 'target', 'kind', 'good', 'status', 'units',
                'damage', 'target_stock_before', 'target_health_before',
                'prior_received', 'prior_made', 'prior_gifts_received',
                'prior_trades', 'target_alive_after')


class ConflictWorld(MemoryWorld):
    def __init__(self, config, layout='regional', mode='conflict', ttl=12,
                 trade=True, half=25, bonus=1.):
        if mode not in MODES:
            raise ValueError('Unknown conflict mode')
        # All arms retain Phase 7C contact, gift and trade memory.
        super().__init__(config, layout, 'memory', ttl, trade, half, bonus)
        self.conflict_mode = mode
        self.conflict_events = []
        self.hostile_attempts = Counter()
        self.hostile_successes = Counter()
        self.last_hostility = {}
        self.guards = Counter()
        self.conflict_opportunities = Counter()
        self._resolved = ()
        self._victim_deaths = 0

    def adjacent_targets(self, i):
        x, y = self.agents[i].position
        by_position = {a.position: j for j, a in self.agents.items() if j != i}
        return {d: by_position[x + dx, y + dy]
                for d, (dx, dy) in MOVEMENT.items()
                if (x + dx, y + dy) in by_position}

    def hostile_targets(self, i):
        if self.conflict_mode == 'control':
            return {}
        near = self.adjacent_targets(i)
        targets = {a: near[d] for a, (g, d) in THEFTS.items()
                   if d in near and self.agents[near[d]].inventory[g] > 0}
        targets.update({a: near[d] for a, d in STRIKES.items()
                        if d in near and self.agents[near[d]].health > 1})
        return targets

    def can_guard(self, i):
        return self.conflict_mode != 'control' and bool(self.adjacent_targets(i))

    def step(self, actions):
        # Preflight the complete joint action against the original snapshot.
        types = {type(a) for a in ACTIONS}
        if set(actions) - self.agents.keys() or any(
                type(a) not in types or a not in ACTIONS for a in actions.values()):
            raise ValueError('Unknown agent or action')
        if any(self.redundant_order(i) is not None and
               ALL_ORDERS.get(a) == self.redundant_order(i) for i, a in actions.items()):
            raise ValueError('Redundant order must be masked')

        active = self.conflict_mode != 'control'
        opportunities = Counter()
        targets = {i: self.hostile_targets(i) for i in self.agents}
        guardable = {i for i in self.agents if self.can_guard(i)}
        for i, choices in targets.items():
            for a, j in choices.items():
                opportunities['hostile_action_opportunities'] += 1
                opportunities['theft_action_opportunities' if a in THEFTS
                              else 'strike_action_opportunities'] += 1
                key = ('prior_attacker_opportunities' if self.hostile_attempts[j, i]
                       else 'other_target_opportunities')
                opportunities[key] += 1
        opportunities['guard_opportunities'] = len(guardable)

        stock = {(i, g): agent.inventory[g] for i, agent in self.agents.items()
                 for g in GOODS}
        health = {i: agent.health for i, agent in self.agents.items()}
        intents, guarded, reserved = [], set(), Counter()
        for i, a in actions.items():
            if a in GIFTS:
                if a not in self.gift_targets(i):
                    raise ValueError('Infeasible gift must be masked')
                reserved[i, GIFTS[a][0]] += 1
            elif a == ConflictAction.GUARD:
                if i not in guardable:
                    raise ValueError('Infeasible guard must be masked')
                guarded.add(i)
            elif isinstance(a, ConflictAction):
                if not active or a not in targets[i]:
                    raise ValueError('Infeasible hostile action must be masked')
                intents.append(Intent(i, targets[i][a], THEFTS[a][0] if a in THEFTS else None))

        outcomes = resolve(intents, guarded, stock, health, reserved,
                           seed=self.config.seed, tick=self.tick+1)
        events = []
        for o in outcomes:
            i, j, g = o.intent.actor, o.intent.target, o.intent.good
            events.append(dict(tick=self.tick+1, actor=i, target=j,
                               kind='theft' if g is not None else 'strike',
                               good=g.value if g is not None else '',
                               status=o.status, units=o.units, damage=o.damage,
                               target_stock_before=stock[j, g] if g is not None else '',
                               target_health_before=health[j],
                               prior_received=self.hostile_attempts[j, i],
                               prior_made=self.hostile_attempts[i, j],
                               prior_gifts_received=self.received_from(i, j),
                               prior_trades=self.history(i, j)['prior_trades']))
        # Parent performs gifts first; the existing market clearing hook below
        # then applies pre-resolved hostile transfers, before the market/consumption.
        self._resolved = outcomes
        try:
            result = super().step({i: Action.WAIT if isinstance(a, ConflictAction) else a
                                   for i, a in actions.items()})
        finally:
            self._resolved = ()
        self.conflict_opportunities.update(opportunities)
        self.guards.update(guarded)
        for e in events:
            i, j = e['actor'], e['target']
            e['target_alive_after'] = j in self.agents
            self.hostile_attempts[i, j] += 1
            self.hostile_successes[i, j] += int(e['units'] > 0 or e['damage'] > 0)
            self.last_hostility[j, i] = self.tick
        self.conflict_events.extend(events)
        self._victim_deaths += len(set(result.deaths) &
                                  {e['target'] for e in events if e['units'] or e['damage']})
        for i, a in actions.items():
            if isinstance(a, ConflictAction) and i in self.agents:
                self.last_actions[i] = 'unknown'  # same convention as gifts
        return result

    def _clear(self, actions):
        # Gift debits already happened. All theft debits precede credits,
        # so even simultaneous opposite thefts obey original-stock budgets.
        for o in self._resolved:
            if o.units:
                self.agents[o.intent.target].inventory[o.intent.good] -= o.units
        for o in self._resolved:
            if o.units:
                self.agents[o.intent.actor].inventory[o.intent.good] += o.units
            if o.damage:
                self.agents[o.intent.target].health -= o.damage
        return super()._clear(actions)

    def conflict_metrics(self):
        events = self.conflict_events
        attempted = {i for i, j in self.hostile_attempts}
        victims = {j for i, j in self.hostile_attempts}
        success = [e for e in events if e['units'] or e['damage']]
        prior = sum(e['prior_received'] > 0 for e in events)
        keys = ('hostile_action_opportunities', 'theft_action_opportunities',
                'strike_action_opportunities', 'prior_attacker_opportunities',
                'other_target_opportunities', 'guard_opportunities')
        return dict(
            **{k: self.conflict_opportunities[k] for k in keys},
            hostile_attempts=len(events),
            theft_attempts=sum(e['kind'] == 'theft' for e in events),
            strike_attempts=sum(e['kind'] == 'strike' for e in events),
            successful_thefts=sum(e['units'] for e in events),
            food_stolen=sum(e['units'] for e in events if e['good'] == 'food'),
            wood_stolen=sum(e['units'] for e in events if e['good'] == 'wood'),
            successful_strikes=sum(e['damage'] > 0 for e in events),
            strike_damage=sum(e['damage'] for e in events),
            guarded_attempts=sum(e['status'] == 'guarded' for e in events),
            depleted_attempts=sum(e['status'] == 'stock_unavailable' for e in events),
            health_floor_attempts=sum(e['status'] == 'health_floor' for e in events),
            guard_actions=sum(self.guards.values()),
            hostile_actors=len(attempted), hostile_targets=len(victims),
            successful_hostile_actors=len({e['actor'] for e in success}),
            successful_hostile_targets=len({e['target'] for e in success}),
            hostile_edges=len(self.hostile_attempts),
            repeated_hostile_edges=sum(n >= 2 for n in self.hostile_attempts.values()),
            mutual_hostile_pairs=sum(i < j and (j, i) in self.hostile_attempts
                                     for i, j in self.hostile_attempts),
            attempts_against_prior_attackers=prior,
            attempts_against_other_targets=len(events)-prior,
            attempts_against_prior_givers=sum(e['prior_gifts_received'] > 0 for e in events),
            same_tick_harmed_deaths=self._victim_deaths,
            targeted_survivors=len(victims & self.agents.keys()),
            untargeted_survivors=len(self.agents.keys()-victims),
        )

    def metrics(self):
        return super().metrics() | self.conflict_metrics()

    def agent_rows(self):
        rows = super().agent_rows()
        by_actor, by_target = Counter(), Counter()
        stolen, lost, inflicted, suffered = Counter(), Counter(), Counter(), Counter()
        for e in self.conflict_events:
            i, j = e['actor'], e['target']
            by_actor[i] += 1
            by_target[j] += 1
            stolen[i] += e['units']
            lost[j] += e['units']
            inflicted[i] += e['damage']
            suffered[j] += e['damage']
        for r in rows:
            i = r['agent_id']
            r.update(hostile_attempts_made=by_actor[i], hostile_attempts_received=by_target[i],
                     stolen_units=stolen[i], lost_to_theft=lost[i], strike_damage_inflicted=inflicted[i],
                     strike_damage_received=suffered[i], guard_actions=self.guards[i])
        return rows

    def pair_rows(self):
        for r in super().pair_rows():
            i, j = r['agent_a'], r['agent_b']
            yield r | dict(attempts_a_to_b=self.hostile_attempts[i, j],
                           attempts_b_to_a=self.hostile_attempts[j, i],
                           successes_a_to_b=self.hostile_successes[i, j],
                           successes_b_to_a=self.hostile_successes[j, i])


class ConflictModel(MemoryModel):
    def __init__(self, base):
        nn.Module.__init__(self)
        self.aware = base.aware
        self.encoder, self.critic = copy.deepcopy(base.encoder), copy.deepcopy(base.critic)
        old = self.encoder[0]
        layer = nn.Linear(old.in_features+EXTRA, old.out_features)
        self.actor = nn.Linear(base.actor.in_features, len(ACTIONS))
        n = len(OLD_ACTIONS)
        with torch.no_grad():
            layer.weight.zero_()
            layer.weight[:, :old.in_features].copy_(old.weight)
            layer.bias.copy_(old.bias)
            self.actor.weight.zero_()
            self.actor.bias.fill_(NEW_BIAS)
            self.actor.weight[:n].copy_(base.actor.weight)
            self.actor.bias[:n].copy_(base.actor.bias)
        self.encoder[0] = layer

    def forward(self, x):
        n = len(ACTIONS)
        h = self.encoder(x[..., :-n])
        return self.actor(h).masked_fill(x[..., -n:] < .5, -1e9), self.critic(h).squeeze(-1)


def observations(w, model):
    ids, x = memory_obs(w, model)
    history = x.new_zeros((len(ids), EXTRA))
    mask = x.new_zeros((len(ids), len(ConflictAction)))
    for row, i in enumerate(ids):
        if w.conflict_mode == 'conflict':
            for slot, j in enumerate(w.nearby(i)[:SLOTS]):
                values = (bounded(w.hostile_attempts[j, i], 2.),
                          bounded(w.hostile_attempts[i, j], 2.),
                          bounded(w.hostile_successes[j, i], 2.),
                          bounded(w.hostile_successes[i, j], 2.),
                          recency(w.tick, w.last_hostility.get((i, j))))
                history[row, slot*len(FEATURES):(slot+1)*len(FEATURES)] = x.new_tensor(values)
        targets = w.hostile_targets(i)
        for k, a in enumerate(ConflictAction):
            mask[row, k] = w.can_guard(i) if a == ConflictAction.GUARD else a in targets
    n = len(OLD_ACTIONS)
    return ids, torch.cat((x[:, :-n], history, x[:, -n:], mask), dim=-1)


def save_model(model, path, **metadata):
    torch.save(dict(schema=SCHEMA, actions=[a.value for a in ACTIONS],
                    features=list(FEATURES), slots=SLOTS, aware=model.aware,
                    model=model.state_dict(), metadata=metadata), path)


def load_model(path):
    d = torch.load(path, map_location='cpu', weights_only=True)
    if d['schema'] != SCHEMA:
        return ConflictModel(load_memory(path)).eval()
    if (d['actions'] != [a.value for a in ACTIONS] or d['features'] != list(FEATURES)
            or d['slots'] != SLOTS):
        raise ValueError('Incompatible conflict checkpoint')
    from .economy_neural import EconomyActorCritic
    from .economy_f import OrderActorCritic
    from .skills import SkillModel
    from .manufacturing import ManufacturingModel
    base = MemoryModel(CooperationModel(SocialModel(FourGoodModel(
        ManufacturingModel(SkillModel(OrderActorCritic(EconomyActorCritic(), d['aware'])))))))
    m = ConflictModel(base)
    m.load_state_dict(d['model'])
    return m.eval()


def endpoint(w):
    r = memory_endpoint(w) | w.conflict_metrics()
    if r['hostile_attempts'] != r['theft_attempts']+r['strike_attempts']:
        raise RuntimeError('Conflict action partition mismatch')
    if r['hostile_attempts'] != sum(r[k] for k in (
            'successful_thefts', 'successful_strikes', 'guarded_attempts',
            'depleted_attempts', 'health_floor_attempts')):
        raise RuntimeError('Conflict outcome partition mismatch')
    if r['successful_thefts'] != r['food_stolen']+r['wood_stolen']:
        raise RuntimeError('Theft unit partition mismatch')
    if r['hostile_action_opportunities'] != r['theft_action_opportunities']+r['strike_action_opportunities']:
        raise RuntimeError('Conflict opportunity partition mismatch')
    if r['hostile_action_opportunities'] != r['prior_attacker_opportunities']+r['other_target_opportunities']:
        raise RuntimeError('Target opportunity partition mismatch')
    for n, d in (('theft_attempts', 'theft_action_opportunities'),
                 ('strike_attempts', 'strike_action_opportunities'),
                 ('attempts_against_prior_attackers', 'prior_attacker_opportunities'),
                 ('attempts_against_other_targets', 'other_target_opportunities'),
                 ('guard_actions', 'guard_opportunities'), ('guard_opportunities', 'agent_ticks')):
        if not 0 <= r[n] <= r[d]:
            raise RuntimeError('Conflict opportunity mismatch: '+n)
    if sum(w.hostile_attempts.values()) != r['hostile_attempts'] or sum(w.hostile_successes.values()) != r['successful_thefts']+r['successful_strikes']:
        raise RuntimeError('Directed conflict history mismatch')
    if r['hostile_attempts']+r['guard_actions']+r['gifts'] > r['agent_ticks']:
        raise RuntimeError('Interaction action budget exceeded')
    if r['targeted_survivors']+r['untargeted_survivors'] != r['population']:
        raise RuntimeError('Conflict survivor partition mismatch')
    if not r['successful_strikes'] <= r['strike_damage'] <= STRIKE_DAMAGE*r['successful_strikes']:
        raise RuntimeError('Strike damage accounting mismatch')
    return r


class ConflictTrainer(MemoryTrainer):
    def __init__(self, a):
        torch.manual_seed(a.seed)
        self.model = load_model(a.warm_start).train()
        self.reference = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=a.lr, eps=1e-5)
        self.a, self.horizon, self.entropy = a, a.horizon, a.entropy
        self.beta, self.gae_lambda = a.beta, a.gae_lambda
        self.episode, self.completed, self.last_kl = 0, [], 0.
        self.world = self.new_world()

    def new_world(self):
        a = self.a
        return ConflictWorld(WorldConfig(seed=a.seed+self.episode, population=a.agents),
                             a.layout, a.mode, a.ttl, True, a.half, a.bonus)

    @torch.no_grad()
    def collect(self, ticks):
        rows = []
        for _ in range(ticks):
            w = self.world
            ids, obs = observations(w, self.model)
            w.masked_opportunities += sum(w.redundant_order(i) is not None for i in ids)
            logits, values = self.model(obs)
            dist = Categorical(logits=logits)
            acts = dist.sample()
            logp = dist.log_prob(acts)
            previous = [economy_potential(w, i) for i in ids]
            w.step({i: ACTIONS[j] for i, j in zip(ids, acts.tolist())})
            next_ids, next_obs = observations(w, self.model)
            boundary = not next_ids or w.tick >= self.horizon
            next_values = dict(zip(next_ids, self.model(next_obs)[1].tolist())) if next_ids else {}
            for j, i in enumerate(ids):
                alive = i in w.agents
                # Exactly the Phase 7C individual reward and waste penalties.
                r = (.1+GAMMA*economy_potential(w, i) if alive else -5.)-previous[j]
                if i in w.last_food_waste:
                    r -= .02+.08*w.last_food_waste[i]/w.config.food_hunger_relief
                if i in w.last_burn_waste:
                    r -= .02+.08*w.last_burn_waste[i]/w.economy.warmth_relief
                rows.append(dict(key=(self.episode, i), obs=obs[j], action=acts[j],
                                 logp=logp[j], value=values[j].item(), reward=r,
                                 next_value=next_values.get(i, 0.), boundary=boundary or not alive))
            if boundary:
                endpoint(w)
                self.completed.append(w.metrics())
                self.episode += 1
                self.world = self.new_world()
        return rows


def settings(a):
    return configuration(a) | dict(schema=SCHEMA, conflict_features=list(FEATURES),
                                   conflict_action_bias=NEW_BIAS, strike_damage=STRIKE_DAMAGE,
                                   direct_health_floor=1,
                                   reward='unchanged Phase 7C individual survival potential',
                                   conflict_timing='pre-action snapshot; gifts reserve original stock; guard; hostile debits and credits; market; survival')


def train(a):
    t = ConflictTrainer(a)
    fresh(a.out)
    cfg = settings(a) | dict(reference_sha256=hashlib.sha256(a.warm_start.read_bytes()).hexdigest())
    (a.out/'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    keys = ('neural_survival', 'neural_mean_lifetime', 'trades', 'gifts',
            'hostile_attempts', 'theft_attempts', 'successful_thefts', 'strike_attempts',
            'successful_strikes', 'guard_actions', 'guarded_attempts',
            'hostile_action_opportunities', 'attempts_against_prior_attackers',
            'prior_attacker_opportunities', 'strike_damage')
    with (a.out/'training.csv').open('w', newline='', encoding='utf-8') as f, \
         (a.out/'episodes.jsonl').open('w', encoding='utf-8') as ef:
        wr = csv.writer(f)
        wr.writerow(['update', 'samples', 'episodes', *['recent_'+k for k in keys],
                     'loss', 'policy_loss', 'value_loss', 'entropy', 'reference_kl'])
        for u in range(1, a.updates+1):
            before = len(t.completed)
            rows = t.collect(a.rollout)
            loss = t.update(rows)
            for m in t.completed[before:]:
                ef.write(json.dumps({'update': u, **m})+'\n')
            ef.flush()
            recent = t.completed[-10:]
            av = lambda k: sum(m[k] for m in recent)/len(recent) if recent else None
            wr.writerow([u, len(rows), len(t.completed), *[av(k) for k in keys], *loss, t.last_kl])
            f.flush()
            if u == 1 or u % 10 == 0 or u == a.updates:
                print(a.mode, u, 'survival', av('neural_survival'), 'thefts',
                      av('successful_thefts'), 'strikes', av('successful_strikes'),
                      'guards', av('guard_actions'), flush=True)
            if u % 25 == 0 or u == a.updates:
                for name in (f'update-{u:04d}.pt', 'latest.pt'):
                    save_model(t.model, a.out/name, **cfg, update=u)


@torch.no_grad()
def run_horizons(seed, horizons, agents, net, layout, mode, ttl, half, bonus):
    w = ConflictWorld(WorldConfig(seed=seed, population=agents), layout, mode,
                      ttl, True, half, bonus)
    rng = torch.Generator().manual_seed(seed+100000)
    for h in sorted(horizons):
        while w.tick < h and w.agents:
            ids, x = observations(w, net)
            w.masked_opportunities += sum(w.redundant_order(i) is not None for i in ids)
            logits = net(x)[0]
            idx = torch.multinomial(logits.softmax(-1), 1, generator=rng).squeeze(-1)
            w.step({i: ACTIONS[j] for i, j in zip(ids, idx.tolist())})
        final = h == max(horizons)
        yield h, endpoint(w), w.agent_rows(), list(w.pair_rows()), (
            list(w.conflict_events) if final else []), (list(w.history_events) if final else [])


def summarise(rows):
    keys = ('policy', 'mode', 'layout', 'horizon')
    summary = []
    for key in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        g = [r for r in rows if tuple(r[k] for k in keys) == key]
        s = {k: sum(r[k] for r in g) for k in g[0]
             if k not in keys+('seed', 'initial_separation')}
        ratio = lambda n, d: s[n]/s[d] if s[d] else None
        summary.append(dict(zip(keys, key)) | dict(
            worlds=len(g), survival=ratio('population', 'initial_population'),
            mean_lifetime=ratio('agent_ticks', 'initial_population'),
            hostile_action_rate=ratio('hostile_attempts', 'hostile_action_opportunities'),
            theft_action_rate=ratio('theft_attempts', 'theft_action_opportunities'),
            theft_success_rate=ratio('successful_thefts', 'theft_attempts'),
            strike_action_rate=ratio('strike_attempts', 'strike_action_opportunities'),
            strike_success_rate=ratio('successful_strikes', 'strike_attempts'),
            guard_action_rate=ratio('guard_actions', 'guard_opportunities'),
            guarded_attempt_fraction=ratio('guarded_attempts', 'hostile_attempts'),
            prior_attacker_rate=ratio('attempts_against_prior_attackers', 'prior_attacker_opportunities'),
            other_target_rate=ratio('attempts_against_other_targets', 'other_target_opportunities'),
            targeted_survival=ratio('targeted_survivors', 'hostile_targets'),
            untargeted_survival=(s['untargeted_survivors']/(s['initial_population']-s['hostile_targets'])
                                 if s['initial_population'] > s['hostile_targets'] else None),
            gift_rate=ratio('gifts', 'gift_opportunity_ticks'),
            contact_fraction=ratio('contact_agent_ticks', 'agent_ticks'),
            adjacent_fraction=ratio('adjacent_agent_ticks', 'agent_ticks'),
            mean_initial_separation=sum(r['initial_separation'] for r in g)/len(g)) | s)
    return summary


def evaluate(a):
    cases = [(label, load_model(Path(p)), mode) for label, p, mode in a.case]
    cfg = settings(a) | dict(checkpoint_sha256={
        label: hashlib.sha256(Path(p).read_bytes()).hexdigest() for label, p, _ in a.case})
    fresh(a.out)
    (a.out/'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    rows, done = [], 0
    total = len(cases)*len(a.seeds)
    keys = ('policy', 'mode', 'layout', 'horizon')
    with (a.out/'raw.csv').open('w', newline='', encoding='utf-8') as rf, \
         (a.out/'agents.csv').open('w', newline='', encoding='utf-8') as af, \
         (a.out/'pairs.csv').open('w', newline='', encoding='utf-8') as pf, \
         (a.out/'conflicts.csv').open('w', newline='', encoding='utf-8') as cf, \
         (a.out/'gifts.csv').open('w', newline='', encoding='utf-8') as gf:
        rw = aw = pw = None
        cw = csv.DictWriter(cf, fieldnames=[*keys, 'seed', *EVENT_FIELDS])
        cw.writeheader()
        gw = csv.DictWriter(gf, fieldnames=[*keys, 'seed', 'tick', 'donor', 'recipient',
            'good', 'recipient_in_need', 'recipient_stock_before', 'donor_stock_before',
            'prior_received', 'prior_given', 'prior_contacts', 'prior_trades'])
        gw.writeheader()
        for label, net, mode in cases:
            for seed in a.seeds:
                for h, r, people, pairs, events, gifts in run_horizons(
                        seed, a.horizons, a.agents, net, a.layout, mode,
                        a.ttl, a.half, a.bonus):
                    prefix = dict(policy=label, mode=mode, layout=a.layout, horizon=h, seed=seed)
                    row = prefix | r
                    rows.append(row)
                    if rw is None:
                        rw = csv.DictWriter(rf, fieldnames=list(row))
                        rw.writeheader()
                    rw.writerow(row)
                    for p in people:
                        entry = prefix | p
                        if aw is None:
                            aw = csv.DictWriter(af, fieldnames=list(entry))
                            aw.writeheader()
                        aw.writerow(entry)
                    for p in pairs:
                        entry = prefix | p
                        if pw is None:
                            pw = csv.DictWriter(pf, fieldnames=list(entry))
                            pw.writeheader()
                        pw.writerow(entry)
                    cw.writerows(prefix | e for e in events)
                    gw.writerows(prefix | e for e in gifts)
                    for f in (rf, af, pf, cf, gf):
                        f.flush()
                done += 1
                print(f'{done}/{total} {label} {seed} survival={r["population"]} '
                      f'thefts={r["successful_thefts"]} strikes={r["successful_strikes"]} '
                      f'guards={r["guard_actions"]}', flush=True)
    write_csv(a.out/'summary.csv', summarise(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    t, e = sub.add_parser('train'), sub.add_parser('evaluate')
    for q in (t, e):
        q.add_argument('--layout', choices=LAYOUTS, default='regional')
        q.add_argument('--agents', type=int, default=20)
        q.add_argument('--ttl', type=int, default=12)
        q.add_argument('--half', type=int, default=25)
        q.add_argument('--bonus', type=float, default=1.)
        q.add_argument('--out', type=Path, required=True)
    t.add_argument('--mode', choices=MODES, default='conflict')
    t.add_argument('--warm-start', type=Path, required=True)
    for k, v in [('seed', 34000), ('horizon', 1000), ('rollout', 128), ('updates', 100)]:
        t.add_argument('--'+k, type=int, default=v)
    for k, v in [('lr', .0001), ('entropy', .02), ('beta', 1.), ('gae-lambda', .98)]:
        t.add_argument('--'+k, type=float, default=v)
    e.add_argument('--case', nargs=3, action='append', required=True,
                   metavar=('LABEL', 'CHECKPOINT', 'MODE'))
    e.add_argument('--seeds', type=int, nargs='+', required=True)
    e.add_argument('--horizons', type=int, nargs='+', default=[1000, 2000])
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.agents < 2 or a.agents % 2 or min(a.ttl, a.half) < 1 or not 0 <= a.bonus <= 2:
        p.error('Invalid world settings')
    if a.command == 'train':
        if (min(a.horizon, a.rollout, a.updates) < 1 or a.seed < 0 or
                not 0 < a.lr <= .01 or not 0 <= a.beta <= 100 or
                not 0 <= a.entropy <= 1 or not 0 <= a.gae_lambda <= 1):
            p.error('Invalid training settings')
        train(a)
    else:
        if (min(a.horizons) < 1 or min(a.seeds) < 0 or
                any(m not in MODES for _, _, m in a.case) or
                any(len(x) != len(set(x)) for x in (a.seeds, a.horizons, [l for l, _, _ in a.case]))):
            p.error('Invalid evaluation settings')
        evaluate(a)


if __name__ == '__main__':
    main()
