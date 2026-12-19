"""Phase 7F: frozen-policy, paired environmental shock experiments."""
import argparse
import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch

from .conflict import ACTIONS, ConflictWorld, endpoint, load_model, observations
from .economy_b import fresh, write_csv
from .geography import LAYOUTS
from .model import Resource, WorldConfig

SHOCKS = {
    'control': (), 'food': (Resource.FOOD,), 'wood': (Resource.WOOD,),
    'combined': (Resource.FOOD, Resource.WOOD),
}
MODES = ('full', 'all_blind')
GOODS = (Resource.FOOD, Resource.WOOD)
FLOWS = ('agent_ticks', 'deaths', 'cold_deaths', 'trades', 'food_gathered',
         'wood_gathered', 'food_consumed', 'wood_burned', 'tools_crafted',
         'gifts', 'hostile_attempts')


def ratio(n, d):
    return n / d if d else None


def stock(w, g):
    return sum(t.quantity for t in w.tiles.values() if t.resource == g)


class StressWorld(ConflictWorld):
    """Only environmental supply changes; no agent or policy state is reset."""
    def __init__(self, config, layout='regional', mode='full', ttl=12, half=25, bonus=1.):
        if mode not in MODES:
            raise ValueError('Unknown memory condition')
        super().__init__(config, layout, 'conflict' if mode == 'full' else 'blind',
                         ttl, True, half, bonus)
        self.memory_mode = 'memory' if mode == 'full' else 'blind'
        self.initial_stock = {g: stock(self, g) for g in GOODS}
        self.removed = dict.fromkeys(GOODS, 0)
        self.shock_started = False
        self.shock_exposed = False
        self.shock_end = None
        self._original_configs = None
        self._regrowth_at_start = {}
        self._targeted = ()

    def regrowth(self, g):
        return self.total_regrown_food if g == Resource.FOOD else self.total_regrown_wood

    def begin_shock(self, name, onset, duration, loss):
        if (self.shock_started or name not in SHOCKS or self.tick > onset
                or (self.agents and self.tick != onset) or duration < 1
                or not 1 <= loss <= 100):
            raise ValueError('Invalid or repeated intervention')
        self.shock_started = True
        self.shock_end = onset + duration
        if not self.agents or name == 'control':
            return
        self.shock_exposed = True
        self._targeted = SHOCKS[name]
        self._original_configs = self.config, self.economy
        for g in self._targeted:
            self._regrowth_at_start[g] = self.regrowth(g)
        for t in self.tiles.values():
            if t.resource in self._targeted:
                remaining = t.quantity * (100-loss) // 100
                self.removed[t.resource] += t.quantity - remaining
                t.quantity = remaining
        if Resource.FOOD in self._targeted:
            self.config = replace(self.config, food_regrowth_interval=self.shock_end+1)
        if Resource.WOOD in self._targeted:
            self.economy = replace(self.economy, wood_regrowth_interval=self.shock_end+1)

    def finish_shock(self):
        if self._original_configs is None:
            return
        if self.agents and self.tick < self.shock_end:
            raise ValueError('Cannot end an active shock early')
        for g in self._targeted:
            if self.regrowth(g) != self._regrowth_at_start[g]:
                raise RuntimeError('Targeted regrowth during shock')
        self.config, self.economy = self._original_configs
        self._original_configs = None

    def step(self, actions):
        r = super().step(actions)
        if self.shock_end is not None and (self.tick >= self.shock_end or not self.agents):
            self.finish_shock()
        return r

    def check_stock(self):
        for g in GOODS:
            if self.initial_stock[g] + self.regrowth(g) != (
                    stock(self, g) + self.total_gathered[g] + self.removed[g]):
                raise RuntimeError('World stock accounting mismatch: '+g.value)


def snapshot(w, tick):
    w.check_stock()
    m = w.metrics()
    n = m['population']
    return dict(tick=tick, actual_tick=w.tick, population=n,
                initial_population=m['initial_population'], agent_ticks=m['agent_ticks'],
                deaths=m['deaths'], cold_deaths=m['cold_deaths'], trades=m['trades'],
                food_gathered=m['total_gathered']['food'], wood_gathered=m['total_gathered']['wood'],
                food_consumed=m['total_consumed_food'], wood_burned=m['wood_burned'],
                tools_crafted=m['tools_crafted'], gifts=m['gifts'], hostile_attempts=m['hostile_attempts'],
                world_food=m['world_resources']['food'], world_wood=m['world_resources']['wood'],
                food_inventory=m['agent_inventory']['food'], wood_inventory=m['agent_inventory']['wood'],
                food_regrown=w.total_regrown_food, wood_regrown=w.total_regrown_wood,
                food_removed=w.removed[Resource.FOOD], wood_removed=w.removed[Resource.WOOD],
                shock_exposed=int(w.shock_exposed), mean_health=m['mean_health'],
                mean_hunger=m['mean_hunger'], mean_warmth=m['mean_warmth'],
                circulating_coins=m['circulating_coins'], estate_coins=m['estate_coins'],
                cash_gini=m['cash_gini'], money_supply=m['money_supply'],
                food_per_living=ratio(m['agent_inventory']['food'], n),
                wood_per_living=ratio(m['agent_inventory']['wood'], n))


def interval(start, end):
    d = {k: end[k]-start[k] for k in FLOWS}
    if min(d.values()) < 0:
        raise RuntimeError('Non-monotonic cumulative counter')
    return dict(start=start['tick'], end=end['tick'], population_start=start['population'],
                population_end=end['population'], retention=ratio(end['population'], start['population']),
                **d, **{k+'_per_100_agent_ticks': ratio(100*d[k], d['agent_ticks'])
                        for k in FLOWS if k != 'agent_ticks'})


def advance(w, target, choose):
    while w.agents and w.tick < target:
        w.step(choose(w))


def run_branches(w, rng, choose, horizons, shocks, onset, duration, loss, sample):
    """Common prefix, copied world and sampler state; choose(world, rng) is injected."""
    end = onset + duration
    early = end + duration
    targets = sorted(set(range(0, max(horizons)+1, sample)) |
                     {onset-duration, onset, end, early, *horizons})
    prefix = []
    for t in (t for t in targets if t <= onset):
        advance(w, t, lambda world: choose(world, rng))
        prefix.append(snapshot(w, t))
    for shock in shocks:
        branch, branch_rng = copy.deepcopy(w), copy.deepcopy(rng)
        rows = [r.copy() for r in prefix]
        branch.begin_shock(shock, onset, duration, loss)
        raw = []
        for t in (t for t in targets if t > onset):
            advance(branch, t, lambda world: choose(world, branch_rng))
            r = snapshot(branch, t)
            rows.append(r)
            if t in horizons:
                raw.append(dict(horizon=t, **r, mean_lifetime=r['agent_ticks']/r['initial_population']))
                endpoint(branch)
        yield shock, rows, raw


@torch.no_grad()
def neural_actions(w, rng, model):
    ids, x = observations(w, model)
    w.masked_opportunities += sum(w.redundant_order(i) is not None for i in ids)
    idx = torch.multinomial(model(x)[0].softmax(-1), 1, generator=rng).squeeze(-1)
    return {i: ACTIONS[j] for i, j in zip(ids, idx.tolist())}


def summarise(raw, periods):
    groups = sorted({(r['mode'], r['shock'], r['horizon']) for r in raw})
    control = {(r['mode'], r['seed'], r['horizon']): r for r in raw if r['shock']=='control'}
    paired, summary = [], []
    for r in raw:
        c = control[r['mode'], r['seed'], r['horizon']]
        paired.append(dict(mode=r['mode'], shock=r['shock'], seed=r['seed'], horizon=r['horizon'],
                           survivors=r['population'], control_survivors=c['population'],
                           survival_gap=(r['population']-c['population'])/r['initial_population'],
                           lifetime_gap=r['mean_lifetime']-c['mean_lifetime']))
    for mode, shock, h in groups:
        rows = [r for r in raw if (r['mode'], r['shock'], r['horizon']) == (mode, shock, h)]
        ps = [p for p in paired if (p['mode'], p['shock'], p['horizon']) == (mode, shock, h)]
        n = len(rows)
        s = {k: sum(r[k] for r in rows) for k in ('population','initial_population',*FLOWS)}
        summary.append(dict(mode=mode, shock=shock, horizon=h, worlds=n,
                            survival=ratio(s['population'], s['initial_population']),
                            mean_lifetime=sum(r['mean_lifetime'] for r in rows)/n,
                            mean_control_survival_gap=sum(p['survival_gap'] for p in ps)/n,
                            worlds_alive_at_end=sum(r['population']>0 for r in rows),
                            exposed_worlds=sum(r['shock_exposed'] for r in rows),
                            mean_food_removed=sum(r['food_removed'] for r in rows)/n,
                            mean_wood_removed=sum(r['wood_removed'] for r in rows)/n,
                            mean_estate_coins=sum(r['estate_coins'] for r in rows)/n,
                            **s, **{k+'_per_100_agent_ticks': ratio(100*s[k], s['agent_ticks'])
                                    for k in FLOWS if k != 'agent_ticks'}))
    recovery = []
    for mode, shock, start, end in sorted({(p['mode'], p['shock'], p['start'], p['end']) for p in periods}):
        rows = [p for p in periods if (p['mode'],p['shock'],p['start'],p['end']) == (mode,shock,start,end)]
        ctr = [p for p in periods if (p['mode'],p['shock'],p['start'],p['end']) == (mode,'control',start,end)]
        s = {k:sum(r[k] for r in rows) for k in ('population_start','population_end',*FLOWS)}
        c = {k:sum(r[k] for r in ctr) for k in ('population_end',*FLOWS)}
        rates = {k:ratio(100*s[k],s['agent_ticks']) for k in FLOWS if k!='agent_ticks'}
        control_rates = {k:ratio(100*c[k],c['agent_ticks']) for k in rates}
        recovery.append(dict(mode=mode, shock=shock, phase=rows[0]['phase'], start=start, end=end,
                             worlds=len(rows), retention=ratio(s['population_end'],s['population_start']),
                             control_population_end=c['population_end'], **s,
                             **{k+'_per_100_agent_ticks':v for k,v in rates.items()},
                             **{k+'_rate_vs_control':ratio(v,control_rates[k]) if v is not None else None
                                for k,v in rates.items()}))
    return summary, paired, recovery


def evaluate(a):
    model = load_model(a.checkpoint)
    fresh(a.out)
    config = vars(a) | dict(checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                            torch_version=torch.__version__, depletion_rule='floor(tile_stock * retained_fraction)')
    (a.out/'config.json').write_text(json.dumps(config, default=str, indent=2))
    raw, timeline, periods = [], [], []
    for mode in a.modes:
        for seed in a.seeds:
            w = StressWorld(WorldConfig(seed=seed,population=a.agents),a.layout,mode,a.ttl,a.half,a.bonus)
            rng = torch.Generator().manual_seed(seed+100000)
            for shock, rows, finals in run_branches(w,rng,lambda world,r:neural_actions(world,r,model),
                    a.horizons,a.shocks,a.onset,a.duration,a.loss,a.sample):
                meta = dict(mode=mode, shock=shock, seed=seed)
                raw.extend(meta|r for r in finals)
                timeline.extend(meta|r for r in rows)
                by_tick = {r['tick']:r for r in rows}
                end = a.onset+a.duration
                early = end+a.duration
                windows = [('pre',a.onset-a.duration,a.onset),('shock',a.onset,end),
                           ('early_recovery',end,early)]
                windows += [('long_recovery',early,h) for h in a.horizons if h>early]
                periods.extend(meta|dict(phase=phase)|interval(by_tick[s],by_tick[t])
                               for phase,s,t in windows)
                print(mode, seed, shock, [(r['horizon'],r['population']) for r in finals],flush=True)
            # Save completed paired blocks, so a long run has inspectable partial results.
            summary, paired, recovery = summarise(raw,periods)
            for name,data in [('raw',raw),('timeline',timeline),('periods',periods),
                              ('summary',summary),('paired',paired),('recovery',recovery)]:
                write_csv(a.out/(name+'.csv'),data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',required=True)
    p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES))
    p.add_argument('--shocks',nargs='+',choices=SHOCKS,default=list(SHOCKS))
    p.add_argument('--horizons',type=int,nargs='+',default=[5000])
    p.add_argument('--onset',type=int,default=2000)
    p.add_argument('--duration',type=int,default=500)
    p.add_argument('--loss',type=int,default=80)
    p.add_argument('--sample',type=int,default=250)
    p.add_argument('--agents',type=int,default=20)
    p.add_argument('--layout',choices=LAYOUTS,default='regional')
    p.add_argument('--ttl',type=int,default=12)
    p.add_argument('--half',type=int,default=25)
    p.add_argument('--bonus',type=float,default=1.)
    a = p.parse_args()
    if (any(len(x)!=len(set(x)) for x in (a.seeds,a.modes,a.shocks,a.horizons))
        or 'control' not in a.shocks or not 1<=a.loss<=100 or a.duration<1 or a.onset<a.duration
        or min(a.horizons)<a.onset+2*a.duration or min(a.sample,a.ttl,a.half)<1
        or a.agents<2 or a.agents%2 or not 0<=a.bonus<=2):
        p.error('Invalid or duplicate experiment settings; include a control and complete recovery window')
    a.horizons.sort()
    evaluate(a)


if __name__ == '__main__':
    main()
