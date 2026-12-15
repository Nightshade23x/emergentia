"""Phase 6H: episode-boundary geographical curriculum, with fixed regional control."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from random import Random
import torch
from .economy_b import fresh
from .four_goods import configuration, save_model
from .geography import RegionalWorld, regionalise, separation, JITTER
from .geography_train import RegionalTrainer, KEYS

SCHEDULES = ('curriculum', 'regional')
LEVELS = (0., .35, .65, 1.)


def concentration(episode, schedule, stage_episodes=3):
    if schedule not in SCHEDULES or episode < 0 or stage_episodes < 1:
        raise ValueError('Invalid curriculum settings')
    return 1. if schedule == 'regional' else LEVELS[min(episode // stage_episodes, 3)]


def concentrate(w, strength):
    """Apply a prefix of a deterministic permutation into the exact 6G regional map.

    Strength is fraction of swaps, not fraction of distance or of geographical area.
    No resource is added/removed; swaps only touch resource-bearing tiles.
    """
    if w.tick or any(w.total_gathered.values()) or w.layout != 'dispersed' or not 0 <= strength <= 1:
        raise ValueError('Expected a fresh dispersed world and strength in [0,1]')
    if strength == 0:
        return
    original = w.tiles.copy()
    axis, order = regionalise(w)
    target = w.tiles.copy()
    if strength < 1:
        w.tiles.clear(); w.tiles.update(original)
        positions = sorted(p for p,t in original.items() if t.resource is not None)
        Random(w.config.seed+671924).shuffle(positions)
        # Identity, not equality, is needed because many tiles have equal values.
        work = original.copy()
        locations = {id(t):p for p,t in work.items()}
        swaps = []
        for p in positions:
            q = locations[id(target[p])]
            if p == q:
                continue
            first, second = work[p], work[q]
            work[p], work[q] = second, first
            locations[id(first)], locations[id(second)] = q, p
            swaps.append((p,q))
        for p,q in swaps[:round(strength*len(swaps))]:
            w.tiles[p],w.tiles[q] = w.tiles[q],w.tiles[p]
    w.layout = 'regional' if strength == 1 else 'intermediate'
    w.region_axis,w.region_order = axis,order
    w.initial_separation = separation(w)


class GeographyCurriculumTrainer(RegionalTrainer):
    def new_world(self):
        if self.episode:
            self.completed[-1]['concentration'] = self.world.concentration
            self.completed[-1]['episode_seed'] = self.world.config.seed
        # RegionalTrainer performs inherited conservation and specialisation checks.
        w = super().new_world()
        w.concentration = concentration(self.episode,self.a.schedule,self.a.stage_episodes)
        concentrate(w,w.concentration)
        return w


def train(a):
    # The base trainer constructs the original dispersed world before permutation.
    a.layout = 'dispersed'
    t = GeographyCurriculumTrainer(a)
    fresh(a.out)
    cfg = configuration(a) | dict(reference_sha256=hashlib.sha256(a.warm_start.read_bytes()).hexdigest(),
        curriculum_levels=LEVELS, jitter_fraction=JITTER, schedule_unit='completed_episodes',
        layout_rule='prefix of deterministic tile swaps into exact Phase 6G regional map',
        checkpoint_schema='four-good-v1', reward='unchanged Phase 6F')
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    with (a.out/'training.csv').open('w',newline='',encoding='utf-8') as f, (a.out/'episodes.jsonl').open('w',encoding='utf-8') as ef:
        wr=csv.writer(f)
        wr.writerow(['update','samples','episodes','current_concentration','current_separation','recent_same_stage_episodes',
            *['recent_'+k for k in KEYS],'loss','policy_loss','value_loss','entropy','reference_kl'])
        for u in range(1,a.updates+1):
            before=len(t.completed); rows=t.collect(a.rollout); loss=t.update(rows)
            for m in t.completed[before:]:
                ef.write(json.dumps({'update':u,**m})+'\n')
            ef.flush()
            recent=[m for m in t.completed if m['concentration']==t.world.concentration][-10:]
            av=lambda k:sum(m[k] for m in recent)/len(recent) if recent else None
            wr.writerow([u,len(rows),len(t.completed),t.world.concentration,t.world.initial_separation,len(recent),
                         *[av(k) for k in KEYS],*loss,t.last_kl]);f.flush()
            if u==1 or u%10==0 or u==a.updates or any(m['concentration']!=t.world.concentration for m in t.completed[before:]):
                print(f'{a.schedule} {u}/{a.updates} | episodes={len(t.completed)} | concentration={t.world.concentration:.2f} | same-stage survival={av("neural_survival")} | persistent5={av("persistent_5")}',flush=True)
            if u%a.save_every==0 or u==a.updates:
                for name in (f'update-{u:04d}.pt','latest.pt'):
                    save_model(t.model,a.out/name,**cfg,update=u,completed_episodes=len(t.completed),current_concentration=t.world.concentration)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True);q=sub.add_parser('train')
    q.add_argument('--schedule',choices=SCHEDULES,required=True)
    q.add_argument('--mode',choices=['market'],default='market')
    q.add_argument('--warm-start',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
    for k,v in [('agents',20),('ttl',12),('half',25),('seed',31000),('horizon',1000),('rollout',128),('updates',150),('save-every',25),('stage-episodes',3)]:
        q.add_argument('--'+k,type=int,default=v)
    for k,v in [('bonus',1.),('lr',.0001),('entropy',.02),('beta',1.),('gae-lambda',.98)]:
        q.add_argument('--'+k,type=float,default=v)
    a=p.parse_args()
    if (a.agents<2 or a.agents%2 or min(a.ttl,a.half,a.horizon,a.rollout,a.updates,a.save_every,a.stage_episodes)<1
        or a.seed<0 or not 0<=a.bonus<=2 or not 0<a.lr<=.01 or not 0<=a.beta<=100 or not 0<=a.entropy<=1 or not 0<=a.gae_lambda<=1):
        p.error('Invalid training settings')
    if a.schedule=='curriculum' and a.updates*a.rollout <= 3*a.stage_episodes*a.horizon:
        p.error('Training budget must allow time at full concentration')
    torch.set_num_threads(1);train(a)


if __name__=='__main__':main()
