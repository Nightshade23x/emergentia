"""Read-only economic research viewer and headless time-series recorder."""
import argparse
import csv
import json
from collections import Counter, deque
from pathlib import Path

import torch
from .economy import ECON_ACTIONS, GOODS, EconomyConfig
from .economy_b import STAGES, fresh
from .economy_c import MixedWorld, MixedPolicy, learner_observations
from .economy_neural import load_economy
from .model import Resource, WorldConfig
from .viewer import COLORS, RESOURCE_COLORS


class ResearchSession:
    def __init__(self, world, policy, steps):
        self.world, self.policy, self.steps = world, policy, steps
        self.actions = {}
        self.deaths = ()
        self.events = deque(maxlen=50)
        self.links = deque(maxlen=100)
        self.history = deque(maxlen=600)
        self.flows = Counter()
        self.history.append(self.snapshot())

    @property
    def finished(self):
        return self.world.tick >= self.steps or not self.world.agents

    def advance(self):
        """Exactly one normal joint decision and world step; no extra sampling."""
        if self.finished:
            return False
        w = self.world
        positions = {i:a.position for i,a in w.agents.items()}
        before = len(w.ledger)
        self.actions = self.policy.choose_actions(w)
        result = w.step(self.actions)
        self.deaths = result.deaths
        for t in w.ledger[before:]:
            buyer = 'neural' if t.buyer in w.learners else 'scripted'
            seller = 'neural' if t.seller in w.learners else 'scripted'
            self.flows[f'{seller}_to_{buyer}_{t.good}'] += 1
            self.flows[f'{buyer}_to_{seller}_coins'] += t.price
            self.events.append(f'{t.tick:4}  #{t.seller:02} -> #{t.buyer:02}  {t.good}  {t.price}c')
            self.links.append((t.tick, positions[t.seller], positions[t.buyer], t.good))
        for aid in result.deaths:
            self.events.append(f'{w.tick:4}  Agent #{aid:02} died')
        self.history.append(self.snapshot())
        return True

    @torch.no_grad()
    def probabilities(self, aid):
        """Current-state distribution, not an explanation of the last action."""
        if aid not in self.world.agents or aid not in self.world.learners:
            return []
        ids, obs = learner_observations(self.world)
        logits, _ = self.policy.neural.model(obs[ids.index(aid):ids.index(aid)+1])
        probs = logits.softmax(-1)[0].tolist()
        return sorted(((a.value,p) for a,p in zip(ECON_ACTIONS,probs) if p>0), key=lambda v:-v[1])

    def snapshot(self):
        w = self.world
        result = dict(tick=w.tick, population=len(w.agents), trades=len(w.ledger),
                      circulating_coins=sum(w.coins.values()), estate_coins=w.dead_coins,
                      food_gathered=w.total_gathered[Resource.FOOD], wood_gathered=w.total_gathered[Resource.WOOD],
                      food_consumed=w.total_consumed_food, wood_burned=w.total_wood_burned,
                      order_replacements=w.order_events['replaced'], valid_orders=w.valid_orders,
                      pending_orders=len(w.pending))
        for label, cohort in [('neural',w.learners),('scripted',w.initial_ids-w.learners)]:
            alive = cohort & w.agents.keys()
            result[f'{label}_alive'] = len(alive)
            result[f'{label}_coins'] = sum(w.coins[i] for i in alive)
            result[f'{label}_no_coins'] = sum(w.coins[i]==0 for i in alive)
            result[f'{label}_food'] = sum(w.agents[i].inventory[Resource.FOOD] for i in alive)
            result[f'{label}_wood'] = sum(w.agents[i].inventory[Resource.WOOD] for i in alive)
            result[f'{label}_no_food'] = sum(w.agents[i].inventory[Resource.FOOD]==0 for i in alive)
            result[f'{label}_no_wood'] = sum(w.agents[i].inventory[Resource.WOOD]==0 for i in alive)
        for seller in ('neural','scripted'):
            for buyer in ('neural','scripted'):
                for good in ('food','wood','coins'):
                    key=f'{seller}_to_{buyer}_{good}'
                    result[key]=self.flows[key]
        return result


def run_viewer(session, speed=15):
    try:
        import pygame as pg
    except ImportError as exc:
        raise SystemExit('Install pygame-ce: python -m pip install -e ".[view]"') from exc
    pg.init()
    try:
        w = session.world
        cell = max(6,min(22,704//w.config.width,528//w.config.height))
        map_w,map_h = w.config.width*cell,w.config.height*cell
        ox,oy=12,64
        sx=ox+map_w+18
        width,height=sx+440,max(800,oy+map_h+210)
        screen=pg.display.set_mode((width,height))
        pg.display.set_caption('Emergentia | Economic research viewer')
        font=pg.font.SysFont('consolas',15)
        small=pg.font.SysFont('consolas',13)
        bold=pg.font.SysFont('consolas',19,bold=True)
        clock=pg.time.Clock()
        bg=(15,23,32); panel=(27,38,51); fg=(228,235,244); muted=(160,178,196)
        neural=(173,139,250); scripted=(74,200,230); gold=(245,202,105)
        selected=min(w.agents,default=None); paused=True; accumulator=0.; running=True; show_ids=True
        cached_key=None; cached_probs=[]
        def text(value,x,y,color=fg,f=font):
            screen.blit(f.render(str(value),True,color),(x,y))
        def bar(label,value,x,y,color):
            text(f'{label:<7} {value:3}',x,y)
            pg.draw.rect(screen,(56,68,82),(x+120,y+4,255,10),border_radius=4)
            pg.draw.rect(screen,color,(x+120,y+4,round(255*max(0,min(100,value))/100),10),border_radius=4)
        def center(pos):
            return (ox+pos[0]*cell+cell//2,oy+pos[1]*cell+cell//2)
        while running:
            dt=min(clock.tick(60)/1000,.25)
            for event in pg.event.get():
                if event.type==pg.QUIT: running=False
                elif event.type==pg.KEYDOWN:
                    if event.key==pg.K_ESCAPE: running=False
                    elif event.key==pg.K_SPACE: paused=not paused; accumulator=0.
                    elif event.key==pg.K_n and paused: session.advance()
                    elif event.key in (pg.K_UP,pg.K_RIGHT): speed=min(120,speed+5)
                    elif event.key in (pg.K_DOWN,pg.K_LEFT): speed=max(1,speed-5)
                    elif event.key==pg.K_i: show_ids=not show_ids
                    elif event.key==pg.K_TAB:
                        ids=sorted(w.agents)
                        if ids: selected=ids[(ids.index(selected)+1)%len(ids)] if selected in ids else ids[0]
                elif event.type==pg.MOUSEBUTTONDOWN and event.button==1:
                    x,y=event.pos
                    if ox<=x<ox+map_w and oy<=y<oy+map_h:
                        pos=((x-ox)//cell,(y-oy)//cell)
                        selected=next((i for i,a in w.agents.items() if a.position==pos),selected)
            if not running: break
            if not paused and not session.finished:
                accumulator+=dt*speed
                while accumulator>=1 and not session.finished:
                    session.advance(); accumulator-=1
            screen.fill(bg)
            text('EMERGENTIA / ECONOMIC LAB',ox,10,f=bold)
            status='EXTINCT' if not w.agents else 'COMPLETE' if session.finished else 'PAUSED' if paused else 'RUNNING'
            text(f'Tick {w.tick}/{session.steps}   {status}   {speed} ticks/s   Seed {w.config.seed}',ox,37,gold)
            for pos,tile in w.tiles.items():
                x,y=pos; rect=pg.Rect(ox+x*cell,oy+y*cell,cell,cell)
                pg.draw.rect(screen,COLORS[tile.terrain],rect)
                pg.draw.rect(screen,(26,43,43),rect,1)
                if tile.resource and tile.quantity:
                    pg.draw.circle(screen,RESOURCE_COLORS[tile.resource],rect.center,max(1,int(cell/3*tile.quantity/tile.capacity)))
            for tick,seller,buyer,good in session.links:
                if w.tick-tick<=3:
                    a,b=center(seller),center(buyer)
                    pg.draw.line(screen,RESOURCE_COLORS[Resource(good)],a,b,2)
                    pg.draw.circle(screen,gold,b,3)
            for aid,a in w.agents.items():
                c=center(a.position); r=max(3,cell//3)
                pg.draw.circle(screen,neural if aid in w.learners else scripted,c,r)
                pg.draw.circle(screen,RESOURCE_COLORS[w.capabilities[aid]] if w.economy.specialised else fg,c,r+2,2)
                if selected==aid: pg.draw.circle(screen,(255,255,255),c,r+4,2)
                if show_ids and cell>=16:
                    label=small.render(str(aid),True,(13,19,29)); screen.blit(label,label.get_rect(center=c))
                pg.draw.rect(screen,(226,80,80),(c[0]-r,c[1]+r+3,2*r,2))
                pg.draw.rect(screen,(90,219,140),(c[0]-r,c[1]+r+3,round(2*r*a.health/100),2))
            y=oy+map_h+8
            text('Neural',ox,y,neural); text('Scripted',ox+80,y,scripted)
            text('Food ring',ox+178,y,RESOURCE_COLORS[Resource.FOOD]); text('Wood ring',ox+280,y,RESOURCE_COLORS[Resource.WOOD])
            text('Space pause  N step  Arrows speed  Tab select  I IDs',ox,y+23,muted,small)
            text('RECENT EVENTS  (seller -> buyer)',ox,y+48,f=bold)
            for j,line in enumerate(reversed(session.events)):
                if j>=min(6,(height-y-76)//18): break
                text(line,ox,y+75+j*18,muted,small)
            pg.draw.rect(screen,panel,(sx,12,428,height-24),border_radius=8)
            s=session.history[-1]; x=sx+13
            text('POPULATION / MARKET',x,25,f=bold)
            text(f"Neural {s['neural_alive']}/{len(w.learners)}   Scripted {s['scripted_alive']}/{len(w.initial_ids-w.learners)}",x,52)
            text(f"Trades {s['trades']}  Pending {s['pending_orders']}  Replaced {s['order_replacements']}",x,74)
            text(f"Coins {s['circulating_coins']} circulating | {s['estate_coins']} estate",x,96,gold)
            text(f"Food gathered/eaten: {s['food_gathered']}/{s['food_consumed']}",x,118)
            text(f"Wood gathered/burned: {s['wood_gathered']}/{s['wood_burned']}",x,140)
            for j,r in enumerate(GOODS):
                fmt=lambda v: str(v) if v else '-'
                text(f'{r.value:4} last {w.last_price[r]}  bid {fmt(w.last_bids[r])}  ask {fmt(w.last_asks[r])}',x,162+20*j)
            pg.draw.line(screen,(61,77,91),(x,208),(sx+415,208))
            text('AGENT INSPECTOR',x,220,f=bold)
            if selected in w.agents:
                a=w.agents[selected]; role=w.capabilities[selected].value if w.economy.specialised else 'unrestricted'
                cohort='Neural' if selected in w.learners else 'Scripted'
                text(f'#{selected:02}  {cohort} | {role} | age {a.age}',x,248,neural if cohort=='Neural' else scripted)
                for j,(label,value,color) in enumerate([('Health',a.health,(90,219,140)),('Hunger',a.hunger,(248,153,75)),('Energy',a.energy,(74,200,230)),('Warmth',w.warmth[selected],(244,121,133))]):
                    bar(label,value,x,275+23*j,color)
                text(f'Food {a.inventory[Resource.FOOD]}  Wood {a.inventory[Resource.WOOD]}  Coins {w.coins[selected]}',x,374,gold)
                last=session.actions.get(selected)
                text(f'Last attempted: {last.value if last else "-"}',x,398)
                order=w.pending.get(selected)
                text(f'Pending: {order[0]} {order[1].value} @ {order[2]} ({w.tick-order[3]}t old)' if order else 'Pending: none',x,420)
                text(f'Transactions: {w.traded_by_agent[selected]}',x,442)
                text('NEXT ACTION PROBABILITIES',x,475,f=bold)
                key=(w.tick,selected)
                if key!=cached_key: cached_probs=session.probabilities(selected); cached_key=key
                if not cached_probs: text('Scripted policy; no neural distribution.',x,503,muted,small)
                for j,(name,prob) in enumerate(cached_probs[:7]):
                    yy=503+j*22
                    text(f'{name:<16} {prob:6.1%}',x,yy,fg,small)
                    pg.draw.rect(screen,(54,66,80),(x+220,yy+3,165,9),border_radius=3)
                    pg.draw.rect(screen,neural,(x+220,yy+3,round(165*prob),9),border_radius=3)
                text('Current-state probabilities; not causal explanations.',x,668,muted,small)
            else: text(f'Agent #{selected:02} is deceased' if selected is not None else 'Select a living agent',x,252,muted)
            text('Click an agent to inspect. Hunger: higher is worse.',x,height-43,muted,small)
            pg.display.flip()
    finally:
        pg.quit()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--stage',choices=STAGES,default='bridge')
    p.add_argument('--agents',type=int,default=20); p.add_argument('--learners',type=int,default=14)
    p.add_argument('--steps',type=int,default=600); p.add_argument('--seed',type=int,default=60000)
    p.add_argument('--ttl',type=int,default=12); p.add_argument('--speed',type=int,default=15)
    p.add_argument('--no-trade',action='store_true'); p.add_argument('--headless',action='store_true')
    p.add_argument('--out',type=Path); p.add_argument('--interval',type=int,default=25)
    a=p.parse_args()
    if a.agents%2 or a.learners%2 or not 2<=a.learners<=a.agents or min(a.steps,a.ttl,a.speed,a.interval)<1:
        p.error('Invalid population or simulation settings')
    if a.out and not a.headless: p.error('--out requires --headless')
    torch.set_num_threads(1)
    model=load_economy(a.checkpoint); specialised,reserve=STAGES[a.stage]
    world=MixedWorld(WorldConfig(seed=a.seed,population=a.agents),EconomyConfig(trade_enabled=not a.no_trade,specialised=specialised),a.ttl,reserve,a.learners)
    s=ResearchSession(world,MixedPolicy(model,a.seed),a.steps)
    if a.headless:
        if a.out: fresh(a.out)
        rows=[s.snapshot()]
        while s.advance():
            if world.tick%a.interval==0 or s.finished: rows.append(s.history[-1])
        if a.out:
            with (a.out/'timeline.csv').open('w',newline='',encoding='utf-8') as f:
                wr=csv.DictWriter(f,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
            (a.out/'config.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},indent=2),encoding='utf-8')
    else: run_viewer(s,a.speed)
    print(json.dumps(world.metrics(),indent=2))


if __name__=='__main__': main()
