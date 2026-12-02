"""Phase 5: a closed currency economy with simultaneous bilateral market clearing."""
from dataclasses import dataclass, replace
from enum import Enum
from random import Random
from collections import Counter, deque
from .model import Action, Resource, MOVEMENT, WorldConfig
from .world import World

GOODS = (Resource.FOOD, Resource.WOOD)
PRICES = (1, 2, 4)
# Keep old action indices stable for transfer learning.
MarketAction = Enum('MarketAction', {'BURN': 'burn', **{
    f'{side.upper()}_{r.name}_{p}': f'{side}_{r.value}_{p}'
    for r in GOODS for side in ('buy','sell') for p in PRICES}}, type=str)
ECON_ACTIONS = tuple(Action) + tuple(MarketAction)
ORDERS = {a: (a.value.split('_')[0], Resource(a.value.split('_')[1]), int(a.value.split('_')[2]))
          for a in MarketAction if a != MarketAction.BURN}

@dataclass(frozen=True)
class EconomyConfig:
    starting_coins: int = 100
    trade_enabled: bool = True
    specialised: bool = True
    warmth_relief: int = 40
    cold_damage: int = 3
    wood_regrowth_interval: int = 15
    def __post_init__(self):
        if min(self.starting_coins, self.warmth_relief, self.cold_damage, self.wood_regrowth_interval) < 1:
            raise ValueError('Economy parameters must be positive')

@dataclass(frozen=True)
class Transaction:
    tick: int
    buyer: int
    seller: int
    good: str
    price: int

class EconomyWorld(World):
    def __init__(self, config: WorldConfig, economy=EconomyConfig()):
        if not config.survival:
            raise ValueError('Economy requires survival mode')
        super().__init__(config)
        self.economy = economy
        self.rng = Random(config.seed + 83173)
        roles = [GOODS[i%2] for i in range(config.population)]
        self.rng.shuffle(roles)
        self.capabilities = dict(zip(sorted(self.agents), roles))
        self.coins = {i:economy.starting_coins for i in self.agents}
        self.warmth = {i:100 for i in self.agents}
        self.dead_coins = 0
        self.ledger = []
        self.last_price = {r:2 for r in GOODS}
        self.last_bids = dict.fromkeys(GOODS,0)
        self.last_asks = dict.fromkeys(GOODS,0)
        self.total_wood_burned = 0
        self.total_regrown_wood = 0
        self.order_attempts = 0
        self.valid_orders = 0
        self.traded_by_agent = Counter()
        self.last_burn_waste = {}
        self.death_causes = Counter()

    def can_gather(self, aid, resource):
        return resource is not None and (not self.economy.specialised or self.capabilities[aid] == resource)

    def _clear(self, actions):
        bids = {r:[] for r in GOODS}; asks = {r:[] for r in GOODS}
        for aid in sorted(actions):
            action = actions[aid]
            if not isinstance(action, MarketAction) or action not in ORDERS: continue
            side, good, price = ORDERS[action]
            self.order_attempts += 1
            if not self.economy.trade_enabled: continue
            if side == 'buy' and self.coins[aid] >= price:
                bids[good].append((price,aid)); self.valid_orders += 1
            elif side == 'sell' and self.agents[aid].inventory[good] > 0:
                asks[good].append((price,aid)); self.valid_orders += 1
        for good in GOODS:
            self.rng.shuffle(bids[good]); self.rng.shuffle(asks[good])
            bids[good].sort(key=lambda x:-x[0]); asks[good].sort(key=lambda x:x[0])
            self.last_bids[good] = bids[good][0][0] if bids[good] else 0
            self.last_asks[good] = asks[good][0][0] if asks[good] else 0
            for (bid,buyer),(ask,seller) in zip(bids[good],asks[good]):
                if bid < ask: break
                price = (bid+ask)//2
                self.coins[buyer] -= price; self.coins[seller] += price
                self.agents[buyer].inventory[good] += 1
                self.agents[seller].inventory[good] -= 1
                self.last_price[good] = price
                self.ledger.append(Transaction(self.tick+1,buyer,seller,good.value,price))
                self.traded_by_agent[buyer] += 1; self.traded_by_agent[seller] += 1

    def step(self, actions):
        if set(actions)-self.agents.keys(): raise ValueError('Unknown agent ID')
        if any(not isinstance(a,(Action,MarketAction)) for a in actions.values()): raise ValueError('Unknown action')
        self._clear(actions)
        base = {}; self.last_burn_waste = {}
        for aid, agent in self.agents.items():
            a = actions.get(aid,Action.WAIT)
            self.warmth[aid] = max(0,self.warmth[aid]-1)
            if isinstance(a,MarketAction):
                if a == MarketAction.BURN and agent.inventory[Resource.WOOD] > 0:
                    relief = min(100-self.warmth[aid],self.economy.warmth_relief)
                    self.last_burn_waste[aid] = self.economy.warmth_relief-relief
                    self.warmth[aid] += relief
                    agent.inventory[Resource.WOOD] -= 1
                    self.total_wood_burned += 1
                base[aid] = Action.WAIT
            elif a == Action.GATHER and not self.can_gather(aid,self.tiles[agent.position].resource):
                base[aid] = Action.WAIT
            else: base[aid] = a
        result = super().step(base)
        deaths = list(result.deaths)
        for aid, agent in list(self.agents.items()):
            if self.warmth[aid] == 0:
                agent.health = max(0,agent.health-self.economy.cold_damage)
                if agent.health == 0:
                    deaths.append(aid); self.death_causes['cold'] += 1
                    self.death_ages.append(agent.age); self.total_deaths += 1
                    for r in Resource: self.lost_inventory[r] += agent.inventory[r]
                    del self.agents[aid]
        for aid in deaths:
            self.dead_coins += self.coins.pop(aid)
            self.warmth.pop(aid)
        self.death_causes['base'] += len(result.deaths)
        if self.tick % self.economy.wood_regrowth_interval == 0:
            for tile in self.tiles.values():
                if tile.resource == Resource.WOOD and tile.quantity < tile.capacity:
                    tile.quantity += 1; self.total_regrown_wood += 1
        return replace(result,deaths=tuple(deaths))

    def metrics(self):
        result = super().metrics()
        balances = sorted(self.coins.values()); n = len(balances); total = sum(balances)
        gini = sum((2*i-n-1)*v for i,v in enumerate(balances,1))/(n*total) if n and total else None
        result.update(trade_enabled=self.economy.trade_enabled, specialised=self.economy.specialised,
                      circulating_coins=total, estate_coins=self.dead_coins,
                      money_supply=total+self.dead_coins, cash_gini=gini,
                      trades=len(self.ledger), traded_agents=len(self.traded_by_agent),
                      volume_coins=sum(t.price for t in self.ledger),
                      food_trades=sum(t.good=='food' for t in self.ledger),
                      wood_trades=sum(t.good=='wood' for t in self.ledger),
                      price_food=self.last_price[Resource.FOOD], price_wood=self.last_price[Resource.WOOD],
                      order_attempts=self.order_attempts, valid_orders=self.valid_orders,
                      wood_burned=self.total_wood_burned, regrown_wood=self.total_regrown_wood,
                      mean_warmth=sum(self.warmth.values())/n if n else None,
                      cold_deaths=self.death_causes['cold'])
        return result

class MarketBenchmark:
    """Explicit scripted control; not used to teach the neural policy."""
    def __init__(self, seed): self.rng=Random(seed)
    def choose_actions(self, world):
        occupied={a.position for a in world.agents.values()}
        return {aid:self.choose(world,aid,occupied) for aid in sorted(world.agents)}
    def choose(self,w,aid,occupied):
        a=w.agents[aid]; food=a.inventory[Resource.FOOD]; wood=a.inventory[Resource.WOOD]
        own=w.capabilities[aid]; other=Resource.WOOD if own==Resource.FOOD else Resource.FOOD
        if a.hunger>=30 and food: return Action.EAT
        if w.warmth[aid]<=60 and wood: return MarketAction.BURN
        if a.energy<=30: return Action.REST
        if w.economy.trade_enabled and w.economy.specialised:
            if a.inventory[other]<3 and w.coins[aid]>=2 and self.rng.random()<.65:
                return MarketAction(f'buy_{other.value}_2')
            if a.inventory[own]>=5 and self.rng.random()<.55:
                return MarketAction(f'sell_{own.value}_2')
        target=own if w.economy.specialised else min(GOODS,key=lambda r:a.inventory[r])
        if a.inventory[target]>=8: return Action.REST
        tile=w.tiles[a.position]
        if tile.resource==target and tile.quantity: return Action.GATHER
        q=deque([(a.position,None,0)]); seen={a.position}
        directions=list(MOVEMENT.items()); self.rng.shuffle(directions)
        while q:
            pos,first,d=q.popleft()
            if d>=6: continue
            for action,(dx,dy) in directions:
                dst=(pos[0]+dx,pos[1]+dy)
                if dst in seen or dst in occupied or not w.is_walkable(dst): continue
                seen.add(dst); step=first or action; t=w.tiles[dst]
                if t.resource==target and t.quantity: return step
                q.append((dst,step,d+1))
        choices=[action for action,(dx,dy) in directions if w.is_walkable((a.position[0]+dx,a.position[1]+dy)) and (a.position[0]+dx,a.position[1]+dy) not in occupied]
        return self.rng.choice(choices) if choices else Action.REST
