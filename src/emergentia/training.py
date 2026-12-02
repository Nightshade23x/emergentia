"""Parameter-shared PPO with independent per-agent advantages and time-limit bootstrapping."""
import argparse
import csv
import json
from pathlib import Path
from dataclasses import asdict, replace
import torch
from torch.distributions import Categorical
from .model import WorldConfig, Resource
from .world import World
from .neural import ACTIONS, ActorCritic, observations, save_checkpoint, load_checkpoint
from .scenarios import SCENARIOS, scenario_config
from random import Random

GAMMA = .99
LAMBDA = .95


def potential(agent):
    return (1.5*(1-agent.hunger/100) + .5*agent.energy/100 + .5*agent.health/100
            + .5*min(agent.inventory[Resource.FOOD],3)/3)


def reward(old_potential, agent):
    return (-5. if agent is None else .1 + GAMMA*potential(agent)) - old_potential


def advantages(rows):
    """Rows are in tick order; key includes episode ID so resets cannot leak."""
    future = {}
    result = []
    for row in reversed(rows):
        key = row['key']
        delta = row['reward'] + GAMMA*row['next_value'] - row['value']
        adv = delta + GAMMA*LAMBDA*(0. if row['boundary'] else future.get(key,0.))
        future[key] = adv
        result.append(adv)
    return torch.tensor(result[::-1],dtype=torch.float32)


class Trainer:
    def __init__(self, config, seed, horizon=512, scenario="standard", food_cost=0., waste_cost=0., warm_start=None):
        self.config = config
        self.seed = seed
        self.horizon = horizon
        self.scenario = scenario
        self.food_cost = food_cost
        self.waste_cost = waste_cost
        self.scenario_rng = Random(seed + 7919)
        self.scenario_order = []
        torch.manual_seed(seed)
        self.model = load_checkpoint(warm_start) if warm_start else ActorCritic()
        self.model.train()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=3e-4, eps=1e-5)
        self.episode = 0
        self.world = self.new_world()
        self.completed = []

    def new_world(self):
        if self.scenario == "mixed":
            if not self.scenario_order:
                self.scenario_order = list(SCENARIOS)
                self.scenario_rng.shuffle(self.scenario_order)
            self.current_scenario = self.scenario_order.pop()
        else:
            self.current_scenario = self.scenario
        return World(scenario_config(self.current_scenario, replace(self.config, seed=self.seed + self.episode)))

    @torch.no_grad()
    def collect(self, ticks):
        rows = []
        for _ in range(ticks):
            ids, obs = observations(self.world)
            logits, values = self.model(obs)
            dist = Categorical(logits=logits)
            actions = dist.sample()
            logp = dist.log_prob(actions)
            previous = [potential(self.world.agents[i]) for i in ids]
            self.world.step({aid:ACTIONS[a] for aid,a in zip(ids, actions.tolist())})
            boundary = not self.world.agents or self.world.tick >= self.horizon
            next_ids, next_obs = observations(self.world)
            _, next_values = self.model(next_obs)
            next_by_id = dict(zip(next_ids,next_values.tolist()))
            for j, aid in enumerate(ids):
                agent = self.world.agents.get(aid)
                rows.append(dict(key=(self.episode,aid), obs=obs[j], action=actions[j], logp=logp[j], value=values[j].item(), reward=reward(previous[j],agent) - (self.food_cost + self.waste_cost*self.world.last_food_waste[aid]/self.world.config.food_hunger_relief if aid in self.world.last_food_waste else 0.), next_value=next_by_id.get(aid,0.), boundary=boundary or agent is None))
            if boundary:
                self.completed.append({"scenario": self.current_scenario, **self.world.metrics()})
                self.episode += 1
                self.world = self.new_world()
        return rows

    def update(self, rows, epochs=4, batch_size=256):
        obs = torch.stack([r['obs'] for r in rows])
        acts = torch.stack([r['action'] for r in rows])
        old_logp = torch.stack([r['logp'] for r in rows])
        adv = advantages(rows)
        returns = adv + torch.tensor([r['value'] for r in rows])
        adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
        totals = torch.zeros(4)
        batches = 0
        for _ in range(epochs):
            for ix in torch.randperm(len(rows)).split(batch_size):
                logits, values = self.model(obs[ix])
                dist = Categorical(logits=logits)
                ratio = (dist.log_prob(acts[ix])-old_logp[ix]).exp()
                policy_loss = -torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()
                value_loss = (values-returns[ix]).square().mean()
                entropy = dist.entropy().mean()
                loss = policy_loss + .5*value_loss - .01*entropy
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),.5)
                self.optimizer.step()
                totals += torch.tensor([loss.item(),policy_loss.item(),value_loss.item(),entropy.item()])
                batches += 1
        return (totals/batches).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--updates',type=int,default=200)
    p.add_argument('--rollout',type=int,default=128)
    p.add_argument('--horizon',type=int,default=512)
    p.add_argument('--agents',type=int,default=20)
    p.add_argument('--seed',type=int,default=10000)
    p.add_argument('--out',type=Path,default=Path('runs/phase04'))
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--scenario', choices=(*SCENARIOS, 'mixed'), default='standard')
    p.add_argument('--food-cost', type=float, default=0.)
    p.add_argument('--waste-cost', type=float, default=0.)
    p.add_argument('--warm-start', type=Path, help='Initial weights only; fresh optimizer and training state')
    a=p.parse_args()
    if not (0 <= a.food_cost <= 1 and 0 <= a.waste_cost <= 1):
        p.error('Costs must be between zero and one')
    if min(a.updates,a.rollout,a.horizon,a.agents,a.threads)<1:
        p.error('All counts must be positive')
    torch.set_num_threads(a.threads)
    if a.out.exists() and any(a.out.iterdir()):
        p.error('Output directory is not empty; choose a fresh --out directory to preserve previous runs')
    a.out.mkdir(parents=True,exist_ok=True)
    t=Trainer(WorldConfig(population=a.agents),a.seed,a.horizon,a.scenario,a.food_cost,a.waste_cost,a.warm_start)
    (a.out / "config.json").write_text(json.dumps({"world": asdict(replace(t.config, seed=a.seed)), "scenario": a.scenario, "scenario_configs": {name: asdict(scenario_config(name, replace(t.config, seed=a.seed))) for name in (SCENARIOS if a.scenario == "mixed" else (a.scenario,))}, "food_cost": a.food_cost, "waste_cost": a.waste_cost, "warm_start": str(a.warm_start) if a.warm_start else None, "training_seed": a.seed, "updates": a.updates, "rollout": a.rollout, "horizon": a.horizon, "threads": a.threads, "gamma": GAMMA, "gae_lambda": LAMBDA, "torch_version": str(torch.__version__), "learning_rate": 3e-4, "ppo_clip": .2, "epochs": 4, "batch_size": 256}, indent=2), encoding="utf-8")
    print(f'Parameters: {sum(p.numel() for p in t.model.parameters()):,}',flush=True)
    with (a.out/'training.csv').open('w',newline='') as f, (a.out/'episodes.jsonl').open('w',encoding='utf-8') as ef:
        w=csv.writer(f)
        w.writerow(['update','transitions','completed_episodes','recent_survival','recent_mean_lifetime','recent_food_waste','food_per_100_agent_ticks','loss','policy_loss','value_loss','entropy'])
        for u in range(1,a.updates+1):
            before=len(t.completed)
            rows=t.collect(a.rollout)
            for m in t.completed[before:]:
                ef.write(json.dumps({"update":u, **m})+"\n")
            ef.flush()
            loss=t.update(rows)
            recent=t.completed[-10:]
            surv=sum(m['survival_fraction'] for m in recent)/len(recent) if recent else None
            age=sum(m['mean_lifetime_so_far'] for m in recent)/len(recent) if recent else None
            eaten=sum(m["total_consumed_food"] for m in recent)
            agent_ticks=sum(m["agent_ticks"] for m in recent)
            waste=sum(m["total_wasted_relief"] for m in recent)/(eaten*t.config.food_hunger_relief) if eaten else None
            rate=100*eaten/agent_ticks if agent_ticks else None
            w.writerow([u,len(rows),len(t.completed),surv,age,waste,rate,*loss]); f.flush()
            if u==1 or u%10==0 or u==a.updates:
                print(f'Update {u}/{a.updates} | samples={len(rows)} | episodes={len(t.completed)} | survival={surv if surv is None else round(surv,3)} | entropy={loss[-1]:.3f}',flush=True)
            if u%25==0 or u==a.updates:
                save_checkpoint(t.model,a.out/f'update-{u:04d}.pt',update=u,seed=a.seed,episodes=t.episode,scenario=a.scenario,food_cost=a.food_cost,waste_cost=a.waste_cost)
                save_checkpoint(t.model,a.out/'latest.pt',update=u,seed=a.seed,episodes=t.episode,scenario=a.scenario,food_cost=a.food_cost,waste_cost=a.waste_cost)

if __name__=='__main__':
    main()
