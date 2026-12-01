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
from .neural import ACTIONS, ActorCritic, observations, save_checkpoint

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
    def __init__(self, config, seed, horizon=512):
        self.config = config
        self.seed = seed
        self.horizon = horizon
        torch.manual_seed(seed)
        self.model = ActorCritic()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=3e-4, eps=1e-5)
        self.episode = 0
        self.world = self.new_world()
        self.completed = []

    def new_world(self):
        return World(replace(self.config, seed=self.seed + self.episode))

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
                rows.append(dict(key=(self.episode,aid), obs=obs[j], action=actions[j], logp=logp[j], value=values[j].item(), reward=reward(previous[j],agent), next_value=next_by_id.get(aid,0.), boundary=boundary or agent is None))
            if boundary:
                self.completed.append(self.world.metrics())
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
    p.add_argument('--out',type=Path,default=Path('runs/phase03'))
    p.add_argument('--threads',type=int,default=1)
    a=p.parse_args()
    if min(a.updates,a.rollout,a.horizon,a.agents,a.threads)<1:
        p.error('All counts must be positive')
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True,exist_ok=True)
    t=Trainer(WorldConfig(population=a.agents),a.seed,a.horizon)
    (a.out / "config.json").write_text(json.dumps({"world": asdict(replace(t.config, seed=a.seed)), "training_seed": a.seed, "updates": a.updates, "rollout": a.rollout, "horizon": a.horizon, "threads": a.threads, "gamma": GAMMA, "gae_lambda": LAMBDA, "torch_version": str(torch.__version__), "learning_rate": 3e-4, "ppo_clip": .2, "epochs": 4, "batch_size": 256}, indent=2), encoding="utf-8")
    print(f'Parameters: {sum(p.numel() for p in t.model.parameters()):,}',flush=True)
    with (a.out/'training.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['update','transitions','completed_episodes','recent_survival','recent_mean_lifetime','loss','policy_loss','value_loss','entropy'])
        for u in range(1,a.updates+1):
            rows=t.collect(a.rollout)
            loss=t.update(rows)
            recent=t.completed[-10:]
            surv=sum(m['survival_fraction'] for m in recent)/len(recent) if recent else None
            age=sum(m['mean_lifetime_so_far'] for m in recent)/len(recent) if recent else None
            w.writerow([u,len(rows),len(t.completed),surv,age,*loss]); f.flush()
            if u==1 or u%10==0 or u==a.updates:
                print(f'Update {u}/{a.updates} | samples={len(rows)} | episodes={len(t.completed)} | survival={surv if surv is None else round(surv,3)} | entropy={loss[-1]:.3f}',flush=True)
            if u%25==0 or u==a.updates:
                save_checkpoint(t.model,a.out/f'update-{u:04d}.pt',update=u,seed=a.seed,episodes=t.episode)
                save_checkpoint(t.model,a.out/'latest.pt',update=u,seed=a.seed,episodes=t.episode)

if __name__=='__main__':
    main()
