"""Economy actor-critic with action feasibility masking and Phase 4 weight transfer."""
import torch
from torch import nn
from pathlib import Path
from .neural import observations, OBS_DIM, ActorCritic, load_checkpoint
from .model import Action, Resource
from .economy import ECON_ACTIONS, GOODS, ORDERS, MarketAction
N = len(ECON_ACTIONS)
FEATURES = OBS_DIM + 10
ECON_DIM = FEATURES + N

def economy_observations(w):
    ids, base = observations(w)
    x = torch.zeros((len(ids),ECON_DIM))
    x[:,:OBS_DIM] = base
    for i,aid in enumerate(ids):
        a=w.agents[aid]
        x[i,OBS_DIM:FEATURES] = torch.tensor([
            w.warmth[aid]/100, min(w.coins[aid]/200,1),
            *[float(not w.economy.specialised or w.capabilities[aid]==r) for r in GOODS],
            *[v/4 for r in GOODS for v in (w.last_price[r],w.last_bids[r],w.last_asks[r])]])
        mask=x[i,FEATURES:]; mask[:]=1
        tile=w.tiles[a.position]
        mask[ECON_ACTIONS.index(Action.GATHER)] = float(w.can_gather(aid,tile.resource) and tile.quantity>0)
        mask[ECON_ACTIONS.index(Action.EAT)] = float(a.inventory[Resource.FOOD]>0)
        mask[ECON_ACTIONS.index(MarketAction.BURN)] = float(a.inventory[Resource.WOOD]>0)
        for act,(side,r,p) in ORDERS.items():
            mask[ECON_ACTIONS.index(act)] = float(w.economy.trade_enabled and (w.coins[aid]>=p if side=='buy' else a.inventory[r]>0))
    return ids,x

class EconomyActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(FEATURES,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh())
        self.actor=nn.Linear(128,N); self.critic=nn.Linear(128,1)
        for layer in (self.encoder[0],self.encoder[2],self.actor,self.critic):
            nn.init.orthogonal_(layer.weight, gain=.01 if layer is self.actor else 1.)
            nn.init.zeros_(layer.bias)
    def forward(self,x):
        h=self.encoder(x[...,:FEATURES]); logits=self.actor(h)
        return logits.masked_fill(x[...,FEATURES:]<.5,-1e9), self.critic(h).squeeze(-1)

@torch.no_grad()
def transfer(path):
    old=load_checkpoint(path); model=EconomyActorCritic()
    model.encoder[0].weight.zero_(); model.encoder[0].weight[:,:OBS_DIM].copy_(old.encoder[0].weight)
    model.encoder[0].bias.copy_(old.encoder[0].bias)
    model.encoder[2].load_state_dict(old.encoder[2].state_dict())
    model.actor.weight[:len(Action)].copy_(old.actor.weight)
    model.actor.bias[:len(Action)].copy_(old.actor.bias)
    model.critic.load_state_dict(old.critic.state_dict())
    return model

def save_economy(model,path,**metadata):
    torch.save({'schema':'economy-v1','actions':[a.value for a in ECON_ACTIONS],'model':model.state_dict(),'metadata':metadata},Path(path))

def load_economy(path):
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data['schema']!='economy-v1' or data['actions']!=[a.value for a in ECON_ACTIONS]: raise ValueError('Not a Phase 5 checkpoint')
    model=EconomyActorCritic(); model.load_state_dict(data['model']); return model.eval()

class EconomyNeuralPolicy:
    def __init__(self,model,seed=42,greedy=False):
        self.model=model.eval(); self.generator=torch.Generator().manual_seed(seed); self.greedy=greedy
    @torch.no_grad()
    def choose_actions(self,w):
        ids,x=economy_observations(w)
        if not ids: return {}
        logits,_=self.model(x)
        actions=logits.argmax(-1) if self.greedy else torch.multinomial(logits.softmax(-1),1,generator=self.generator).squeeze(-1)
        return {aid:ECON_ACTIONS[j] for aid,j in zip(ids,actions.tolist())}
