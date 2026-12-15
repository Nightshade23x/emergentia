"""Phase 7C: private identity-linked interaction histories; no prescribed trust or social reward."""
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

from .economy_b import fresh, write_csv
from .economy_training import economy_potential
from .four_goods import configuration
from .geography import LAYOUTS
from .model import Resource, WorldConfig
from .social import SLOTS, pair
from .cooperation import (CooperationWorld, CooperationModel, CooperationTrainer,
    ACTIONS, GIFTS, GOODS, observations as cooperation_obs,
    load_model as load_cooperation, endpoint as cooperation_endpoint)
from .training import GAMMA

SCHEMA='private-memory-v1'
MODES=('blind','memory')
FEATURES=('food_stock','wood_stock','contact_ticks','encounters','contact_recency',
          'food_received','wood_received','food_given','wood_given','trades','gift_received_recency')
EXTRA=SLOTS*len(FEATURES)
EVENT_FIELDS=('prior_received','prior_given','prior_contacts','prior_trades')


def bounded(n,scale):
    return n/(n+scale)


def recency(now,last):
    return 0. if last is None else 1./(1.+(now-last)/100.)


class MemoryWorld(CooperationWorld):
    def __init__(self,config,layout='regional',mode='memory',ttl=12,trade=True,half=25,bonus=1.):
        if mode not in MODES:raise ValueError('Unknown memory mode')
        super().__init__(config,layout,'gifts',ttl,trade,half,bonus)
        self.memory_mode=mode;self.last_contact={};self.last_received={};self.directed_gifts=Counter()
        self.history_events=[];self.history_opportunities=Counter()

    def received_from(self,i,j):
        return sum(self.directed_gifts[j,i,g.value] for g in GOODS)

    def history(self,i,j):
        p=pair(i,j)
        return dict(prior_received=self.received_from(i,j),prior_given=self.received_from(j,i),
                    prior_contacts=self.contact_ticks[p],prior_trades=self.pair_trades[p])

    def step(self,actions):
        # Snapshot all facts before any transfers; simultaneous gifts are not returns.
        targets={i:self.gift_targets(i) for i in self.agents}
        local={pair(i,j) for i in self.agents for j in self.nearby(i)}
        histories={(i,j):self.history(i,j) for i,t in targets.items() for j in set(t.values())}
        opportunities=Counter()
        for i,t in targets.items():
            for a,j in t.items():
                g,_=GIFTS[a];hist=histories[i,j]
                opportunities['gift_action_opportunities']+=1
                opportunities['prior_giver_opportunities']+=int(hist['prior_received']>0)
                opportunities['other_recipient_opportunities']+=int(hist['prior_received']==0)
                opportunities['need_action_opportunities']+=int(self.need(j,g))
                opportunities['empty_stock_opportunities']+=int(self.agents[j].inventory[g]==0)
        start=len(self.gift_events)
        result=super().step(actions)
        self.history_opportunities.update(opportunities)
        for p in local:self.last_contact[p]=self.tick
        for e in self.gift_events[start:]:
            i,j,g=e['donor'],e['recipient'],e['good']
            self.history_events.append(e|histories[i,j])
            self.directed_gifts[i,j,g]+=1;self.last_received[j,i]=self.tick
        return result

    def memory_metrics(self):
        e=self.history_events
        returns=sum(x['prior_received']>0 for x in e)
        return dict(gift_action_opportunities=self.history_opportunities['gift_action_opportunities'],
            prior_giver_opportunities=self.history_opportunities['prior_giver_opportunities'],
            other_recipient_opportunities=self.history_opportunities['other_recipient_opportunities'],
            need_action_opportunities=self.history_opportunities['need_action_opportunities'],
            empty_stock_opportunities=self.history_opportunities['empty_stock_opportunities'],
            gifts_to_prior_givers=returns,gifts_to_other_recipients=len(e)-returns,
            gifts_to_previous_contacts=sum(x['prior_contacts']>0 for x in e),
            gifts_to_previous_trade_partners=sum(x['prior_trades']>0 for x in e))

    def metrics(self):return super().metrics()|self.memory_metrics()


class MemoryModel(CooperationModel):
    def __init__(self,base):
        nn.Module.__init__(self);self.aware=base.aware
        self.encoder,self.actor,self.critic=copy.deepcopy(base.encoder),copy.deepcopy(base.actor),copy.deepcopy(base.critic)
        old=self.encoder[0];new=nn.Linear(old.in_features+EXTRA,old.out_features)
        with torch.no_grad():
            new.weight.zero_();new.weight[:,:old.in_features].copy_(old.weight);new.bias.copy_(old.bias)
        self.encoder[0]=new


def observations(w,model):
    ids,x=cooperation_obs(w,model);extra=x.new_zeros((len(ids),EXTRA))
    for row,i in enumerate(ids):
        for slot,j in enumerate(w.nearby(i)[:SLOTS]):
            p=pair(i,j);a=w.agents[j]
            values=[bounded(a.inventory[g],5.) for g in GOODS]
            if w.memory_mode=='memory':
                values += [bounded(w.contact_ticks[p],20.),bounded(w.encounters[p],5.),recency(w.tick,w.last_contact.get(p)),
                           *[bounded(w.directed_gifts[j,i,g.value],2.) for g in GOODS],
                           *[bounded(w.directed_gifts[i,j,g.value],2.) for g in GOODS],
                           bounded(w.pair_trades[p],5.),recency(w.tick,w.last_received.get((i,j)))]
            else:values += [0.]*(len(FEATURES)-2)
            extra[row,slot*len(FEATURES):(slot+1)*len(FEATURES)]=x.new_tensor(values)
    n=len(ACTIONS);return ids,torch.cat((x[:,:-n],extra,x[:,-n:]),dim=-1)


def save_model(model,path,**metadata):
    torch.save(dict(schema=SCHEMA,actions=[a.value for a in ACTIONS],features=list(FEATURES),slots=SLOTS,
                    aware=model.aware,model=model.state_dict(),metadata=metadata),path)


def load_model(path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    if d['schema']!=SCHEMA:return MemoryModel(load_cooperation(path)).eval()
    if d['actions']!=[a.value for a in ACTIONS] or d['features']!=list(FEATURES) or d['slots']!=SLOTS:
        raise ValueError('Incompatible memory checkpoint')
    from .economy_neural import EconomyActorCritic
    from .economy_f import OrderActorCritic
    from .skills import SkillModel
    from .manufacturing import ManufacturingModel
    from .four_goods import FourGoodModel
    from .social import SocialModel
    m=MemoryModel(CooperationModel(SocialModel(FourGoodModel(ManufacturingModel(SkillModel(OrderActorCritic(EconomyActorCritic(),d['aware'])))))))
    m.load_state_dict(d['model']);return m.eval()


def endpoint(w):
    r=cooperation_endpoint(w)|w.memory_metrics()
    if len(w.history_events)!=r['gifts'] or sum(w.directed_gifts.values())!=r['gifts']:raise RuntimeError('History conservation mismatch')
    if r['gift_action_opportunities']!=r['prior_giver_opportunities']+r['other_recipient_opportunities']:raise RuntimeError('Opportunity mismatch')
    for num,den in [('gifts','gift_action_opportunities'),('gifts_to_prior_givers','prior_giver_opportunities'),
                    ('gifts_to_other_recipients','other_recipient_opportunities'),('need_gifts','need_action_opportunities'),
                    ('empty_stock_gifts','empty_stock_opportunities')]:
        if not 0<=r[num]<=r[den]:raise RuntimeError('History exposure mismatch')
    return r


class MemoryTrainer(CooperationTrainer):
    def __init__(self,a):
        torch.manual_seed(a.seed);self.model=load_model(a.warm_start).train();self.reference=copy.deepcopy(self.model).eval().requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=a.lr,eps=1e-5)
        self.a=a;self.horizon=a.horizon;self.entropy=a.entropy;self.beta=a.beta;self.gae_lambda=a.gae_lambda
        self.episode,self.completed,self.last_kl=0,[],0.;self.world=self.new_world()

    def new_world(self):
        a=self.a;return MemoryWorld(WorldConfig(seed=a.seed+self.episode,population=a.agents),a.layout,a.mode,a.ttl,True,a.half,a.bonus)

    @torch.no_grad()
    def collect(self,ticks):
        rows=[]
        for _ in range(ticks):
            w=self.world;ids,obs=observations(w,self.model)
            w.masked_opportunities+=sum(w.redundant_order(i) is not None for i in ids)
            logits,values=self.model(obs);dist=Categorical(logits=logits);acts=dist.sample();logp=dist.log_prob(acts)
            previous=[economy_potential(w,i) for i in ids]
            w.step({i:ACTIONS[j] for i,j in zip(ids,acts.tolist())})
            next_ids,next_obs=observations(w,self.model);boundary=not next_ids or w.tick>=self.horizon
            next_values=dict(zip(next_ids,self.model(next_obs)[1].tolist())) if next_ids else {}
            for j,i in enumerate(ids):
                alive=i in w.agents;r=(.1+GAMMA*economy_potential(w,i) if alive else -5.)-previous[j]
                if i in w.last_food_waste:r-=.02+.08*w.last_food_waste[i]/w.config.food_hunger_relief
                if i in w.last_burn_waste:r-=.02+.08*w.last_burn_waste[i]/w.economy.warmth_relief
                rows.append(dict(key=(self.episode,i),obs=obs[j],action=acts[j],logp=logp[j],value=values[j].item(),reward=r,next_value=next_values.get(i,0.),boundary=boundary or not alive))
            if boundary:
                endpoint(w);self.completed.append(w.metrics());self.episode+=1;self.world=self.new_world()
        return rows


def train(a):
    t=MemoryTrainer(a);fresh(a.out)
    cfg=configuration(a)|dict(schema=SCHEMA,reference_sha256=hashlib.sha256(a.warm_start.read_bytes()).hexdigest(),memory_features=list(FEATURES),reward='unchanged individual survival potential',memory_definition='private past contacts, gifts and trades; no same-tick leakage')
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2))
    keys=('neural_survival','neural_mean_lifetime','trades','gifts','food_gifts','wood_gifts','need_gifts','gift_donors','gift_recipients','gift_opportunity_ticks','gifts_to_prior_givers','prior_giver_opportunities','need_action_opportunities')
    with (a.out/'training.csv').open('w',newline='') as f,(a.out/'episodes.jsonl').open('w') as ef:
        wr=csv.writer(f);wr.writerow(['update','samples','episodes',*['recent_'+k for k in keys],'loss','policy_loss','value_loss','entropy','reference_kl'])
        for u in range(1,a.updates+1):
            before=len(t.completed);rows=t.collect(a.rollout);loss=t.update(rows)
            for m in t.completed[before:]:ef.write(json.dumps({'update':u,**m})+'\n')
            ef.flush();recent=t.completed[-10:];av=lambda k:sum(m[k] for m in recent)/len(recent) if recent else None
            wr.writerow([u,len(rows),len(t.completed),*[av(k) for k in keys],*loss,t.last_kl]);f.flush()
            if u==1 or u%10==0 or u==a.updates:print(a.mode,u,'survival',av('neural_survival'),'gifts',av('gifts'),flush=True)
            if u%25==0 or u==a.updates:
                for name in (f'update-{u:04d}.pt','latest.pt'):save_model(t.model,a.out/name,**cfg,update=u)


@torch.no_grad()
def run_horizons(seed,horizons,agents,net,layout,mode,ttl,half,bonus):
    w=MemoryWorld(WorldConfig(seed=seed,population=agents),layout,mode,ttl,True,half,bonus)
    rng=torch.Generator().manual_seed(seed+100000)
    for h in sorted(horizons):
        while w.tick<h and w.agents:
            ids,x=observations(w,net);w.masked_opportunities+=sum(w.redundant_order(i) is not None for i in ids)
            idx=torch.multinomial(net(x)[0].softmax(-1),1,generator=rng).squeeze(-1);w.step({i:ACTIONS[j] for i,j in zip(ids,idx.tolist())})
        yield h,endpoint(w),w.agent_rows(),list(w.history_events) if h==max(horizons) else []


def evaluate(a):
    cases=[(label,load_model(Path(p)),mode) for label,p,mode in a.case];fresh(a.out)
    (a.out/'config.json').write_text(json.dumps(configuration(a)|dict(schema=SCHEMA,memory_features=list(FEATURES),checkpoint_sha256={l:hashlib.sha256(Path(p).read_bytes()).hexdigest() for l,p,_ in a.case}),indent=2))
    rows=[];total=len(cases)*len(a.seeds);done=0
    with (a.out/'raw.csv').open('w',newline='') as rf,(a.out/'agents.csv').open('w',newline='') as af,(a.out/'gifts.csv').open('w',newline='') as gf:
        rw=aw=None;keys=('policy','mode','layout','horizon');gw=csv.DictWriter(gf,fieldnames=[*keys,'seed','tick','donor','recipient','good','recipient_in_need','recipient_stock_before','donor_stock_before',*EVENT_FIELDS]);gw.writeheader()
        for label,net,mode in cases:
            for seed in a.seeds:
                for h,r,people,events in run_horizons(seed,a.horizons,a.agents,net,a.layout,mode,a.ttl,a.half,a.bonus):
                    prefix=dict(policy=label,mode=mode,layout=a.layout,horizon=h,seed=seed);row=prefix|r;rows.append(row)
                    if rw is None:rw=csv.DictWriter(rf,fieldnames=list(row));rw.writeheader()
                    rw.writerow(row);rf.flush()
                    for p in people:
                        entry=prefix|p
                        if aw is None:aw=csv.DictWriter(af,fieldnames=list(entry));aw.writeheader()
                        aw.writerow(entry)
                    gw.writerows(prefix|e for e in events);gf.flush();af.flush()
                done+=1;print(f'{done}/{total} {label} {seed} survival={r["population"]} gifts={r["gifts"]}',flush=True)
    summary=[]
    for key in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        g=[r for r in rows if tuple(r[k] for k in keys)==key];s={k:sum(r[k] for r in g) for k in g[0] if k not in keys+('seed','initial_separation')}
        ratio=lambda n,d:s[n]/s[d] if s[d] else 0.
        summary.append(dict(zip(keys,key))|dict(worlds=len(g),survival=ratio('population','initial_population'),mean_lifetime=ratio('agent_ticks','initial_population'),gift_rate=ratio('gifts','gift_opportunity_ticks'),need_gift_fraction=ratio('need_gifts','gifts'),prior_giver_rate=ratio('gifts_to_prior_givers','prior_giver_opportunities'),other_recipient_rate=ratio('gifts_to_other_recipients','other_recipient_opportunities'),need_action_rate=ratio('need_gifts','need_action_opportunities'),empty_stock_action_rate=ratio('empty_stock_gifts','empty_stock_opportunities'),contact_fraction=ratio('contact_agent_ticks','agent_ticks'),adjacent_fraction=ratio('adjacent_agent_ticks','agent_ticks'),mean_initial_separation=sum(r['initial_separation'] for r in g)/len(g))|s)
    write_csv(a.out/'summary.csv',summary)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True);t=sub.add_parser('train');e=sub.add_parser('evaluate')
    for q in (t,e):
        q.add_argument('--layout',choices=LAYOUTS,default='regional');q.add_argument('--agents',type=int,default=20);q.add_argument('--ttl',type=int,default=12);q.add_argument('--half',type=int,default=25);q.add_argument('--bonus',type=float,default=1.);q.add_argument('--out',type=Path,required=True)
    t.add_argument('--mode',choices=MODES,default='memory');t.add_argument('--warm-start',type=Path,required=True)
    for k,v in [('seed',33000),('horizon',1000),('rollout',128),('updates',100)]:t.add_argument('--'+k,type=int,default=v)
    for k,v in [('lr',.0001),('entropy',.02),('beta',1.),('gae-lambda',.98)]:t.add_argument('--'+k,type=float,default=v)
    e.add_argument('--case',nargs=3,action='append',required=True,metavar=('LABEL','CHECKPOINT','MODE'));e.add_argument('--seeds',type=int,nargs='+',required=True);e.add_argument('--horizons',type=int,nargs='+',default=[1000,2000])
    a=p.parse_args();torch.set_num_threads(1)
    if a.agents<2 or a.agents%2 or min(a.ttl,a.half)<1 or not 0<=a.bonus<=2:p.error('Invalid world settings')
    if a.command=='train':
        if min(a.horizon,a.rollout,a.updates)<1 or a.seed<0 or not 0<a.lr<=.01 or not 0<=a.beta<=100 or not 0<=a.entropy<=1 or not 0<=a.gae_lambda<=1:p.error('Invalid training settings')
        train(a)
    else:
        if min(a.horizons)<1 or min(a.seeds)<0 or any(m not in MODES for _,_,m in a.case) or any(len(x)!=len(set(x)) for x in (a.seeds,a.horizons,[l for l,_,_ in a.case])):p.error('Invalid evaluation settings')
        evaluate(a)

if __name__=='__main__':main()
