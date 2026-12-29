"""Run from repository root using the matching version of starter_kit."""
from pathlib import Path
import argparse, json, time, os, sys, random, math, hashlib, copy, subprocess
from collections import Counter, defaultdict, deque
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path.cwd()))
from starter_kit import train_strong_benchmark as kit
from bvn_arena import ROSTER, OBS_DIM, NUM_ACTIONS, BudgetedVecEnv, TrainingBudgetExhausted, load_bot_from_spec, SandboxedBotWrapper
from bvn_arena.budget import compute_file_sha256 as sha
from bvn_arena.constants import PUBLIC_MAPS
from bvn_arena.training_insights import training

class Spatial(nn.Module):
    # Multiscale coordinates from the public delayed observation only.
    def forward(self,x):
        d=x[...,2:4]
        f=x[...,8:9]
        return torch.cat([x, d.abs()*3, (d*5).tanh(), (d*20).tanh(),
                          torch.exp(-8*d.abs()), (d[...,0:1]*f*12).tanh(),
                          x[...,28:32]*2, x[...,56:60]*2],-1)

class Model(kit.GruActorCritic):
    def __init__(self,obs_dim=84,num_actions=21,hidden=192,split=True):
        super().__init__(obs_dim,num_actions,hidden,split)
        self.encoder=nn.Sequential(Spatial(),nn.Linear(obs_dim+17,hidden),nn.LayerNorm(hidden),nn.Tanh())

def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
    tmp.replace(path)

def plan_for(t):
    return dict(damage_cost=.68+.33*min(1,t*2.3),terminal=10+4*t,
                connect=.14-.11*t,entropy=.015-.011*t,loss_weights=[1.,1.18,1.,1.1])

def main():
    begin=time.perf_counter()
    p=argparse.ArgumentParser()
    p.add_argument('--name',default='strong_v5_dual10')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=20261230)
    p.add_argument('--seconds',type=float,default=600)
    p.add_argument('--hidden',type=int,default=192)
    args=p.parse_args()
    q=args.output
    art=q/'artifacts'
    dest=q/'submissions'/args.name
    if dest.exists():raise ValueError(dest)
    art.mkdir(parents=True,exist_ok=False)
    (art/'snapshots').mkdir()
    kit.seed_everything(args.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device=torch.device("cuda")
    assert torch.cuda.is_available()
    H=args.hidden
    T,N,C,F=96,256,160,64
    L=N+C
    a=argparse.Namespace(hidden=H,seq_len=16,num_minibatches=6,ppo_epochs=3,decision_only=True,clip_coef=.18,vf_coef=.32)
    hp=dict(seed=args.seed,hidden=H,seconds=args.seconds,rollout_len=T,num_envs=N,current=C,history=F,builtin=N-C-F,
            gamma=.997,gae_lambda=.969,lr_start=.00046,lr_end=.000067,**{k:v for k,v in vars(a).items() if k!='hidden'})
    g=np.random.default_rng(args.seed+101)
    pairs=kit.build_matchups(16)*16
    maps=[PUBLIC_MAPS[(i+i//16)%2] for i in range(N)]
    env=BudgetedVecEnv(num_envs=N,matchups=pairs,map_ids=maps,base_seed=args.seed,
                       max_wall_sec=args.seconds,defer_wall_clock=True,log_interval_steps=200000)
    assert all(len(set(zip(pairs[l:r],env.map_ids[l:r])))==32 for l,r in [(0,C),(C,C+F),(C+F,N)])
    o1,o2=env.reset_all(args.seed)
    m1,m2=env.action_masks_all()
    idx=np.arange(C+F,N)
    opp={}
    labels=['current']*C+['snap']*F+['builtin']*len(idx)
    def new_opp(i,progress):
        specs=['builtin:HELL','builtin:VERY_HARD','builtin:L3','builtin:L1_SPAM_ATTACK','builtin:L1_SPAM_RANGED']
        spec=g.choice(specs,p=[.20,.25,.20,.20,.15] if progress<.2 else [.58,.17,.09,.10,.06]).item()
        bot=SandboxedBotWrapper(load_bot_from_spec(spec),timeout_ms=float("inf"))
        bot.reset(pairs[i][1],pairs[i][0],side=1,seed=int(g.integers(1,2**31-1)))
        assert not bot.disqualified
        labels[i]=spec
        opp[i]=bot
    for i in idx:new_opp(i,0.)
    model=Model(hidden=H).to(device)
    frozen=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.Adam(model.parameters(),lr=hp['lr_start'],eps=1e-5)
    initial=model.actor.weight.detach().clone()
    history=deque(maxlen=12)
    h=model.init_hidden(L,device)
    hf=model.init_hidden(F,device)
    obs=np.empty((T,L,84),np.float32)
    masks=np.empty((T,L,21),bool)
    act=np.empty((T,L),np.int64)
    vals=np.empty((T,L),np.float32)
    logs=np.empty_like(vals)
    rew=np.empty_like(vals)
    dones=np.empty_like(vals)
    hbuf=np.zeros((T,L,H),np.float32)
    rowids=np.arange(L)
    top=np.zeros((4,21),np.int64)
    ids=np.array([ROSTER.index(p[0]) for p in pairs]+[ROSTER.index(p[1]) for p in pairs[:C]])
    sums=np.zeros((N,2))
    gap=np.zeros(N,dtype=int)
    maxgap=gap.copy()
    age=gap.copy()
    prev=np.zeros(L,bool)
    stats=defaultdict(Counter)
    recent=deque(maxlen=600)
    changes=[]
    u=0
    frames=0
    used_frames=0
    updates=0
    control={}
    schedule=[]
    fin=False
    conf=plan_for(0)
    # One batched forward covers both learning sides. Each side has independent memory.
    def sample(logits):
        return (logits-torch.empty_like(logits).exponential_().log_()).argmax(-1)
    def snapshot():
        return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    save(q/'configuration.json',dict(**hp,kit_sha256=sha(Path(kit.__file__)),recipe_sha256=sha(Path(__file__)),device=torch.cuda.get_device_name(0),torch=torch.__version__,map_ids=env.map_ids,matchups=pairs))
    print('START',hp,flush=True)
    env.begin_training()
    while not env.budget_exhausted:
        u+=1
        t=min(1.,env.wall_seconds/args.seconds)
        # Rotate the frozen rival between rollouts. Its transitions are never training samples.
        if (u-1)%10==0:
            history.append((u-1,snapshot()))
            if (u-1)%40==0 and u>1:
                torch.save(history[-1][1],art/'snapshots'/f'u{u-1:04d}.pt')
        if (u-1)%5==0:
            sid,state=history[-1] if g.random()<.4 else history[int(g.integers(len(history)))]
            frozen.load_state_dict(state)
            hf.zero_()
            greedy=bool(t>.2 and g.random()<.43)
            schedule.append([u,sid,greedy])
        if (q/'plan.json').is_file():
            new=json.loads((q/'plan.json').read_text('utf8'))
            if new!=control:
                control=new
                changes.append(dict(update=u,step=env.total_env_steps,at=env.wall_seconds,plan=control))
                save(art/'changes.json',changes)
        conf={**plan_for(t),**control}
        lr=hp['lr_end']+.5*(1+math.cos(math.pi*t))*(hp['lr_start']-hp['lr_end'])
        for param in opt.param_groups:param['lr']=lr*conf.get('lr_scale',1.)
        n=0
        with torch.no_grad():
            for k in range(T):
                if env.budget_exhausted:
                    fin=True
                    break
                obs[k,:N]=o1
                obs[k,N:]=o2[:C]
                masks[k,:N]=m1
                masks[k,N:]=m2[:C]
                if k%a.seq_len==0:hbuf[k]=h[0].cpu().numpy()
                lx,v,h=model(torch.from_numpy(obs[k]).to(device),h)
                lx=kit.apply_action_mask(lx,torch.from_numpy(masks[k]).to(device))
                action=sample(lx)
                lp=lx.log_softmax(-1).gather(-1,action[:,None]).squeeze(-1)
                fx,_,hf=frozen(torch.from_numpy(o2[C:C+F]).to(device),hf)
                fx=kit.apply_action_mask(fx,torch.from_numpy(m2[C:C+F]).to(device))
                fs=fx.argmax(-1) if greedy else sample(fx)
                b=np.empty(N,np.uint8)
                for j in idx:
                    b[j]=opp[j].act(o2[j],m2[j])
                    if opp[j].disqualified:raise ValueError(opp[j].disqualify_reason)
                act[k]=action.cpu().numpy()
                b[:C]=act[k,N:]
                b[C:C+F]=fs.cpu().numpy()
                vals[k]=v.cpu().numpy()
                logs[k]=lp.cpu().numpy()
                try:
                    o1,o2,done,win,d1,d2=env.step_batch(act[k,:N].astype(np.uint8),b)
                except TrainingBudgetExhausted:
                    fin=True
                    break
                m1,m2=env.action_masks_all()
                n+=1
                frames+=L
                damage=np.concatenate((d1,d2[:C]))
                received=np.concatenate((d2,d1[:C]))
                hit=np.concatenate((o1[:,25],o2[:C,25]))>.5
                end=np.concatenate((done,done[:C]))
                dmg=(d1+d2)>0
                gap=np.where(dmg,0,gap+1)
                maxgap=np.maximum(gap,maxgap)
                sums[:,0]+=d1
                sums[:,1]+=d2
                age+=1
                quiet=np.concatenate((gap,gap[:C]))
                # No action labels, role-specific heuristics or opponent privileged state.
                r=(damage-conf['damage_cost']*received)/100.+conf['connect']*(hit & ~prev & ~end)
                r-=.00016+.0018*np.clip((quiet-150)/300,0,5)
                result=(win==1).astype('f')-(win==2).astype('f')
                outcome=np.concatenate((result,-result[:C]))
                r+=end*np.where(outcome==0,-18.,conf['terminal']*outcome)
                rew[k]=r*.35
                dones[k]=end
                prev=hit & ~end
                if done.any():
                    h.masked_fill_(torch.from_numpy(end).to(device)[None,:,None],0.)
                    hf.masked_fill_(torch.from_numpy(done[C:C+F]).to(device)[None,:,None],0.)
                    for i in np.flatnonzero(done):
                        role,foe=pairs[i]
                        key='/'.join((role,foe,env.map_ids[i],labels[i]))
                        v0=stats[key]
                        v0.update(games=1,wins=int(win[i]==1),losses=int(win[i]==2),unresolved=int(win[i]==0),
                                  frames=int(age[i]),damage=float(sums[i,0]),received=float(sums[i,1]),stalls=int(gap[i]>=3600))
                        v0['max_gap']=max(v0['max_gap'],int(maxgap[i]))
                        recent.append([role,labels[i],int(win[i]),int(sums[i,0]-sums[i,1])])
                        gap[i]=age[i]=maxgap[i]=0
                        sums[i]=0
                        if i>=C+F:new_opp(i,t)
        if n:
            decisions=masks[:n].sum(-1)>1
            for fi in range(4):
                top[fi]+=np.bincount(act[:n][decisions & (ids==fi)],minlength=21)
        if n<T or env.wall_seconds>=args.seconds:break
        with torch.no_grad():
            x=np.concatenate((o1,o2[:C]))
            _,nextval,_=model(torch.from_numpy(x).to(device),h)
            nxt=nextval.cpu().numpy()
        adv=np.empty_like(vals)
        gae=np.zeros(L,np.float32)
        for k in reversed(range(T)):
            alive=1.-dones[k]
            delta=rew[k]+hp['gamma']*nxt*alive-vals[k]
            gae=delta+hp['gamma']*hp['gae_lambda']*alive*gae
            adv[k]=gae
            nxt=vals[k]
        if env.wall_seconds>args.seconds-.55:
            while not env.budget_exhausted:time.sleep(.003)
            break
        ps=kit.ppo_update_gru_tbptt(model,opt,obs,masks,act,logs,dones,hbuf,adv,adv+vals,device,a,conf['entropy'],loss_weights=conf['loss_weights'])
        updates+=1
        used_frames+=n*L
        if updates==1 or updates%4==0:
            elapsed=env.wall_seconds
            log=dict(update=u,total_env_steps=env.total_env_steps,effective_steps=frames,wall_sec=round(elapsed,2),
                     sps=round(env.total_env_steps/elapsed),episodes=env.total_episodes,plan=conf,lr=lr,ppo=ps,
                     decision_actions=dict(zip(ROSTER,top.tolist())),breakdown=stats)
            small=dict(update=u,wall=round(elapsed,1),steps=env.total_env_steps,sps=log['sps'],episodes=env.total_episodes,
                       decisions=int(top.sum()),entropy=round(ps['ent'],3),kl=round(ps['kl'],4),vf=round(ps['vf'],3),
                       by_opp={name:[sum(w==1 for _,l,w,_ in recent if l==name),sum(l==name for _,l,_,_ in recent)] for name in sorted(set(s[1] for s in recent))},
                       roles={role:[sum(w==1 for x,_,w,_ in recent if x==role),sum(x==role for x,_,_,_ in recent)] for role in ROSTER})
            save(art/'latest.json',log)
            save(art/'recent.json',recent and list(recent) or [])
            with (art/'train_metrics.jsonl').open('a',encoding='utf8') as f:print(json.dumps(small),file=f)
            if updates%8==0:
                torch.save(snapshot(),art/'latest.tmp')
                (art/'latest.tmp').replace(art/'checkpoint_latest.pt')
            print(small,flush=True)
    env.freeze_clock()
    state=snapshot()
    assert updates and not torch.equal(model.actor.weight,initial) and all(torch.isfinite(y).all() for y in state.values())
    dest.mkdir(parents=True,exist_ok=False)
    torch.save(state,dest/'policy.pt')
    kit.GruActorCritic=Model
    onnx=kit.export_onnx(state,dest,args.name,H,False)
    meta=dict(algorithm='Masked PPO, 4 heads, GRU, joint on-policy rollouts + a rotating archive + script pool',hidden=H,seq_len=a.seq_len,
              completed_updates=updates,policy_changed=True,training_args=hp,policy_pt_sha256=sha(dest/'policy.pt'),init_checkpoint_sha256=None,
              effective_agent_steps=frames,updated_agent_steps=used_frames,changes=changes,history=schedule,
              map_ids_by_env=env.map_ids,matchups=pairs,breakdown=stats,decision_actions=dict(zip(ROSTER,top.tolist())),
              trainer_sha256=sha(Path(__file__)),framework_sha256=sha(Path(kit.__file__)),device=str(device),hardware=torch.cuda.get_device_name(0),
              cumulative_env_steps=env.total_env_steps,cumulative_wall_seconds=env.wall_seconds,through_export_seconds=time.perf_counter()-begin)
    env.save_receipt(dest,bot_name=args.name,model_path=onnx,extra_meta=meta)
    print('EXPORTED',dest,updates,env.total_env_steps,frames,env.wall_seconds,flush=True)

if __name__=='__main__':main()
