"""Vectorized online DQN and Double DQN with replay; optional CUDA acceleration."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from lake import Lake, evaluate_exact, evaluate_mc


def fit(lake, seed, double, updates, device, shaped=False):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    start = time.perf_counter()
    online = nn.Sequential(nn.Linear(lake.n,64), nn.ReLU(), nn.Linear(64,64), nn.ReLU(), nn.Linear(64,4)).to(device)
    target = nn.Sequential(nn.Linear(lake.n,64), nn.ReLU(), nn.Linear(64,64), nn.ReLU(), nn.Linear(64,4)).to(device)
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=.001)
    identity = torch.eye(lake.n, device=device)
    lanes, capacity, batch = 40, 40000, 256
    cdf = torch.tensor(lake.cdf, dtype=torch.float32, device=device)
    rewards = torch.tensor(lake.reward, dtype=torch.float32, device=device)
    terminals = torch.tensor(lake.terminal, device=device)
    if shaped:
        distances = np.array([abs(s//lake.width-lake.goal//lake.width)+abs(s%lake.width-lake.goal%lake.width) for s in range(lake.n)])
        potential = .04*(distances[0]-distances)
        potential[lake.terminal]=0.
        potential = torch.tensor(potential,dtype=torch.float32,device=device)
        rewards += .995*potential[None,None,:]-potential[:,None,None]
    states = torch.zeros(lanes, dtype=torch.long, device=device)
    ages = torch.zeros_like(states)
    replay = torch.zeros((capacity,5), device=device)
    history, best, best_score = [], None, -np.inf
    for t in range(updates):
        epsilon = max(.06, 1 - t/(updates*.75))
        with torch.no_grad():
            actions = online(identity[states]).argmax(1)
            explore = torch.rand(lanes,device=device) < epsilon
            actions = torch.where(explore, torch.randint(4,(lanes,),device=device), actions)
            nxt = (torch.rand(lanes,1,device=device) >= cdf[states,actions]).sum(1)
            reward = rewards[states,actions,nxt]
            done = terminals[nxt]
            write = (torch.arange(lanes,device=device)+t*lanes)%capacity
            replay[write] = torch.stack((states,actions,reward,nxt,done),1)
            ages += 1
            reset = done | (ages >= lake.horizon)
            states = torch.where(reset,0,nxt)
            ages = torch.where(reset,0,ages)
        size = min((t+1)*lanes,capacity)
        if size >= 1000:
            samples = replay[torch.randint(size,(batch,),device=device)]
            s,a,r,n,d = samples.T
            pred = online(identity[s.long()]).gather(1,a.long().unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                next_values = target(identity[n.long()])
                if double:
                    chosen = online(identity[n.long()]).argmax(1,keepdim=True)
                    v = next_values.gather(1,chosen).squeeze(1)
                else:
                    v = next_values.max(1).values
                y = r + .995*(1-d)*v
            loss = nn.functional.smooth_l1_loss(pred,y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(online.parameters(),5.)
            optimizer.step()
        if t%125 == 0:
            target.load_state_dict(online.state_dict())
        if (t+1)%(updates//20) == 0:
            with torch.no_grad():
                q = online(identity).cpu().numpy()
            policy = q.argmax(1)
            metric = evaluate_mc(lake,policy,900000+seed,count=1500)
            score = metric['success']-.0001*metric['steps']
            history.append(dict(transitions=(t+1)*lanes,**metric))
            if score > best_score:
                best = (q.copy(),policy.copy(),(t+1)*lanes,{k:v.detach().cpu().clone() for k,v in online.state_dict().items()})
                best_score = score
    q,policy,checkpoint,weights = best
    return dict(seed=seed, q=q.tolist(), policy=policy.tolist(),checkpoint=checkpoint,
                history=history,validation_score=float(best_score),seconds=time.perf_counter()-start,
                exact=evaluate_exact(lake,policy),test=evaluate_mc(lake,policy,800000+seed,count=10000)),weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',default='results/deep.json')
    parser.add_argument('--updates',type=int,default=4000)
    parser.add_argument('--seeds',type=int,default=3)
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--resume',action='store_true',help='Append missing seeds to an existing run with the same configuration')
    parser.add_argument('--shaped-deterministic',action='store_true',help='Run the deterministic Double DQN reward shaping ablation')
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(1)
    out = Path(args.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    print('Device',device,torch.cuda.get_device_name(device) if device.type=='cuda' else '',flush=True)
    data = json.loads(out.read_text(encoding='utf8')) if args.resume and out.exists() else {}
    for mode in (('deterministic',) if args.shaped_deterministic else ('deterministic','stochastic','guarded')):
        data.setdefault(mode,{})
        lake = Lake(mode=mode)
        methods = ((True,'Double DQN + shaping'),) if args.shaped_deterministic else ((False,'DQN'),(True,'Double DQN'))
        for double,name in methods:
            data[mode].setdefault(name,[])
            for seed in [11,23,37,51,79][:args.seeds]:
                if any(run['seed']==seed for run in data[mode][name]):
                    continue
                result,weights = fit(lake,seed,double,args.updates,device,args.shaped_deterministic)
                data[mode][name].append(result)
                torch.save(weights,out.parent/f'{mode}_{name.replace(" ","_")}_{seed}.pt')
                out.write_text(json.dumps(data,indent=2),encoding='utf8')
                print(mode,name,seed,result['test']['success'],f"{result['seconds']:.1f}s",flush=True)


if __name__ == '__main__':
    main()
