"""8x8 weighted obstacle field, stochastic wind and policy-transfer ablations."""
import csv
import json
from pathlib import Path
import numpy as np
from lake import Lake, evaluate_exact, evaluate_mc, oracle
from train import train_chunk, SEEDS
from platform_scene import make_scene

ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/'results'/'advanced'
OUTPUT.mkdir(parents=True,exist_ok=True)
GAMMA=.99
BUDGET=320000
TRAIN_SLIP=.25
COST_PENALTY=.008
HOLE_PENALTY=.4


def challenge(mode='guarded', slip=TRAIN_SLIP, weighted=True):
    lake=Lake(map_name='8x8',mode=mode,slip=slip,horizon=150)
    holes=[s for s,t in enumerate(lake.tiles) if t=='H']
    for s,tile in enumerate(lake.tiles):
        r,c=divmod(s,8)
        if tile=='F':
            # A high-energy strip along the top/east route; obstacles also increase
            # near-obstacle cost when the aircraft needs more correction margin.
            if (r<=1 and c>=2) or (c==7 and r<=4):lake.cost[s]=5.
            if any(abs(r-h//8)+abs(c-h%8)==1 for h in holes):lake.cost[s]=max(lake.cost[s],3.)
    if weighted:
        for s in range(lake.n):
            if lake.terminal[s]:continue
            for a in range(4):
                for _,nxt,_ in lake.outcomes(s,a):
                    lake.reward[s,a,nxt]=float(nxt==lake.goal)-COST_PENALTY*lake.cost[nxt]-HOLE_PENALTY*float(lake.tiles[nxt]=='H')
    return lake


def score(metrics):
    return metrics['success']-COST_PENALTY*metrics['cost']-HOLE_PENALTY*metrics['hole']


def fit(method,seed,weighted,mode='guarded',shaped=True):
    lake=challenge(mode=mode,weighted=weighted)
    q=np.zeros((lake.n,4));visits=np.zeros_like(q);counts=np.zeros_like(lake.p)
    rewards=lake.reward.copy()
    if shaped:
        distance=np.array([abs(s//8-7)+abs(s%8-7) for s in range(64)])
        potential=.04*(distance[0]-distance);potential[lake.terminal]=0
        rewards += GAMMA*potential[None,None,:]-potential[:,None,None]
    state=age=0;best=None;history=[]
    for i in range(1,21):
        state,age=train_chunk(lake.cdf,rewards,lake.terminal,q,visits,counts,state,age,(i-1)*BUDGET//20,
                              i*BUDGET//20,BUDGET,GAMMA,method,lake.horizon,seed*1000+i)
        policy=q.argmax(1);metrics=evaluate_mc(lake,policy,1900000+seed,1500)
        merit=score(metrics) if weighted else metrics['success']-.0001*metrics['steps']
        history.append(dict(transitions=i*BUDGET//20,policy=policy.tolist(),**metrics))
        if best is None or merit>best[0]:best=(merit,policy.copy(),q.copy(),i*BUDGET//20)
    merit,policy,q,checkpoint=best
    target=challenge()
    return dict(seed=seed,policy=policy.tolist(),q=q.tolist(),history=history,checkpoint=checkpoint,
                validation_score=float(merit),test=evaluate_mc(target,policy,2800000+seed,10000),exact=evaluate_exact(target,policy))


def main():
    target=challenge()
    configs=[('Nominal shortest Q',0,False,'deterministic',True),
             ('Wind Q (goal reward)',0,False,'guarded',True),
             ('Weighted Q',0,True,'guarded',True),
             ('Weighted Expected SARSA',1,True,'guarded',True),
             ('Weighted Dyna-Q',2,True,'guarded',True),
             ('Weighted Q without shaping',0,True,'guarded',False)]
    reference,_=oracle(target,GAMMA)
    data={'map':target.grid,'cost':target.cost.tolist(),'train_slip':TRAIN_SLIP,'horizon':150,'budget':BUDGET,
          'reward':{'cost':COST_PENALTY,'hole':HOLE_PENALTY},'methods':{'Weighted VI reference':[dict(policy=reference.tolist(),exact=evaluate_exact(target,reference),test=evaluate_mc(target,reference,2800011,10000))]}}
    for name,method,weighted,mode,shaped in configs:
        data['methods'][name]=[]
        for seed in SEEDS:
            result=fit(method,seed,weighted,mode,shaped)
            data['methods'][name].append(result)
            print(name,seed,'success',round(result['test']['success'],3),'cost',round(result['test']['cost'],2),'score',round(score(result['test']),3),flush=True)
            (OUTPUT/'advanced.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    rows=[]
    for name,runs in data['methods'].items():
        for slip in (0.,.1,.25,.4,.5,2/3):
            evaluation=challenge(slip=slip)
            metrics=[evaluate_exact(evaluation,r['policy']) for r in runs]
            rows.append(dict(method=name,slip=slip,seeds=len(runs),**{k:float(np.mean([x[k] for x in metrics])) for k in ('success','hole','timeout','steps','cost')},
                             utility=float(np.mean([score(x) for x in metrics]))))
    with (OUTPUT/'wind_sweep.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (ROOT/'platform'/'加权冰湖8x8.json').write_text(json.dumps(make_scene(target.grid,.6,.8,target.cost),indent=2,ensure_ascii=False),encoding='utf8')


if __name__=='__main__':main()
