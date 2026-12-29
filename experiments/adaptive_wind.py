"""Online estimation in a fixed but hidden slip regime. Simulator observations only."""
import csv
import json
from pathlib import Path
import numpy as np
from advanced import challenge
from lake import evaluate_exact

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'integration'
P=np.array([0.,.1,.25,.4,.5,2/3])
TEST=np.array([0.,.05,.1,.18,.25,.32,.4,.45,.5,.58,2/3])
N=10000


def plan(models):
    # Fixed action preference for each known wind model, 150 decisions to go.
    q=np.zeros((151,len(P),64,4))
    for i,lake in enumerate(models):
        v=np.zeros(64)
        for k in range(1,151):
            v[lake.terminal]=-200.
            v[lake.goal]=500.
            q[k,i]=lake.p@(v-lake.cost)
            v=q[k,i].max(1)
    return q


def simulate(lake,candidates,q,algorithm,uniforms,fixed):
    count=len(uniforms)
    weights=np.full((count,len(P)),1/len(P))
    s=np.zeros(count,dtype=int)
    cost=np.zeros(count)
    steps=np.zeros(count)
    predictions=[]
    for i in range(150):
        ids=np.flatnonzero(~lake.terminal[s])
        if not len(ids):break
        cur=s[ids]
        if algorithm=='posterior':
            # No true wind or future simulated actions are available to the policy.
            v=(q[150-i,:,cur,:]*weights[ids,:,None]).sum(1)
            a=v.argmax(1)
            if i in (0,5,10,20):predictions.append((i,len(ids),float((weights[ids]@P).mean())))
        elif algorithm=='fixed_dp':
            a=q[150-i,2,cur].argmax(1)
        else:
            a=fixed[algorithm][cur]
        nxt=(uniforms[ids,i,None]>=lake.cdf[cur,a]).sum(1)
        if algorithm=='posterior':
            w=weights[ids]*candidates[:,cur,a,nxt].T
            assert (w.sum(1)>0).all()
            weights[ids]=w/w.sum(1,keepdims=True)
        s[ids]=nxt
        cost[ids]+=lake.cost[nxt]
        steps[ids]+=1
    wins=s==lake.goal
    holes=lake.terminal[s]&~wins
    return dict(success=float(wins.mean()),hole=float(holes.mean()),timeout=float((~lake.terminal[s]).mean()),
                cost=float(cost.mean()),steps=float(steps.mean())),wins,predictions


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    models=[challenge(slip=p) for p in P]
    candidates=np.stack([l.p for l in models])
    q=plan(models)
    data=json.loads((ROOT/'results/advanced/advanced.json').read_text(encoding='utf8'))
    fixed={name:np.array(max(data['methods'][label],key=lambda r:r['validation_score'])['policy'])
           for name,label in [('weighted_q','Weighted Q'),('goal_q','Wind Q (goal reward)')]}
    rows=[]
    predictions={}
    for idx,p in enumerate(TEST):
        lake=challenge(slip=p)
        u=np.random.default_rng(30920+idx).random((N,150))
        for algorithm in ['weighted_q','goal_q','fixed_dp','posterior']:
            m,won,pred=simulate(lake,candidates,q,algorithm,u,fixed)
            if algorithm in fixed:
                e=evaluate_exact(lake,fixed[algorithm])
                assert abs(e['success']-m['success'])<.022
            if algorithm=='weighted_q':base=won
            if algorithm=='posterior':predictions[str(p)]=pred
            diff=won.astype(float)-base
            se=diff.std(ddof=1)/np.sqrt(N)
            rows.append(dict(slip=p,method=algorithm,episodes=N,seed=30920+idx,**m,
                             delta=diff.mean(),low=diff.mean()-1.96*se,high=diff.mean()+1.96*se))
        print(round(p,3),[(round(r['success']*100,2),round(r['cost'],1)) for r in rows[-4:]],flush=True)
    with (OUT/'adaptive_wind.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    (OUT/'wind_estimates.json').write_text(json.dumps(predictions,indent=2))
    for method in ['weighted_q','goal_q','fixed_dp','posterior']:
        group=[r for r in rows if r['method']==method]
        print(method,[round(np.mean([r[k] for r in group]),5) for k in ['success','cost','hole','timeout']])
    figure(rows)


def figure(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    fig,axs=plt.subplots(1,2,figsize=(11,4.3),dpi=200)
    for name,c,label,shape in [('weighted_q','#1264ab','固定加权 Q','o'),('goal_q','#797e90','仅目标 Q','^'),
                               ('fixed_dp','#cb7939','固定风况规划','s'),('posterior','#008574','在线估计风况','D')]:
        g=[r for r in rows if r['method']==name]
        for ax,key,rate in zip(axs,('success','cost'),(100,1)):
            ax.plot(TEST*100,[r[key]*rate for r in g],label=label,color=c,lw=2 if name=='posterior' else 1.5,
                    marker=shape,markersize=4,markerfacecolor='white' if name!='posterior' else c)
    for ax,title in zip(axs,['到达率（%）','每回合平均加权代价']):
        ax.set_title(title,loc='left',pad=10,color='#183b60',weight='bold')
        ax.set_xlabel('总侧滑概率（%）')
        ax.grid(axis='y',alpha=.24)
        ax.spines[['top','right']].set_visible(False)
    axs[0].set_ylim(-3,105)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.085,1,1))
    fig.savefig(OUT/'adaptive_wind.png')
    plt.close(fig)


if __name__=='__main__':main()
