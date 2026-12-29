"""Generate all tables, curves and animated simulation evidence from saved runs."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.animation import FuncAnimation, PillowWriter
from lake import Lake, ARROWS, evaluate_exact, evaluate_mc, oracle
from demo import load_policy, run_episode, SimulatedDrone, save_log

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'
FIGURES=RESULTS/'figures'
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
COLORS={'Random':'#9ca3af','Value iteration':'#111827','Q-learning':'#2563eb','Expected SARSA':'#e79127','Dyna-Q':'#1c9877','DQN':'#9069c1','Double DQN':'#d35463'}


def save(fig,name):
    fig.tight_layout();fig.savefig(FIGURES/f'{name}.png',dpi=180,bbox_inches='tight');plt.close(fig)


def load_runs():
    data=json.loads((RESULTS/'tabular.json').read_text(encoding='utf8'))
    if (RESULTS/'deep.json').exists():
        for scenario,methods in json.loads((RESULTS/'deep.json').read_text()).items():
            data[scenario].update(methods)
    return data


def aggregate(data):
    rows=[]
    for scenario,methods in data.items():
        for method,runs in methods.items():
            if not isinstance(runs,list):continue
            row=dict(scenario=scenario,method=method,seeds=len(runs))
            for metric in ('success','hole','timeout','steps','cost','success_steps'):
                values=[r['test'][metric] for r in runs if r['test'][metric] is not None]
                row[metric]=float(np.mean(values)) if values else None
                if metric=='success':row['success_sd']=float(np.std(values,ddof=1)) if len(values)>1 else 0.
            row['exact_success']=np.mean([r['exact']['success'] for r in runs])
            times=[r['seconds'] for r in runs if 'seconds' in r]
            row['train_seconds_mean']=float(np.mean(times)) if times else None
            rows.append(row)
    with (RESULTS/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return rows


def success_bars(data):
    scenarios=['deterministic','stochastic','guarded'];methods=list(COLORS)
    fig,axes=plt.subplots(1,3,figsize=(13,4.2),sharey=True)
    for ax,scenario in zip(axes,scenarios):
        for i,method in enumerate(methods):
            runs=data[scenario].get(method,[])
            if not runs:continue
            rates=[r['test']['success'] for r in runs]
            ax.bar(i,np.mean(rates),color=COLORS[method],yerr=np.std(rates,ddof=1) if len(rates)>1 else 0,capsize=3)
        ax.set_xticks(range(len(methods)),['Random','VI','Q','ExpSARSA','Dyna-Q','DQN','DDQN'],rotation=45,ha='right')
        ax.set_title(scenario.capitalize());ax.set_ylim(0,1.08);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylabel('Test success rate (mean ± SD)');save(fig,'success_comparison')


def curves(data):
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,sc in zip(axes,['stochastic','guarded']):
        for method,runs in data[sc].items():
            if not isinstance(runs,list) or 'history' not in runs[0]:continue
            histories=np.array([[h['success'] for h in r['history']] for r in runs]);x=[h['transitions']/1000 for h in runs[0]['history']]
            mean=histories.mean(0);sd=histories.std(0)
            ax.plot(x,mean,label=method,color=COLORS[method]);ax.fill_between(x,mean-sd,mean+sd,color=COLORS[method],alpha=.12)
        ax.set(xlabel='Environment transitions (thousands)',title=sc.capitalize(),ylim=(0,1));ax.grid(alpha=.2)
    axes[0].set_ylabel('Validation success; mean ± SD');axes[-1].legend(fontsize=8,loc='lower right');save(fig,'learning_curves')


def draw_map(ax,lake,policy,path=(),title=''):
    colors={'S':'#d7f1f4','F':'#e5eef9','H':'#f6c8cc','G':'#bde8c9'}
    for s,tile in enumerate(lake.tiles):
        r,c=divmod(s,lake.width);ax.add_patch(Rectangle((c,r),1,1,facecolor=colors[tile],edgecolor='white',linewidth=2))
        ax.text(c+.10,r+.15,f'{s} {tile}',fontsize=8,va='center',color='#253c55')
        if tile not in 'HG':ax.text(c+.5,r+.53,ARROWS[policy[s]],fontsize=22 if lake.width==4 else 13,ha='center',va='center',color='#71869a')
        if lake.weighted:ax.text(c+.1,r+.86,f'w={lake.cost[s]:g}',fontsize=8)
    if path:
        coords=np.array([divmod(s,lake.width) for s in path]);ax.plot(coords[:,1]+.5,coords[:,0]+.5,color='#2268c2',lw=2.6,alpha=.82)
        r,c=coords[-1];ax.add_patch(Circle((c+.5,r+.5),.13,color='#143f7e',ec='white',lw=1.5,zorder=5))
    ax.set(xlim=(0,lake.width),ylim=(len(lake.grid),0),aspect='equal',title=title);ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)


def deployment(data):
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    details={}
    for ax,mode in zip(axes,['deterministic','stochastic','guarded']):
        lake=Lake(mode=mode);policy,seed=load_policy(mode)
        # Fixed seed for each replay. Search success only for the illustrative clip;
        # quantitative performance always comes from the independent test set.
        examples={}
        for trial_seed in range(100):
            rows=run_episode(lake,policy,trial_seed,SimulatedDrone(),lambda _:None)
            status=rows[-1]['status']
            if status not in examples:examples[status]=(trial_seed,rows)
            if 'goal' in examples and (mode=='deterministic' or 'hole' in examples):break
        trial_seed,rows=examples['goal']
        for outcome,(episode_seed,trace) in examples.items():
            save_log(trace,RESULTS/'flight_logs'/f'{mode}_{outcome}_seed{episode_seed}.csv')
        path=[row['state'] for row in rows]
        details[mode]={'training_seed':seed,'demonstration_seed':trial_seed,'steps':len(rows)-1,'path':path,'examples':{k:v[0] for k,v in examples.items()}}
        draw_map(ax,lake,policy,path,title=f'{mode.capitalize()} · {len(rows)-1} steps')
        animation_fig,animation_ax=plt.subplots(figsize=(5.3,5.5))
        def frame(i):
            animation_ax.clear();row=rows[i]
            draw_map(animation_ax,lake,policy,path[:i+1],title=f'{mode.capitalize()} simulation | Step {i}/{len(rows)-1}')
            animation_ax.set_xlabel(f"Current={row['state']}   Goal={lake.goal}   Status={row['status']}")
        animation=FuncAnimation(animation_fig,frame,frames=len(rows),repeat=True)
        animation.save(RESULTS/f'{mode}_simulation.gif',writer=PillowWriter(fps=3),dpi=100)
        plt.close(animation_fig)
    save(fig,'policy_and_paths')
    (RESULTS/'deployment.json').write_text(json.dumps(details,indent=2),encoding='utf8')


def robustness(data):
    slips=np.linspace(0,.9,10);fig,ax=plt.subplots(figsize=(7.5,4.3));rows=[]
    for source in ('deterministic','stochastic','guarded'):
        policy,_=load_policy(source)
        for target in ('stochastic','guarded'):
            rates=[]
            for slip in slips:
                lake=Lake(mode=target,slip=float(slip));metrics=evaluate_exact(lake,policy)
                rates.append(metrics['success']);rows.append(dict(train=source,test=target,slip=slip,**metrics))
            ax.plot(slips,rates,label=f'{source} → {target}',linestyle='-' if target=='stochastic' else '--')
    ax.axvline(2/3,color='#6b7280',ls=':',label='Course slip=2/3');ax.set(xlabel='Total probability of lateral slip',ylabel='Exact 100-step success',ylim=(0,1.05));ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2);save(fig,'slip_robustness')
    with (RESULTS/'robustness.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def extensions(data):
    lake=Lake(mode='deterministic',weighted=True)
    baseline,_=load_policy('deterministic');weighted,_=load_policy('deterministic',scenario='weighted')
    def path(policy):return [r['state'] for r in run_episode(lake,policy,0,SimulatedDrone(),lambda _:None)]
    fig,axes=plt.subplots(1,2,figsize=(8.1,4.2))
    for ax,policy,name in zip(axes,[baseline,weighted],['Unweighted training','Weighted training']):
        draw_map(ax,lake,policy,path(policy),title=f"{name} · cost {evaluate_exact(lake,policy)['cost']:.0f}")
    save(fig,'weighted_paths')
    fig,ax=plt.subplots(figsize=(7,4));methods=['Q-learning','Expected SARSA','Dyna-Q']
    for i,method in enumerate(methods):
        for j,scenario in enumerate(['large','large_shaped']):
            values=[r['test']['success'] for r in data[scenario][method]]
            ax.bar(i+(j-.5)*.32,np.mean(values),width=.3,color=['#8f9eaf','#2078bb'][j],label=['Sparse reward','Potential shaping'][j] if i==0 else None)
    ax.set_xticks(range(3),methods);ax.set(ylabel='8×8 test success',ylim=(0,1.08));ax.legend();ax.grid(axis='y',alpha=.2);save(fig,'large_shaping')
    large=Lake(map_name='8x8',mode='deterministic',horizon=150);policy,_=load_policy('deterministic',scenario='large_shaped')
    fig,ax=plt.subplots(figsize=(7,6));draw_map(ax,large,policy,[r['state'] for r in run_episode(large,policy,0,SimulatedDrone(),lambda _:None)],title='8×8 Q-learning + potential shaping');save(fig,'large_policy')
    (RESULTS/'weighted_cross_eval.json').write_text(json.dumps({'unweighted':evaluate_exact(lake,baseline),'weighted':evaluate_exact(lake,weighted)},indent=2))
    if 'Double DQN + shaping' in data['deterministic']:
        fig,ax=plt.subplots(figsize=(7,3.8))
        for method,color in [('DQN','#9069c1'),('Double DQN','#d35463'),('Double DQN + shaping','#1c9877')]:
            runs=data['deterministic'][method]
            values=np.array([[h['success'] for h in run['history']] for run in runs])
            x=[h['transitions']/1000 for h in runs[0]['history']]
            ax.plot(x,values.mean(0),label=method,color=color);ax.fill_between(x,values.mean(0)-values.std(0),values.mean(0)+values.std(0),color=color,alpha=.13)
        ax.set(xlabel='Environment transitions (thousands)',ylabel='Validation success',ylim=(0,1.05));ax.legend();ax.grid(alpha=.2);save(fig,'deep_shaping')


def main():
    data=load_runs();aggregate(data);success_bars(data);curves(data);deployment(data);robustness(data);extensions(data)
    for mode in ('deterministic','stochastic','guarded'):
        lake=Lake(mode=mode);value=np.zeros(lake.n)
        for _ in range(lake.horizon):
            value=np.sum(lake.p*(lake.reward+value[None,None,:]*~lake.terminal),axis=2).max(axis=1)
        print('Finite-horizon maximum',mode,value[0])


if __name__=='__main__':main()
