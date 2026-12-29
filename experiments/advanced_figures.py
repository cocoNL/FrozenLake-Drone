"""Aggregate advanced challenge metrics and generate report-quality diagrams."""
from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from lake import ARROWS
from advanced import challenge,score
from demo import SimulatedDrone,run_episode

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results';ADV=RESULTS/'advanced';FIG=RESULTS/'figures'
data=json.loads((ADV/'advanced.json').read_text());lake=challenge()
names=['Nominal shortest Q','Wind Q (goal reward)','Weighted Q','Weighted Expected SARSA','Weighted Dyna-Q','Weighted Q without shaping','Weighted VI reference']
labels=['Nominal Q','Wind Q','Weighted Q','Weighted ExpSARSA','Weighted Dyna-Q','Weighted Q no shaping','Weighted VI']
colors=['#a0aab9','#5c8cd2','#1b9e77','#d89134','#795bb8','#55a7aa','#37445a']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})


def save(fig,name):
    fig.tight_layout();fig.savefig(FIG/f'{name}.png',dpi=180,bbox_inches='tight');plt.close(fig)


def main():
    summaries=[]
    for name in names:
        runs=data['methods'][name];m=[r['test'] for r in runs]
        summaries.append(dict(method=name,seeds=len(runs),**{k:float(np.mean([x[k] for x in m])) for k in ('success','hole','timeout','steps','cost')},success_sd=float(np.std([x['success'] for x in m],ddof=1)) if len(m)>1 else 0,utility=float(np.mean([score(x) for x in m]))))
    with (ADV/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    fig,axes=plt.subplots(1,3,figsize=(13.1,4.3))
    for ax,key,title in zip(axes,['success','cost','utility'],['Goal arrival rate','Expected cumulative cost','Risk-cost utility']):
        vals=[r[key] for r in summaries];ax.barh(np.arange(len(vals)),vals,color=colors)
        ax.set_yticks(np.arange(len(vals)),labels if key=='success' else ['']*len(vals));ax.invert_yaxis();ax.set_title(title);ax.grid(axis='x',alpha=.2)
        if key=='success':ax.set_xlim(0,1.1)
        for i,v in enumerate(vals):
            label=f'{v:.2%}' if key=='success' else f'{v:.1f}' if key=='cost' else f'{v:.3f}'
            ax.text(v+(.02 if key!='cost' else 1.5),i,label,va='center',fontsize=8)
    save(fig,'advanced_comparison')
    with (ADV/'wind_sweep.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.15))
    for name,label,color in zip(names,labels,colors):
        points=[r for r in rows if r['method']==name];x=[float(r['slip']) for r in points]
        for ax,key in zip(axes,['success','utility']):ax.plot(x,[float(r[key]) for r in points],label=label,color=color,marker='o',ms=3)
    for ax,label in zip(axes,['Exact goal arrival rate','Risk-cost utility']):ax.axvline(.25,color='#94a3b8',ls=':');ax.set(xlabel='Total lateral-slip probability',ylabel=label);ax.grid(alpha=.2)
    axes[1].legend(fontsize=7,loc='lower left');save(fig,'advanced_wind_sweep')
    fig,axes=plt.subplots(1,3,figsize=(13,4.5))
    for ax,name,label in zip(axes,['Nominal shortest Q','Wind Q (goal reward)','Weighted Q'],['Nominal Q','Wind Q','Weighted Q']):
        run=max(data['methods'][name],key=lambda r:r['validation_score']);p=run['policy'];trace=run_episode(lake,p,0,SimulatedDrone(),lambda _:None);path=[r['state'] for r in trace]
        for s,t in enumerate(lake.tiles):
            r,c=divmod(s,8);color={'S':'#b6e6e4','F':'#e3eef9','H':'#e58794','G':'#87d8ad'}[t]
            if t=='F' and lake.cost[s]>1:color='#efc579' if lake.cost[s]>=5 else '#f5e5b4'
            ax.add_patch(Rectangle((c,r),1,1,facecolor=color,ec='white',lw=1));ax.text(c+.1,r+.16,str(s),fontsize=6)
            if t not in 'HG':ax.text(c+.5,r+.53,ARROWS[p[s]],fontsize=12,ha='center',va='center',color='#71869a')
        rc=np.array([divmod(s,8) for s in path]);ax.plot(rc[:,1]+.5,rc[:,0]+.5,'-',c='#144f96',lw=2);ax.scatter(rc[-1,1]+.5,rc[-1,0]+.5,s=50,c='#193f70',zorder=4)
        cost=sum(lake.cost[s] for s in path[1:]);ax.set(xlim=(0,8),ylim=(8,0),aspect='equal',title=f"{label}: {trace[-1]['status']}, cost={cost:g}");ax.axis('off')
    save(fig,'advanced_routes')


if __name__=='__main__':main()
