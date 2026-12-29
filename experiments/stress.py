"""Single extra hole at each legal cell, holding entry weights fixed."""
from energy import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False})
fig,axs=plt.subplots(1,3,figsize=(12,3.75),layout='constrained',width_ratios=[1.22,1.22,1])
rows=list(csv.DictReader((D/'sweep.csv').open()))
for ax,p in zip(axs,(.25,.5)):
    for method,label,col,style in [('Dijkstra','加权最短路','#747c89',':'),('Q25','固定 Q','#cd591e','--'),('DP','预算规划','#006679','-')]:
        rr=[r for r in rows if r['method']==method and r['mode']=='guarded' and float(r['slip'])==p]
        ax.plot([int(r['budget']) for r in rr],[100*float(r['probability']) for r in rr],style,color=col,lw=2,label=label,marker='o',ms=4)
    ax.set(title=f'侧滑率 {p:.0%}',xlabel='入格代价预算',ylabel='到达率 (%)',ylim=(0,100))
    ax.grid(axis='y',alpha=.22);ax.legend(frameon=False,loc='upper left',fontsize=9)
    ax.spines[['top','right']].set_visible(False)
out=[]
for p in [.25,.5]:
    L=Lake('8x8','guarded',p)
    base,A=solve(L)
    delta=np.full(64,np.nan)
    for cell in np.where(~L.terminal)[0][1:]:
        L.terminal[cell]=True
        old=solve(L,A)[0][80];new=solve(L)[0][80]
        L.terminal[cell]=False
        assert old<=new+1e-10 and new<=base[80]+1e-10
        out.append([p,cell,base[80],old,new,new-old])
        delta[cell]=100*(new-old)
    S=np.array(out)[-np.isfinite(delta).sum():]
    print(p,len(S),S[:,2:].mean(0),S[S[:,-1].argmax()],S[S[:,4].argmin()])
ax=axs[-1]
im=ax.imshow(delta.reshape(8,8),cmap='YlGnBu',vmin=0)
for k,t in enumerate(L.tiles):
    ax.text(k%8,k//8,str(k) if t=='F' else t,ha='center',va='center',fontsize=8,color='white' if delta[k]>np.nanmax(delta)*.55 else '#223446')
ax.set(title='50% 侧滑下重规划增益',xlabel='新增冰洞所在格（格号）',xticks=[],yticks=[])
fig.colorbar(im,ax=ax,orientation='horizontal',shrink=.88,label='到达率变化（百分点）')
fig.savefig(D/'stress.png',dpi=180)
with (D/'closures.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['slip','hole','baseline','frozen','replanned','gain']);w.writerows(out)
