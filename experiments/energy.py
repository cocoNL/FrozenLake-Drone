"""Exact cost-limited reachability on the course map. Run from project root."""
import ast,csv,random,json
from pathlib import Path
import numpy as np
from lake import Lake
D=Path(__file__).resolve().parent/'results/platform_sdk/energy'
D.mkdir(parents=True,exist_ok=True)
source=(D.parent/'color_1228/c02_weighted.py').read_text('utf8')
def param(key):
    return ast.literal_eval(next(l.split('=',1)[1] for l in source.splitlines() if l.startswith(key+'=')))
cost=np.array(param('COST'),int)
fixed=np.array(param('POLICY'))
assert param('GRID')==Lake('8x8').tiles
I=np.arange(64)
def shortest(weights):
    lake=Lake('8x8')
    dist=np.full(64,1e6);dist[-1]=0
    for _ in range(64):
        q=np.array([[dist[lake.neighbor(s,a)]+weights[lake.neighbor(s,a)] for a in range(4)] for s in I])
        dist[~lake.terminal]=q.min(1)[~lake.terminal]
    return q.argmin(1),int(dist[0])
def solve(L,policy=None,weights=cost):
    # Every entry costs at least one, hence a strictly smaller budget.
    V=np.zeros((151,64));V[:,63]=1
    A=np.zeros_like(V,int)
    for b in range(1,len(V)):
        future=V[np.maximum(0,b-weights),I]*(weights<=b)
        q=L.p@future
        A[b]=q.argmax(1) if policy is None else policy if policy.ndim==1 else policy[b]
        V[b,~L.terminal]=q[I,A[b]][~L.terminal]
    return V[:,0],A
def trial(L,A,b,seed):
    rng=random.Random(seed);path=[0]
    while b>0 and not L.terminal[path[-1]]:
        s=path[-1];opts=L.outcomes(s,int(A[b,s]))
        _,k,_=rng.choices(opts,weights=[x[2] for x in opts])[0]
        if cost[k]>b:break
        b-=cost[k];path.append(int(k))
    return path
def main():
    equal,m=shortest(np.ones(64));weighted,c=shortest(cost)
    print('min steps and cost',m,c)
    rows=[];checks=[]
    for mode in ('guarded','stochastic'):
        anchor=solve(Lake('8x8',mode,.25))[1]
        for slip in (0,.1,.25,.4,.5,2/3,.8):
            L=Lake('8x8',mode,slip)
            v,A=solve(L)
            assert np.all(np.diff(v)>-1e-10) and np.max(v)<=1+1e-10
            if slip==0:assert v[c]==1 and not v[c-1]
            for name,P in [('BFS',equal),('Dijkstra',weighted),('Q25',fixed),('DP25',anchor),('DP',A)]:
                u,_=solve(L,P)
                assert np.max(u-v)<1e-10
                for b in (30,40,50,60,70,80,90,100,120,150):
                    rows.append([mode,slip,name,b,u[b]])
            if mode=='guarded' and slip in (.25,.5):
                for B in (60,80,100):
                    hits=sum(trial(L,A,B,i)[-1]==63 for i in range(5000))
                    checks.append([slip,B,v[B],hits/5000])
                    assert abs(v[B]-hits/5000)<.03
                if slip==.5:export(L,A)
    for name,header,data in [('sweep','mode,slip,method,budget,probability',rows),('validation','slip,budget,exact,mc5000',checks)]:
        with (D/(name+'.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(header.split(','));w.writerows(data)
    print(checks)
    for row in rows:
        if row[0]=='guarded' and row[1] in (.25,.5) and row[3] in (60,80,100): print(*row)
def export(L,A):
    B=80
    for seed in range(10):
        path=trial(L,A,B,seed)
        print(seed,path[-1],len(path)-1,cost[path[1:]].sum())
    seed=2
    path=trial(L,A,B,seed)
    if path[-1]!=63:seed=next(i for i in range(100) if trial(L,A,B,i)[-1]==63)
    path=trial(L,A,B,seed)
    print('demo',seed,path)
    (D/'expected.json').write_text(json.dumps(path))
    data=''.join(str(i) for i in A[:B+1].flat)
    src=source.replace('c02_weighted','e80').replace('SLIP=0.25','SLIP=0.5').replace('SEED=2','SEED='+str(seed)).replace("LABEL='WEIGHTED Q'","LABEL='ENERGY DP'\nBUDGET=80\nTABLE="+repr(data)).replace('planned=POLICY[state]','left=BUDGET-int(sum(COST[k] for k in path[1:]))\n        if left<=0:\n            status="exhausted"\n            break\n        planned=int(TABLE[left*64+state])').replace('nxt=neighbor(state,executed)','nxt=neighbor(state,executed)\n        if COST[nxt]>left:\n            status="exhausted"\n            break').replace('log("XYZ cm",xyz)','log("LEFT",BUDGET-int(sum(COST[k] for k in path[1:])),"XYZ cm",xyz)')
    compile(src,'e80.py','exec')
    (D/'e80.py').write_text(src,'utf8')
    fail=trial(L,A,B,2)
    (D/'failure.json').write_text(json.dumps(fail))
    (D/'e02.py').write_text(src.replace('# e80 |','# e02 |').replace('SEED='+str(seed),'SEED=2'),'utf8')
if __name__=='__main__':main()
