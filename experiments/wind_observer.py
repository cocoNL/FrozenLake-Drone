"""Pure Python deployment of adaptive_wind.plan. No access to the simulator's true slip."""
class WindObserver:
    def __init__(self,tiles,cost,horizon):
        self.ps=(0.,.1,.25,.4,.5,2/3)
        self.prob=[1/6]*6
        self.k=horizon
        self.edges=[]
        self.q=[]
        for p in self.ps:
            edges=[]
            for s in range(64):
                r,c=divmod(s,8)
                for a in range(4):
                    opts=[]
                    for b,w in ((a,1-p),((a-1)%4,p/2),((a+1)%4,p/2)):
                        dr,dc=((0,-1),(1,0),(0,1),(-1,0))[b]
                        if w and 0<=r+dr<8 and 0<=c+dc<8:
                            opts.append((s+dr*8+dc,w))
                    total=sum(w for n,w in opts)
                    edges.append([(n,w/total) for n,w in opts] or [(s,1.)])
            self.edges.append(edges)
            v=[0.]*64
            tables=[None]
            for step in range(horizon):
                pay=[(500. if t=='G' else -200. if t=='H' else v[j])-cost[j] for j,t in enumerate(tiles)]
                q=[sum(pay[n]*w for n,w in opts) for opts in edges]
                tables.append(q)
                v=[max(q[j:j+4]) for j in range(0,256,4)]
            self.q.append(tables)

    def values(self,s):
        if not self.k:return [0.]*4
        return [sum(b*model[self.k][s*4+a] for b,model in zip(self.prob,self.q)) for a in range(4)]

    def act(self,s):
        values=self.values(s)
        return max(range(4),key=lambda a:values[a])

    def update(self,s,a,nxt):
        w=[b*sum(p for n,p in edges[s*4+a] if n==nxt) for b,edges in zip(self.prob,self.edges)]
        total=sum(w)
        if not total:raise ValueError('Unexpected observation')
        self.prob=[x/total for x in w]
        self.k-=1

    def estimate(self):
        return sum(p*b for p,b in zip(self.ps,self.prob))
