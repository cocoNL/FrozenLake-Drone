"""Export compact native PhantasyIsland SDK scripts; no external Python packages."""
import json
from pathlib import Path
from demo import load_policy

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'platform'
OUT.mkdir(exist_ok=True)

NATIVE='''# PhantasyIsland 6.0.4 / SIMULATION ONLY
# Match CELL_CM to the scene. The SDK reports absolute x/y/h in centimeters.
from ph0apy import FH0A
import random

PORT="COM5"
MODE=__MODE__
WIDTH=__WIDTH__
GRID=__GRID__
POLICY=__POLICY__
CELL_CM=__CELL__
H=100
SPEED=60
SLIP=__SLIP__
SEED=__SEED__
MAX_STEPS=__HORIZON__
RESTART_XY=__RESTART__
DIR=[(0,-1),(1,0),(0,1),(-1,0)]
NAMES=["left","forward","right","back"]
random.seed(SEED)

def position(client):
    raw=client.get_position(PORT)
    try:
        return tuple(float(v) for v in raw)
    except (TypeError,ValueError):
        return None

def wait_position(client, target, tolerance=6, attempts=24):
    for k in range(attempts):
        client.sleep(.5)
        p=position(client)
        if p is not None and all(abs(p[i]-target[i])<=tolerance for i in range(3)):
            return p
    raise RuntimeError("Position did not reach target: "+str(target)+" feedback="+str(position(client)))

def neighbor(s,a):
    r,c=divmod(s,WIDTH)
    dr,dc=DIR[a]
    r,c=r+dr,c+dc
    return r*WIDTH+c if 0<=r<WIDTH and 0<=c<WIDTH else s

def actual(s,a):
    if MODE=="deterministic":return a
    options=[(a,1-SLIP),((a-1)%4,SLIP/2),((a+1)%4,SLIP/2)]
    options=[(b,p) for b,p in options if p>0 and (MODE!="guarded" or neighbor(s,b)!=s)]
    value=random.random()*sum(p for b,p in options)
    for b,p in options:
        value-=p
        if value<=0:return b
    return options[-1][0]

def show(s,path,step,command,executed,feedback,status):
    print("STEP",step,"CELL",s,"GOAL",WIDTH*WIDTH-1,"STATUS",status)
    print("POS_CM",feedback,"POLICY",command,"ACTUAL",executed)
    print("PATH", "-".join(str(i) for i in path))
    for row in range(WIDTH):
        print(" ".join("%02d:%s"%(i,"@" if i==s else "*" if i in path and GRID[i]=="F" else GRID[i]) for i in range(row*WIDTH,(row+1)*WIDTH)))

fh=FH0A()
fh.add_uav(PORT)
fh.mode(PORT,4)
fh.sleep(2)
origin=position(fh)
if origin is None:raise RuntimeError("No starting position feedback")
print("SDK_START",origin,"MODE",MODE,"SEED",SEED,"CELL_CM",CELL_CM)
path=[0]
state=0
try:
    if fh.takeoff(PORT,H) is False:raise RuntimeError("Takeoff command rejected")
    start=wait_position(fh,(origin[0],origin[1],H),8)
    fh.speed(PORT,SPEED)
    if RESTART_XY is not None:
        desired=(RESTART_XY[0],RESTART_XY[1],H)
        if abs(start[0]-desired[0])>6 or abs(start[1]-desired[1])>6:
            if fh.goto(PORT,*desired) is False:raise RuntimeError("Start reposition rejected")
            start=wait_position(fh,desired)
        origin=desired
    print("SDK_TAKEOFF",start)
    show(state,path,0,"-","-",start,"start")
    for step in range(1,MAX_STEPS+1):
        planned=POLICY[state]
        executed=actual(state,planned)
        nxt=neighbor(state,executed)
        r,c=divmod(nxt,WIDTH)
        target=(int(round(origin[0]+r*CELL_CM)),int(round(origin[1]+c*CELL_CM)),H)
        if nxt!=state:
            if fh.goto(PORT,*target) is False:raise RuntimeError("goto rejected")
            feedback=wait_position(fh,target)
        else:feedback=position(fh)
        state=nxt
        path.append(state)
        status="goal" if GRID[state]=="G" else "hole" if GRID[state]=="H" else "timeout" if step==MAX_STEPS else "flight"
        show(state,path,step,NAMES[planned],NAMES[executed],feedback,status)
        if status!="flight":break
finally:
    fh.land(PORT)
    fh.sleep(5)
    print("SDK_LAND",position(fh),"FINAL_CELL",state,"TRAIL",path)
'''


def generate(name,mode,grid,policy,cell,slip,seed,horizon,restart=None):
    source=NATIVE
    for key,value in {'MODE':repr(mode),'GRID':repr(''.join(grid)),'POLICY':repr(list(policy)),'WIDTH':len(grid[0]),'CELL':cell,'SLIP':slip,'SEED':seed,'HORIZON':horizon,'RESTART':repr(restart)}.items():
        source=source.replace('__'+key+'__',str(value))
    (OUT/name).write_text(source,encoding='utf8')


def main():
    grid=('SFFF','FHFH','FFFH','HFFG')
    for mode in ('deterministic','guarded','stochastic'):
        policy,_=load_policy(mode)
        generate(f'原生SDK_4x4_{mode}.py',mode,grid,policy.tolist(),100,2/3,0,100)
        generate(f'原场景紧凑SDK_{mode}.py',mode,grid,policy.tolist(),25,2/3,0,100,(20,50))
    policy,_=load_policy('deterministic',scenario='weighted')
    generate('原场景紧凑SDK_weighted.py','deterministic',grid,policy.tolist(),25,0,0,100,(20,50))
    if (ROOT.parent/'src').exists():
        from flight_bridge import select
        for mode in ('deterministic','guarded'):
            for source in ('team','ddqn'):
                _,model=select(mode,source)
                generate(f'联合SDK_{source}_{mode}.py',mode,grid,model.greedy_action_map(),25,2/3,0,100,(20,50))
    advanced=ROOT/'results'/'advanced'/'advanced.json'
    if advanced.exists():
        data=json.loads(advanced.read_text());runs=data['methods']['Weighted Q'];run=max(runs,key=lambda x:x['validation_score'])
        generate('原生SDK_加权8x8.py','guarded',data['map'],run['policy'],60,data['train_slip'],0,150)
        base=(OUT/'原生SDK_加权8x8.py').read_text(encoding='utf8')
        code=(ROOT/'wind_observer.py').read_text(encoding='utf8')
        program=base.replace('SLIP=0.25','SLIP=0.5').replace(
            'fh=FH0A()',code+'\nobserver=WindObserver(GRID,'+repr(data['cost'])+',MAX_STEPS)\nfh=FH0A()')
        program=program.replace('planned=POLICY[state]','planned=observer.act(state)').replace(
            '        state=nxt','        observer.update(state,planned,nxt)\n        print("P_EST",observer.estimate())\n        state=nxt')
        (OUT/'原生SDK_自适应8x8.py').write_text(program,encoding='utf8')


if __name__=='__main__':main()
