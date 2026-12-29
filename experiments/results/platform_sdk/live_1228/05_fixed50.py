# 05_fixed50 | FrozenLake | SIMULATION ONLY
# PhantasyIsland 6.0.4 / SIMULATION ONLY
# Match CELL_CM to the scene. The SDK reports absolute x/y/h in centimeters.
from ph0apy import FH0A
import random

PORT="COM5"
MODE='guarded'
WIDTH=8
GRID='SFFFFFFFFFFFFFFFFFFHFFFFFFFFFHFFFFFHFFFFFHHFFFHFFHFFHFHFFFFHFFFG'
POLICY=[3, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 2, 2, 1, 1, 3, 3, 0, 0, 2, 3, 2, 1, 0, 3, 0, 2, 3, 0, 2, 1, 1, 3, 3, 0, 2, 2, 3, 1, 3, 0, 0, 1, 3, 0, 0, 2, 0, 0, 2, 3, 0, 1, 0, 2, 1, 1, 0, 0, 1, 2, 2, 0]
CELL_CM=16
H=100
SPEED=45
SLIP=0.5
SEED=2
MAX_STEPS=150
RESTART_XY=(20, 50)
CUSTOM=False
DIR=[(0,-1),(1,0),(0,1),(-1,0)]
NAMES=["left","forward","right","back"]
rng=random.Random(SEED)

def log(*args):
    print("  |  "+" ".join(map(str,args))+"  ")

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
    value=rng.random()*sum(p for b,p in options)
    for b,p in options:
        value-=p
        if value<=0:return b
    return options[-1][0]

LABEL='FIXED Q / 50%'
COST=[1.0, 1.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 1.0, 1.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 1.0, 1.0, 3.0, 1.0, 3.0, 3.0, 1.0, 5.0, 1.0, 1.0, 1.0, 3.0, 3.0, 1.0, 3.0, 5.0, 1.0, 3.0, 3.0, 1.0, 3.0, 3.0, 3.0, 5.0, 3.0, 1.0, 1.0, 3.0, 3.0, 3.0, 1.0, 3.0, 3.0, 1.0, 3.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0]

def show(s,path,step,command,executed,feedback,status):
    xyz=tuple(round(float(x),2) for x in feedback)
    log(LABEL, " | ",WIDTH,"x",WIDTH," | seed",SEED, " | p",round(SLIP,3))
    log("STEP",step,"CELL",s,"GOAL",WIDTH*WIDTH-1,status)
    log("ACTION",command,"->",executed,"COST",int(sum(COST[k] for k in path[1:])))
    log("XYZ cm",xyz)
    if LABEL=="ADAPTIVE":log("Slip estimate",round(observer.estimate(),4))
    for row in range(WIDTH):
        log(" ".join("@" if k==s else "*" if k in path and GRID[k]=="F" else GRID[k] if GRID[k]!="F" else str(int(COST[k])) if COST[k]>1 else "." for k in range(row*WIDTH,(row+1)*WIDTH)))
    log("PATH","-".join(str(i) for i in path[-12:]))
    log(LABEL, "STEP",step, "CELL",s,"/",WIDTH*WIDTH-1,status)
    log(command,"->",executed,"COST",int(sum(COST[k] for k in path[1:])), "p~"+str(round(observer.estimate(),3)) if LABEL=="ADAPTIVE" else "")
    log("XYZ cm",xyz)


fh=FH0A()
fh.add_uav(PORT)
fh.mode(PORT,4)
fh.sleep(2)
origin=position(fh)
if origin is None or len(origin)!=3 or not all(abs(x)<10000 for x in origin):
    raise RuntimeError("No valid starting position feedback")
if abs(origin[2])>3:raise RuntimeError("Reset the scene before takeoff")
if CUSTOM and any(abs(origin[i]-RESTART_XY[i])>6 for i in (0,1)):
    raise RuntimeError("Reset the matching FrozenLake custom scene first")
if not CUSTOM and not any(all(abs(origin[i]-xy[i])<=6 for i in (0,1))
                          for xy in ((20,50),(95,125),(132,162))):
    raise RuntimeError("Check task scene 1 and reset the simulator")
log("SDK_START",origin,"MODE",MODE,"SEED",SEED,"CELL_CM",CELL_CM)
path=[0]
state=0
status="not_started"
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
    log("SDK_TAKEOFF",start)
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
        else:
            fh.sleep(0.7)
            feedback=wait_position(fh,target)
        measured=tuple(int(round((feedback[i]-origin[i])/CELL_CM)) for i in (0,1))
        if measured!=(r,c):raise RuntimeError("Unexpected measured cell")
        observed=measured[0]*WIDTH+measured[1]
        state=observed
        path.append(state)
        status="goal" if GRID[state]=="G" else "hole" if GRID[state]=="H" else "timeout" if step==MAX_STEPS else "flight"
        show(state,path,step,NAMES[planned],NAMES[executed],feedback,status)
        fh.sleep(0.45)
        if status!="flight":break
except Exception:
    status="aborted"
    raise
finally:
    if fh.land(PORT) is False:raise RuntimeError("Landing rejected")
    fh.sleep(5)
    landed=position(fh)
    log("SDK_LAND",landed,"FINAL_CELL",state)
    if landed is None or len(landed)!=3 or not abs(landed[2])<=3:
        raise RuntimeError("Touchdown feedback missing or too high")
    log("LAND_CHECK OK")
    log("SUMMARY",LABEL,"SEED",SEED,"STATUS",status,"STEPS",len(path)-1)
    log("TRAIL","-".join(str(i) for i in path))
    log("COST",int(sum(COST[k] for k in path[1:])))
    if LABEL=="ADAPTIVE":log("SLIP_EST",round(observer.estimate(),5))

    log(LABEL,"STATUS",status,"STEPS",len(path)-1,"p~"+str(round(observer.estimate(),4)) if LABEL=="ADAPTIVE" else "")
    log("CELL",state,"COST",int(sum(COST[k] for k in path[1:])), "LAND cm",tuple(round(float(x),3) for x in landed))
