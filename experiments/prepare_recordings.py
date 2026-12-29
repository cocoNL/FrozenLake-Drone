"""Export classroom simulator demos. No flight occurs here. Uses the existing trained models."""
from pathlib import Path
import contextlib
import io
import json
import re
import sys
import types
from unittest.mock import patch
from verify_advanced import SDKDouble

ROOT = Path(__file__).resolve().parent
RUN = ROOT/'platform'/'recordings'
RUN.mkdir(parents=True,exist_ok=True)
JOBS=[
    ('01_guarded','原场景紧凑SDK_guarded.py',2,'RANDOM / GUARDED',25),
    ('02_weighted','原生SDK_加权8x8.py',2,'WEIGHTED Q',16),
    ('03_adaptive','原生SDK_自适应8x8.py',2,'ADAPTIVE',16),
    ('04_stochastic','原场景紧凑SDK_stochastic.py',0,'RANDOM / GYM',25),
    ('05_fixed50','原生SDK_加权8x8.py',2,'FIXED Q / 50%',16),
]

def build(job,custom=False):
    key,src,seed,title,spacing=job
    if custom:spacing=60 if spacing==16 else 100
    source=(ROOT/'platform'/src).read_text(encoding='utf8')
    source=re.sub(r'(?m)^CELL_CM=.*$',f'CELL_CM={spacing}',source)
    home=(100,100) if spacing==100 else (80,80) if spacing==60 else (20,50)
    source=re.sub(r'(?m)^RESTART_XY=.*$',f'RESTART_XY={home}\nCUSTOM={custom}',source)
    if key=='05_fixed50':
        assert 'SLIP=0.25\n' in source
        source=source.replace('SLIP=0.25\n','SLIP=0.5\n')
    source=source.replace('SEED=0\n',f'SEED={seed}\n').replace('random.seed(SEED)','rng=random.Random(SEED)').replace('value=random.random()','value=rng.random()')
    source=source.replace('SPEED=60','SPEED=45')
    price=json.loads((ROOT/'results/advanced/advanced.json').read_text(encoding='utf8'))['cost']
    if spacing in (25,100):price=[1.]*16
    source=source.replace('def show(',f'LABEL={title!r}\nCOST={price!r}\n\ndef show(')
    i=source.index('    print("STEP"')
    j=source.index('\n\n',i)
    source=source[:i]+'''    xyz=tuple(round(float(x),2) for x in feedback)
    print(LABEL, " | ",WIDTH,"x",WIDTH," | seed",SEED, " | p",round(SLIP,3))
    print("STEP",step,"CELL",s,"GOAL",WIDTH*WIDTH-1,status)
    print("ACTION",command,"->",executed,"COST",int(sum(COST[k] for k in path[1:])))
    print("XYZ cm",xyz)
    if LABEL=="ADAPTIVE":print("Slip estimate",round(observer.estimate(),4))
    for row in range(WIDTH):
        print(" ".join("@" if k==s else "*" if k in path and GRID[k]=="F" else GRID[k] if GRID[k]!="F" else str(int(COST[k])) if COST[k]>1 else "." for k in range(row*WIDTH,(row+1)*WIDTH)))
    print("PATH","-".join(str(i) for i in path[-12:]))
''' +source[j:]
    source=source.replace('        print("P_EST",observer.estimate())\n','')
    source=source.replace('        else:feedback=position(fh)','        else:\n            fh.sleep(0.7)\n            feedback=wait_position(fh,target)')
    source=source.replace('if origin is None:raise RuntimeError("No starting position feedback")','''if origin is None or len(origin)!=3 or not all(abs(x)<10000 for x in origin):
    raise RuntimeError("No valid starting position feedback")
if abs(origin[2])>3:raise RuntimeError("Reset the scene before takeoff")
if CUSTOM and any(abs(origin[i]-RESTART_XY[i])>6 for i in (0,1)):
    raise RuntimeError("Reset the matching FrozenLake custom scene first")
if not CUSTOM and not any(all(abs(origin[i]-xy[i])<=6 for i in (0,1))
                          for xy in ((20,50),(95,125),(132,162))):
    raise RuntimeError("Check task scene 1 and reset the simulator")''')
    source=source.replace('        if status!="flight":break','        fh.sleep(0.45)\n        if status!="flight":break')
    source=source.replace('        observer.update(state,planned,nxt)\n','')
    source=source.replace('        state=nxt\n','''        measured=tuple(int(round((feedback[i]-origin[i])/CELL_CM)) for i in (0,1))
        if measured!=(r,c):raise RuntimeError("Unexpected measured cell")
        observed=measured[0]*WIDTH+measured[1]
'''+('        observer.update(state,planned,observed)\n' if key=='03_adaptive' else '')+'''        state=observed
''')
    source=source.replace('finally:\n    fh.land(PORT)','except Exception:\n    status="aborted"\n    raise\nfinally:\n    if fh.land(PORT) is False:raise RuntimeError("Landing rejected")')
    source=source.replace('    print("SDK_LAND",position(fh),"FINAL_CELL",state,"TRAIL",path)','''    landed=position(fh)
    print("SDK_LAND",landed,"FINAL_CELL",state)
    if landed is None or len(landed)!=3 or not abs(landed[2])<=3:
        raise RuntimeError("Touchdown feedback missing or too high")
    print("LAND_CHECK OK")
    print("SUMMARY",LABEL,"SEED",SEED,"STATUS",status,"STEPS",len(path)-1)
    print("TRAIL","-".join(str(i) for i in path))
    print("COST",int(sum(COST[k] for k in path[1:])))
    if LABEL=="ADAPTIVE":print("SLIP_EST",round(observer.estimate(),5))''')
    source=source.replace('state=0\ntry:', 'state=0\nstatus="not_started"\ntry:')
    src_name=key+('_custom' if custom else '')+'.py'
    (RUN/src_name).write_text(source,encoding='utf8')
    class SceneDouble(SDKDouble):
        def __init__(self):
            super().__init__()
            self.p=(*home,0.)
    with patch.dict(sys.modules,{'ph0apy':types.SimpleNamespace(FH0A=SceneDouble)}),contextlib.redirect_stdout(io.StringIO()) as stream:
        ns={}
        exec(compile(source,src_name,'exec'),ns)
    assert ns['state'] in (15,63) and ns['status']=='goal' and SDKDouble.last.p[-1]==0
    goal=tuple(x+(ns['WIDTH']-1)*spacing for x in home)
    assert SDKDouble.last.p==(*goal,0.) and 'LAND_CHECK OK' in stream.getvalue()
    return dict(file=src_name,seed=seed,cell_cm=spacing,start_cm=home,goal_cm=goal,logical_path=ns['path'],slip=ns['SLIP'],
                offline_summary=stream.getvalue().split('SUMMARY')[-1].strip())

if __name__=='__main__':
    records=[build(job,custom) for custom in (False,True) for job in JOBS]
    (RUN/'offline_expectations.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    for r in records:print(r['file'],r['offline_summary'])
