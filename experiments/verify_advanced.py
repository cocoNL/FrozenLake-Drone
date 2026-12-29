"""Verify native-script contracts, advanced metrics and video evidence artifacts."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import types
import numpy as np
from advanced import challenge
from lake import evaluate_exact

ROOT=Path(__file__).resolve().parent


class SDKDouble:
    last=None
    def __init__(self):
        self.p=(20.,50.,0.);self.commands=[];SDKDouble.last=self
    def add_uav(self,port):self.commands.append(('open',port))
    def mode(self,port,mode):return True
    def sleep(self,seconds):pass
    def get_position(self,port):return tuple(str(x) for x in self.p)
    def takeoff(self,port,height):self.p=(self.p[0],self.p[1],float(height));return True
    def speed(self,port,speed):return True
    def goto(self,port,x,y,h):self.p=(float(x),float(y),float(h));self.commands.append(('goto',x,y,h));return True
    def land(self,port):self.p=(self.p[0],self.p[1],0.);self.commands.append(('land',));return True


def main():
    data=json.loads((ROOT/'results'/'advanced'/'advanced.json').read_text())
    lake=challenge();assert len(lake.tiles)==64
    for name,runs in data['methods'].items():
        for run in runs:
            assert len(run['policy'])==64
            m=evaluate_exact(lake,run['policy'])
            assert abs(m['success']-run['exact']['success'])<1e-10
            assert abs(m['success']-run['test']['success'])<.025
        if 'seed' in runs[0]:assert len(runs)==5
    print('PASS advanced 8x8 policies: exact probabilities and independent MC agreement')
    for scene in sorted((ROOT/'platform').glob('*.json')):
        obj=json.loads(scene.read_text(encoding='utf8'));cells=len(obj['tags'])
        assert cells in (16,64) and len(obj['airplanes'])==1
        assert len({(t['x'],t['y']) for t in obj['tags']})==cells
        assert all(0<t['x']<6 and 0<t['y']<6 for t in obj['tags'])
    print('PASS platform custom-scene JSON structure and coordinate bounds (import still needs platform UI)')
    sys.modules['ph0apy']=types.SimpleNamespace(FH0A=SDKDouble)
    for script in sorted((ROOT/'platform').glob('*SDK_*.py')):
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            exec(compile(script.read_text(encoding='utf8'),str(script),'exec'),{})
        assert SDKDouble.last.commands[-1]==('land',)
        assert SDKDouble.last.p[-1]==0.
        assert 'SDK_TAKEOFF' in stream.getvalue() and 'FINAL_CELL' in stream.getvalue()
        print('PASS native SDK command contract with mock:',script.name)
    exploration=json.loads((ROOT/'results'/'videos'/'exploration_trace.json').read_text())
    assert len(exploration['all_successes'])==3000 and len(exploration['episodes'])==8
    for episode in exploration['episodes']:
        rows=episode['rows'];assert rows[-1]['status'] in ('goal','hole','timeout')
        assert all(r['step']==i for i,r in enumerate(rows))
        assert rows[-1]['status']=='goal' if exploration['all_successes'][episode['episode']-1] else rows[-1]['status']!='goal'
    print('PASS full trace records correspond to eight real sampled training episodes')
    with (ROOT/'results'/'platform_sdk'/'deterministic_telemetry.csv').open(encoding='utf8') as f:
        telemetry=list(csv.DictReader(f))
    assert [int(row['state']) for row in telemetry[:-1]]==[0,1,2,6,10,14,15]
    assert all(abs(float(row['reported_'+axis+'_cm'])-float(row['target_'+axis+'_cm']))<=6 for row in telemetry for axis in ('x','y','h'))
    print('PASS transcribed native simulator telemetry: 6 confirmed waypoints and final landing')


if __name__=='__main__':main()
