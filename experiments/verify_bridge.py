"""Offline acceptance tests. No real COM port, even when a device is plugged in."""
import contextlib
import csv
import io
import json
import sys
import threading
import time
import types
from unittest.mock import patch
import numpy as np
import serial

from budget import ROOT, OUT
from flight_bridge import (FakeSerialTransport, CheckedFH0C, ActionStatus, execute, check_field,
                           select, settings, probe, EXAMPLE)
from frozenlake_drone.drone.fh0c_protocol import (CMD_MOVE, CMD_SPECIAL, CMD_TAKEOFF,
                                                 checksum8, TX_FRAME_SIZE)
from frozenlake_drone.ui.server import GCSController
from verify_advanced import SDKDouble

def dump(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')


def sdk(path,seed):
    source=path.read_text(encoding='utf8').replace('SEED=0\n',f'SEED={seed}\n')
    with patch.dict(sys.modules,{'ph0apy':types.SimpleNamespace(FH0A=SDKDouble)}),contextlib.redirect_stdout(io.StringIO()):
        ns={}
        exec(compile(source,str(path),'exec'),ns)
    assert SDKDouble.last.commands[-1]==('land',)
    moves=[cmd[1:] for cmd in SDKDouble.last.commands if cmd[0]=='goto']
    p=ns['path']
    w=ns['WIDTH']
    cell=ns['CELL_CM']
    assert moves==[(20+(s//w)*cell,50+(s%w)*cell,100) for prev,s in zip(p,p[1:]) if s!=prev]
    return p


def pair(mode,source,seed=0):
    script='原场景紧凑SDK_'+mode+'.py' if source=='q' else f'联合SDK_{source}_{mode}.py'
    if mode=='wind8':script='原生SDK_自适应8x8.py' if source=='adaptive' else '原生SDK_加权8x8.py'
    p=sdk(ROOT/'platform'/script,seed)
    tr=FakeSerialTransport(initial_order_count=124,telemetry_interval_sec=.005)
    result=execute(mode,source,seed,transport=tr)
    n=8 if mode=='wind8' else 4
    trajectory=[r*n+c for r,c in result['trajectory']]
    assert trajectory==p,(script,p,trajectory,result['notes'])
    assert result['landing']['status']=='success' and tr.altitude_cm==0 and not tr.is_open
    assert all(len(f)==TX_FRAME_SIZE and f[-1]==checksum8(f[:-1]) for f in tr.sent_frames)
    sent={frame[5]:frame for frame in tr.sent_frames if frame[4]==CMD_MOVE}
    assert len(sent)==sum(s!=u for s,u in zip(p,p[1:]))
    for i,step in enumerate(result['steps']):
        prev,nxt=p[i:i+2]
        if prev==nxt:
            assert step['body_direction']=='hold' and mode=='stochastic'
            continue
        frame=sent[step['order_count']]
        expected_dir={1:4,-1:3,n:1,-n:2}[nxt-prev]
        assert frame[6]==expected_dir==step['protocol_dir']
        assert int.from_bytes(frame[7:9],'little')==result['field']['cell_cm']
        t=result['events'][i+1]['telemetry']
        assert t['loc_cm'][:2]==[(nxt%n)*54,(nxt//n)*54]
    assert all(c['accepted'] for c in result['checks'])
    result['transport_hex']=[f.hex() for f in tr.sent_frames]
    dump(f'pair_{source}_{mode}_{seed}.json',result)
    return dict(mode=mode,source=source,seed=seed,steps=len(p)-1,slips=result['slip_count'],
                moves=len(sent),outcome=result['outcome'],sdk_equal=True,path='-'.join(map(str,p)))


class FaultWire(FakeSerialTransport):
    def __init__(self,fault,**kwargs):
        super().__init__(telemetry_interval_sec=.005,**kwargs)
        self.fault=fault

    def _apply_command_effect_locked(self,cmd,seq,order_payload):
        before=(self.loc_x_cm,self.loc_y_cm,self.altitude_cm)
        super()._apply_command_effect_locked(cmd,seq,order_payload)
        if cmd==CMD_SPECIAL and self.fault=='landing_high':self.altitude_cm=before[2]
        if cmd==CMD_TAKEOFF and self.fault=='no_lift':self.altitude_cm=before[2]
        if cmd==CMD_MOVE:
            if self.fault=='no_motion':self.loc_x_cm,self.loc_y_cm=before[:2]
            if self.fault=='drift':self.loc_y_cm+=18
            if self.fault=='low_in_air':self.battery_v=3.2
            if self.fault=='disconnect':self._is_open=False
            if self.fault=='stale':self.stop_telemetry=True
            if self.fault=='wrong_tag':
                self.vision_detected=True
                self.vision_tag_id=100


def failures():
    cases={'battery':dict(battery_v=3.2),'ground':dict(altitude_cm=-27),'no_base':dict(auto_telemetry=False),
           'takeoff_ack':dict(drop_ack_cmds={CMD_TAKEOFF}),'no_lift':{},'move_ack':dict(drop_ack_cmds={CMD_MOVE}),
           'no_motion':{},'drift':{},'low_in_air':{},'disconnect':{},'stale':{},'wrong_tag':{},
           'landing_high':{},'landing_ack':dict(drop_ack_cmds={CMD_SPECIAL})}
    rows=[]
    for name,kwargs in cases.items():
        tr=FaultWire(name,**kwargs)
        arena,raw=settings()
        if name=='wrong_tag':
            raw['tag_map']={'100':[0,0]}
            arena.apriltag.enabled=True
            arena.apriltag.sample_window_sec=.2
        with patch('flight_bridge.settings',return_value=(arena,raw)):
            result=execute(transport=tr)
        moves=len({f[5] for f in tr.sent_frames if f[4]==CMD_MOVE})
        land=any(f[4]==CMD_SPECIAL for f in tr.sent_frames)
        assert result['outcome']=='aborted' and not tr.is_open,(name,result['outcome'])
        if name in ('battery','ground','no_base'):
            assert not tr.sent_frames
        elif name in ('takeoff_ack','no_lift'):
            assert moves==0 and land
        elif name.startswith('landing'):
            assert moves==6 and result['landing']['status']!='success'
        else:
            assert moves==1 and (land or name=='disconnect')
            if name!='wrong_tag':assert len(result['trajectory'])==1
            else:assert result['steps'][0]['apriltag_matched'] is False
        if name in ('no_motion','drift','no_lift'):assert not result['checks'][-1]['accepted']
        status=(result['landing'] or {}).get('status','not_requested')
        rows.append(dict(fault=name,moves=moves,land_sent=land,landing=status,outcome=result['outcome'],
                         reason=result['notes']))
        if name in ('no_motion','wrong_tag','landing_high','move_ack'):dump('fault_'+name+'.json',result)
        print('protected',name,moves,status)
    return rows


def guard_tests():
    from adaptive_wind import plan,P,challenge
    q=plan([challenge(slip=p) for p in P])
    lake,adaptive=select('wind8','adaptive')
    for i,tables in enumerate(adaptive.observer.q):
        np.testing.assert_allclose(np.asarray(tables[1:]).reshape(150,64,4)[:,~lake.terminal],
                                   q[1:,i][:,~lake.terminal],atol=1e-9)
    print('PASS pure Python and vectorized wind planning tables')
    arena,raw=settings()
    try:check_field(arena,raw,'COM5','guarded','mission')
    except ValueError:pass
    else:raise AssertionError('uncalibrated accepted')
    try:execute(real=True)
    except PermissionError:pass
    else:raise AssertionError('missing confirmation accepted')
    tr=FakeSerialTransport(telemetry_interval_sec=.01)
    test=probe('MEMORY',tr)
    assert test['passed'] and not tr.sent_frames
    print('PASS probe sent zero commands and rejected uncalibrated configuration')
    tr=FakeSerialTransport(telemetry_interval_sec=.005,drop_ack_cmds={CMD_TAKEOFF})
    ctrl=CheckedFH0C(arena,raw,threading.Event(),tr)
    try:
        ctrl.connect()
        assert ctrl.preflight_check().status==ActionStatus.SUCCESS
        assert ctrl.takeoff().status==ActionStatus.TIMEOUT
        n=len(tr.sent_frames)
        time.sleep(.16)
        assert n>0 and len(tr.sent_frames)==n
    finally:ctrl.disconnect()
    print('PASS command retransmission stops on timeout')
    stop=threading.Event()
    res=execute(stop=stop,event=lambda s:stop.set() if s['step_count']==1 else None)
    assert res['outcome']=='aborted' and len(res['steps'])==1 and res['landing']['status']=='success'
    print('PASS operator stop after one confirmed move')
    for task,steps in [('hover',0),('forward',1),('right',1)]:
        res=execute(task=task)
        assert len(res['steps'])==steps and res['landing']['status']=='success'
    print('PASS hover, forward, right calibration routines on memory transport')
    for mode in ('deterministic','guarded'):
        arena,raw=settings()
        raw.update(calibrated=True,xy_calibrated=True)
        arena.serial.port='MEMORY'
        tr=FakeSerialTransport(telemetry_interval_sec=.005)
        # Exercise field mode with a substituted transport factory. Real pyserial remains blocked.
        with patch('flight_bridge.settings',return_value=(arena,raw)), patch.object(CheckedFH0C,'_open_transport',return_value=tr):
            result=execute(mode,real=True,port='MEMORY',confirmed=True,seed=3)
        assert result['outcome']=='goal' and result['landing']['status']=='success'
        print('PASS field entry with monkeypatched in-memory factory only',mode,len(result['steps']))
    ctrl=GCSController(ROOT.parent)
    for source in ('q','ddqn'):
        for mode in ('deterministic','guarded','stochastic'):
            mid=f'fusion_{source}_{mode}'
            state=ctrl.load_mission(dict(model_id=mid,seed=0,strict_compatibility=True,
                mode='deterministic' if mode=='deterministic' else 'stochastic',
                boundary_policy='resample_in_bounds' if mode=='guarded' else 'stay_in_place'))
            assert state['snapshot']['model_id']==mid and not state['compatibility_warnings']
            for _ in range(102):
                state=ctrl.step_once()['snapshot']
                if state['outcome']!='running':break
            assert state['outcome'] in ('goal','hole','timeout')
            print('web',mid,state['outcome'],state['step_count'])


def main():
    with patch.object(serial,'Serial',side_effect=AssertionError('No physical serial I/O in tests')):
        guard_tests()
        pairs=[]
        for source in ('q','team','ddqn'):
            for mode in ('deterministic','guarded'):
                pairs.append(pair(mode,source))
                print(pairs[-1])
        for mode in ('stochastic','weighted','wind8'):
            pairs.append(pair(mode,'q'))
            print(pairs[-1])
        pairs.append(pair('wind8','adaptive'))
        print('adaptive',pairs[-1])
        for seed,expected in [(3,'goal'),(17,'hole'),(39,'timeout')]:
            pairs.append(pair('guarded','q',seed))
            assert pairs[-1]['outcome']==expected
        failure_rows=failures()
        for name,rows in [('paired_routes',pairs),('failures',failure_rows)]:
            with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
                w=csv.DictWriter(f,fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)
        print('PASS',len(pairs),'paired missions and',len(failure_rows),'fault cases')


if __name__=='__main__':main()
