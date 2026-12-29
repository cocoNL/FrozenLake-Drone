"""Checks for kernel parity, policy artifacts and flight-command invariants."""
import contextlib
import io
import json
from pathlib import Path
import sys
import types
import numpy as np
from lake import Lake, evaluate_exact, evaluate_mc
from demo import load_policy, run_episode, SimulatedDrone

ROOT=Path(__file__).resolve().parent


class RecordingDrone(SimulatedDrone):
    def __init__(self):self.commands=[]
    def takeoff(self):self.commands.append('takeoff')
    def move(self,action):self.commands.append(action)
    def land(self):self.commands.append('land')


class FaultDrone(RecordingDrone):
    def move(self,action):raise RuntimeError('injected failure')


def main():
    for mode in ('deterministic','stochastic'):
        for size in ('4x4','8x8'):
            Lake(map_name=size,mode=mode).gym_check()
    print('PASS Gymnasium transition/reward parity: 4x4/8x8, two modes')
    for mode in ('deterministic','stochastic','guarded'):
        lake=Lake(mode=mode)
        np.testing.assert_allclose(lake.p.sum(axis=2),1.)
        policy,_=load_policy(mode)
        exact=evaluate_exact(lake,policy);mc=evaluate_mc(lake,policy,94731,20000)
        assert abs(exact['success']-mc['success'])<.02
        assert abs(exact['success']+exact['hole']+exact['timeout']-1)<1e-10
        for seed in range(100):
            drone=RecordingDrone();rows=run_episode(lake,policy,seed,drone,lambda r:None)
            assert drone.commands[0]=='takeoff' and drone.commands[-1]=='land'
            assert all(0<=r['state']<lake.n for r in rows)
            expected_moves=[]
            for previous,current in zip(rows,rows[1:]):
                assert not lake.terminal[previous['state']]
                assert lake.neighbor(previous['state'],current['actual'])==current['state']
                if previous['state']!=current['state']:
                    expected_moves.append(current['actual'])
                if mode=='guarded':assert previous['state']!=current['state']
            assert drone.commands[1:-1]==expected_moves
        print('PASS',mode,'100 mock flight episodes, exact/MC agreement',exact['success'],mc['success'])
    fault=FaultDrone()
    try:
        run_episode(Lake(mode='deterministic'),load_policy('deterministic')[0],0,fault,lambda _:None)
        raise AssertionError('fault not propagated')
    except RuntimeError:
        assert fault.commands[-1]=='land'
    print('PASS injected move error triggers landing')
    # Exercise the exported script through an SDK double as it would run inside the
    # course simulator. No command reaches the actual platform or serial port.
    class MockSDK:
        calls=[]
        def __init__(self):self.calls.clear()
        def __getattr__(self,name):
            def call(*args):
                self.calls.append((name,args))
                return ('0','0','80') if name=='get_position' else True
            return call
    sys.modules['uav']=types.SimpleNamespace(UAV=MockSDK)
    sys.modules['ph0apy']=types.SimpleNamespace(FH0A=MockSDK)
    source=(ROOT/'平台内置飞行程序.py').read_text(encoding='utf8')
    for target in ('simulation','hardware'):
        for mode in ('deterministic','guarded'):
            script=source.replace('TARGET = "dry"',f'TARGET = "{target}"').replace('MODE = "deterministic"',f'MODE = "{mode}"').replace('CELL_CM = 0','CELL_CM = 40')
            with contextlib.redirect_stdout(io.StringIO()) as log:
                exec(compile(script,'mock_platform.py','exec'),{})
            assert any(name=='takeoff' for name,_ in MockSDK.calls)
            assert any(name=='land' for name,_ in MockSDK.calls)
            assert 'Goal 15' in log.getvalue() and 'Trail:' in log.getvalue()
            if mode=='deterministic':assert 'goal' in log.getvalue()
    print('PASS platform script (simulation/hardware x deterministic/guarded) with SDK mock')
    for name in ('tabular','deep'):
        results=json.loads((ROOT/'results'/f'{name}.json').read_text(encoding='utf8'))
        for scenario,methods in results.items():
            for method,runs in methods.items():
                if not isinstance(runs,list) or 'seed' not in runs[0]:continue
                assert len(runs)==5,(name,scenario,method,len(runs))
                assert len({r['seed'] for r in runs})==5
                for run in runs:
                    assert len(run['history'])==20 and run['test']['episodes']==10000
                    assert np.isfinite(run['q']).all()
                    assert np.array_equal(np.argmax(run['q'],axis=1),run['policy'])
                    assert abs(sum(run['test'][k] for k in ('success','hole','timeout'))-1)<1e-12
                    assert abs(run['test']['success']-run['exact']['success'])<.025
    print('PASS artifact integrity: all 5 seeds, 20 checkpoints and 10,000 independent tests per run')


if __name__=='__main__':main()
