"""Local-only flight console. Default: simulated FH0C transport. No real I/O on import."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import threading
import time
import numpy as np

from budget import ROOT, best
from advanced import challenge
from lake import Lake
from frozenlake_drone.core import (ActionStatus, ArenaConfig, BodyDirection, BoundaryPolicy,
    CommandResult, EpisodeOutcome, ExecutionMode, GridMap, MapAction, TransitionKernel)
from frozenlake_drone.drone import FakeSerialTransport, FH0CSerialDroneController
from frozenlake_drone.mission import MissionRunner
from frozenlake_drone.rl import TabularPolicy, load_model_bundle

EXAMPLE = ROOT/'field_config.example.json'
MODES = ('deterministic','guarded','stochastic','weighted','wind8')
SOURCES = ('q','ddqn','team','adaptive')
OK = ActionStatus.SUCCESS


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def settings(path=EXAMPLE, offline=True):
    raw=read_json(path)
    arena=ArenaConfig.from_dict(raw)
    if offline:
        arena.serial.port='MEMORY'
        arena.step_settle_sec=0.003
        arena.command_ack_timeout_sec=.32
        arena.motion_timeout_sec=.48
        arena.serial.resend_interval_sec=.035
    return arena,raw


def check_field(arena,raw,port,mode,task):
    if raw.get('calibrated') is not True or not port or arena.serial.port!=port:
        raise ValueError('未完成现场标定，或所选串口与标定值不一致')
    if mode=='stochastic' or mode=='wind8':
        raise ValueError('标准触界与 8×8 风场仅用于离线实验，真机请选择 4×4 确定性、加权或 guarded')
    if task=='mission' and raw.get('xy_calibrated') is not True:
        raise ValueError('完整任务需要先实测确认光流坐标轴及单位')
    axes=np.array([raw['body_right_xy'],raw['body_forward_xy']],dtype=float)
    if axes.shape!=(2,2) or not np.allclose(axes@axes.T,np.eye(2),atol=.01):
        raise ValueError('机体右方和前方在遥测平面上的单位向量必须正交')
    if not (0 < raw['xy_tolerance_cm'] < arena.cell_size_cm/2 and
            0 < raw['height_tolerance_cm'] < arena.takeoff_height_cm-arena.ground_altitude_max_cm and
            1<=raw['max_steps']<=100 and 0<raw['max_air_seconds']<=300 and
            0<arena.command_ack_timeout_sec<=10 and 0<arena.step_settle_sec<=10 and
            0<arena.motion_timeout_sec<=20 and 0<arena.serial.telemetry_stale_sec<=1 and
            0<arena.serial.resend_interval_sec<=1 and 0<arena.min_battery_voltage_v<=5):
        raise ValueError('请核对现场容差、时限和电量参数')
    if arena.apriltag.enabled:
        tags=raw.get('tag_map',{})
        if (not tags or not arena.apriltag.pause_on_mismatch or
                any(len(p)!=2 or any(type(v)!=int or not 0<=v<4 for v in p) for p in tags.values())):
            raise ValueError('启用视觉时必须填写地垫标签映射并开启失配保护')


class CheckedFH0C(FH0CSerialDroneController):
    """Use fresh telemetry to veto unsafe estimated grid updates. Never auto-correct by moving."""
    def __init__(self,arena,raw,stop,transport=None,real=False,calibration=False):
        if real == (transport is not None):
            raise ValueError('串口与离线传输类型不匹配')
        super().__init__(arena,transport=transport,allow_real_serial=real)
        self.cfg=raw
        self.stop_flag=stop
        self.deadline=math.inf
        self.calibration=calibration
        self.real=real
        self.target=None
        self.evidence=[]
        self.land_result=None
        self.start_requested=False

    @property
    def backend_name(self):
        return 'fh0c_real' if self.real else 'fh0c_memory'

    def fault(self):
        if self.stop_flag.is_set(): return '飞手请求停止'
        if time.monotonic()>=self.deadline: return '达到任务时间上限'
        sample=self.get_telemetry()
        if not sample or not sample.connected or sample.stale: return '遥测断流'
        if sample.battery_v<self.arena.min_battery_voltage_v: return '电压低于设定值'
        return ''

    def _sleep_interruptible(self,duration_sec):
        end=time.monotonic()+duration_sec
        while True:
            reason=self.fault()
            if reason:return ActionStatus.ABORTED,reason
            if time.monotonic()>=end:return OK,'ok'
            time.sleep(max(.002,min(.02,end-time.monotonic())))

    def _await_ack(self,order_count,timeout_sec,sent_after):
        # Unlike normal commands, landing has its own loop independent of the stop flag.
        end=self._clock()+timeout_sec
        while self._clock()<end:
            reason=self.fault()
            if reason:return ActionStatus.ABORTED,False,reason
            sample=self.get_telemetry()
            if sample and sample.timestamp>=sent_after and sample.order_count==order_count:
                return OK,True,'已收到新帧回执'
            time.sleep(.01)
        return ActionStatus.TIMEOUT,False,'等待回执超时'

    def preflight_check(self):
        result=super().preflight_check()
        if result.status!=OK:return result
        sample=self.get_telemetry()
        last=sample.timestamp
        count=1
        end=time.monotonic()+self.arena.motion_timeout_sec
        while time.monotonic()<end:
            reason=self.fault()
            if reason:return CommandResult(status=ActionStatus.FAILED,message=reason)
            sample=self.get_telemetry()
            if sample.timestamp>last:
                last=sample.timestamp
                if not 0<=sample.altitude_cm<=self.arena.ground_altitude_max_cm:
                    return CommandResult(status=ActionStatus.FAILED,message='地面高度波动异常')
                count+=1
                if count>=5:
                    self._builder.sync_from_telemetry(sample.order_count)
                    return result
            time.sleep(.005)
        return CommandResult(status=ActionStatus.FAILED,message='地面连续遥测不足')

    def check_arrival(self,result,stage):
        if result.status!=OK:return result
        deadline=time.monotonic()+self.arena.motion_timeout_sec
        now=time.monotonic()
        good=0
        reason=''
        error=None
        while time.monotonic()<deadline:
            reason=self.fault()
            if reason:break
            sample=self.get_telemetry()
            if sample.timestamp>now:
                now=sample.timestamp
                error=float(np.linalg.norm(np.array(sample.loc_cm[:2])-self.target))
                height_ok=abs(sample.altitude_cm-self.arena.takeoff_height_cm)<=self.cfg['height_tolerance_cm']
                good=good+1 if height_ok and (self.calibration or error<=self.cfg['xy_tolerance_cm']) else 0
                if good>=3:break
            time.sleep(.005)
        self.evidence.append(dict(stage=stage,target_xy=self.target.tolist(),error_cm=error,
            accepted=good>=3,sample=self._telemetry_dict(),xy_checked=not self.calibration))
        if good<3:
            return replace(result,status=ActionStatus.TIMEOUT,position_uncertain=True,
                telemetry=self._telemetry_dict(),message=reason or '收到回执但未确认到位，停止移动')
        return replace(result,telemetry=self._telemetry_dict(),
            message='高度已核对，单格标定需目测' if self.calibration else f'连续三帧通过位置门限，平面误差 {error:.1f} cm')

    def takeoff(self,height_cm=None):
        reason=self.fault()
        if reason:return CommandResult(status=ActionStatus.FAILED,message=reason)
        self.start_requested=True
        self.deadline=time.monotonic()+self.cfg['max_air_seconds']
        result=super().takeoff(height_cm)
        if result.status!=OK:return result
        if self.fault():
            return replace(result,status=ActionStatus.FAILED,position_uncertain=True,message=self.fault())
        # FH0C may reset local XY at takeoff. The stable takeoff cell defines the origin.
        self.target=np.array(self.get_telemetry().loc_cm[:2],dtype=float)
        return self.check_arrival(result,'takeoff')

    def move(self,direction,distance_cm=None):
        reason=self.fault()
        if reason:return CommandResult(status=ActionStatus.ABORTED,message=reason,position_uncertain=True)
        right,forward=np.asarray([self.cfg['body_right_xy'],self.cfg['body_forward_xy']],dtype=float)
        delta={BodyDirection.FORWARD:forward,BodyDirection.BACK:-forward,
               BodyDirection.RIGHT:right,BodyDirection.LEFT:-right}[direction]
        self.target+=delta*(distance_cm or self.arena.cell_size_cm)
        return self.check_arrival(super().move(direction,distance_cm),direction.value)

    def land(self):
        if not self.start_requested:
            return CommandResult(status=OK,message='未请求起飞')
        self.land_result=super().land()
        return self.land_result


class SharedKernel(TransitionKernel):
    """Keep candidate order and random stream identical to the single-file Pyodide SDK."""
    def __init__(self,grid,mode,bp,lake,seed):
        super().__init__(grid,mode,bp)
        self.lake=lake
        self.stream=random.Random(seed)

    def transition_distribution(self,state,intended_action):
        a=MapAction(intended_action)
        if self.lake.terminal[state]:return super().transition_distribution(state,a)
        return [(p,replace(self._compute_step_result(state,a,MapAction(b)),
                           reward=float(self.lake.reward[state,a,n])))
                for b,n,p in self.lake.outcomes(state,a)]

    def sample_transition(self,state,intended_action,rng):
        options=self.transition_distribution(state,intended_action)
        u=self.stream.random() if self.mode.is_slippery else 0.
        for p,outcome in options:
            u-=p
            if u<=0:return outcome
        return options[-1][1]


class AdaptiveTable(TabularPolicy):
    def __init__(self,lake):
        from wind_observer import WindObserver
        self.observer=WindObserver(lake.tiles,lake.cost.tolist(),lake.horizon)
        super().__init__(np.zeros((64,4)),'adaptive')
        self.refresh()

    def refresh(self):
        for s in range(64):
            self.q_table[s]=self.observer.values(s)

    def select_action(self,state,rng=None,epsilon=0.):
        return MapAction(self.observer.act(state))


def select(mode,source):
    if source=='adaptive':
        if mode!='wind8':raise ValueError('风况自适应模型对应 8×8 联合风场')
        lake=challenge(slip=.5)
        return lake,AdaptiveTable(lake)
    if mode=='wind8':
        if source!='q':raise ValueError('8×8 联合风场请选择 q')
        data=read_json(ROOT/'results'/'advanced'/'advanced.json')
        run=max(data['methods']['Weighted Q'],key=lambda r:r['validation_score'])
        lake=challenge()
    elif mode=='weighted':
        if source!='q':raise ValueError('加权演示请选择 q')
        run=best('weighted')
        lake=Lake(mode='deterministic',weighted=True)
    else:
        lake=Lake(mode=mode)
        if source=='team':
            suffix={'deterministic':'det','stochastic':'stoch','guarded':'stoch_resample'}[mode]
            bundle=load_model_bundle('qlearning_4x4_'+suffix)
            bundle.validate_compatibility(GridMap.load('4x4_standard'),
                ExecutionMode.DETERMINISTIC if mode=='deterministic' else ExecutionMode.STOCHASTIC,
                BoundaryPolicy.RESAMPLE_IN_BOUNDS if mode=='guarded' else BoundaryPolicy.STAY_IN_PLACE)
            return lake,bundle.policy
        run=best(mode,'Double DQN' if source=='ddqn' else 'Q-learning')
    policy=TabularPolicy(np.asarray(run['q']),algorithm=source)
    assert policy.greedy_action_map()==run['policy']
    return lake,policy


def execute(mode='deterministic',source='q',seed=0,*,cfg=EXAMPLE,transport=None,real=False,
            port=None,task='mission',event=None,stop=None,pace=0.,confirmed=False):
    stop=stop or threading.Event()
    arena,raw=settings(cfg,offline=not real)
    if real:
        if not confirmed or transport is not None:raise PermissionError('需要现场确认')
        check_field(arena,raw,port,mode,task)
    elif transport is None:
        transport=FakeSerialTransport(telemetry_interval_sec=.005)
    lake,policy=select(mode,source)
    horizon=min(lake.horizon,int(raw['max_steps'])) if real else lake.horizon
    if task!='mission':
        if mode!='deterministic':raise ValueError('地面标定使用确定性模式')
        if task in ('forward','right') and arena.heading_preset!='course_pdf_pilot_view':
            raise ValueError('单格标定按课程默认方位执行，请先核对机头')
        horizon=1
        q=np.zeros((16,4))
        q[:,1 if task=='forward' else 2]=1
        policy=TabularPolicy(q,'calibration')
    grid=GridMap(name=mode,grid=list(lake.grid),
                 cell_weights=lake.cost.reshape(lake.width,-1).tolist(),
                 tag_map={int(k):tuple(v) for k,v in raw.get('tag_map',{}).items()})
    ex=ExecutionMode.DETERMINISTIC if lake.mode=='deterministic' else ExecutionMode.STOCHASTIC
    bp=BoundaryPolicy.RESAMPLE_IN_BOUNDS if lake.mode=='guarded' else BoundaryPolicy.STAY_IN_PLACE
    ctrl=CheckedFH0C(arena,raw,stop,transport,real,task!='mission')
    snapshots=[]
    def record(kind,s):
        datum={k:s[k] for k in ('current_state','outcome','step_count','position_uncertain','telemetry',
                                 'trajectory','last_step','notes','position_source_label','paused_reason')}
        datum.update(event=kind,utc=datetime.now(timezone.utc).isoformat(),backend=ctrl.backend_name,
                     mode=mode,seed=seed,source=source,grid=grid.grid,weights=grid.cell_weights,limit=horizon)
        if ctrl.land_result:datum['landing']=ctrl.land_result.to_dict()
        if isinstance(policy,AdaptiveTable):
            last=s['last_step']
            if kind in ('step','finished') and last and last['action_status'] in ('success','held_in_place'):
                policy.observer.update(last['prev_state'],last['intended_action'],last['next_state'])
                policy.refresh()
            datum['estimated_slip']=policy.observer.estimate()
        snapshots.append(datum)
        if event:event(datum)
    runner=MissionRunner(grid,policy,ctrl,arena,ex,bp,max_steps=horizon,seed=seed,
                         model_id=source+'_'+mode,on_event=record)
    runner.kernel=SharedKernel(grid,ex,bp,lake,seed)
    try:
        start=runner.start()
        if start.status==OK:
            if task=='hover':runner.abort_and_land('原地起降标定结束')
            while runner.outcome==EpisodeOutcome.RUNNING:
                if stop.wait(pace) or ctrl.fault():
                    runner.abort_and_land(ctrl.fault() or '停止请求')
                    break
                runner.step_once()
            if runner.outcome==EpisodeOutcome.PAUSED:
                runner.abort_and_land(runner.paused_reason or '保护暂停后请求降落')
    finally:
        if runner.connected:
            if runner.in_air:runner.abort_and_land('异常退出')
            else:ctrl.disconnect()
        elif ctrl._connected:ctrl.disconnect()
    result=runner.build_episode_record().to_dict()
    result.update(task=task,events=snapshots,checks=ctrl.evidence,
                  landing=ctrl.land_result.to_dict() if ctrl.land_result else None,
                  field=dict(cell_cm=arena.cell_size_cm,height_cm=arena.takeoff_height_cm,
                             heading=arena.heading_preset,max_steps=horizon))
    return result


def probe(port,transport=None):
    """No command builder calls. Check the link with read-only telemetry before any flight."""
    arena=ArenaConfig.load()
    ctrl=FH0CSerialDroneController(arena,port=port,transport=transport,allow_real_serial=transport is None)
    rows=[]
    try:
        ctrl.connect()
        pre=ctrl.preflight_check()
        end=time.monotonic()+3
        while time.monotonic()<end:
            s=ctrl.get_telemetry()
            if s and (not rows or s.timestamp!=rows[-1].timestamp):
                rows.append(s)
            time.sleep(.01)
        good=(pre.status==OK and len(rows)>=5 and not ctrl.get_telemetry().stale and
              all(s.connected and not s.stale and s.battery_v>=arena.min_battery_voltage_v and
                  0<=s.altitude_cm<=arena.ground_altitude_max_cm for s in rows) and
              max(b.timestamp-a.timestamp for a,b in zip(rows,rows[1:]))<=arena.serial.telemetry_stale_sec)
        return dict(backend='probe_memory' if transport else 'probe_real',passed=bool(good),message=pre.message,
                    samples=[s.to_dict() for s in rows],parser=ctrl.parser.get_stats())
    finally:
        ctrl.disconnect()


def save(result):
    dest=ROOT/'field_logs'
    dest.mkdir(exist_ok=True)
    name=result['backend']+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json'
    (dest/name).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(dest/name)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--backend',choices=('memory','probe','real','ports'),default='memory')
    p.add_argument('--task',choices=('mission','hover','forward','right'),default='mission')
    p.add_argument('--mode',choices=MODES,default='deterministic')
    p.add_argument('--source',choices=SOURCES,default='q')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--config',type=Path)
    p.add_argument('--port')
    p.add_argument('--confirm-real-flight',action='store_true')
    p.add_argument('--headless',action='store_true')
    args=p.parse_args()
    if args.backend!='memory':
        from serial.tools.list_ports import comports
        ports=[v.device for v in comports()]
        if args.backend=='ports':
            print(ports or '没有可用串口')
            return
        if args.port not in ports:p.error('需要显式指定已连接设备的实际串口')
        if args.backend=='probe':
            result=probe(args.port)
            save(result)
            print(result['message'],'三秒观测通过' if result['passed'] else '观测未通过，禁止起飞')
            if not result['passed']:raise SystemExit(2)
            return
        if not args.confirm_real_flight or not args.config or args.headless:
            p.error('真机要求现场配置、实时地图和 --confirm-real-flight')
        arena,raw=settings(args.config,False)
        check_field(arena,raw,args.port,args.mode,args.task)
        print(args.port,args.mode,args.source,args.task,arena.to_dict())
        if input('飞手核实场地、起点、机头、遥控器与参数，就绪后输入 FLY 确认本次起飞 > ')!='FLY':
            return
    opts=dict(mode=args.mode,source=args.source,seed=args.seed,cfg=args.config or EXAMPLE,
              port=args.port,task=args.task,real=args.backend=='real',confirmed=args.confirm_real_flight)
    if args.headless:
        result=execute(**opts)
        print(result['backend'],result['outcome'],result['trajectory'])
        save(result)
    else:
        from station import live
        live(execute,save,opts)


if __name__=='__main__':main()
