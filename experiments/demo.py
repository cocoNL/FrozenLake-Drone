"""Live FrozenLake display, reproducible dry-run logs, and optional UAV control.

Simulation is the default. Hardware is only opened by --fly and explicit confirmation.
The course's week-13 UAV API is imported lazily; the actual equipment is required.
"""
import argparse
import csv
import json
from pathlib import Path
import queue
import threading
import time
import numpy as np
from lake import Lake, ARROWS

ROOT = Path(__file__).resolve().parent


def load_policy(mode, method='Q-learning', scenario=None):
    scenario = scenario or mode
    filename = 'deep.json' if method in ('DQN','Double DQN') else 'tabular.json'
    data = json.loads((ROOT/'results'/filename).read_text(encoding='utf8'))
    runs = data[scenario][method]
    # Deployment selection uses the held-out validation score, not the test set.
    run = max(runs, key=lambda x:x.get('validation_score',0.))
    return np.array(run['policy']), run.get('seed')


class SimulatedDrone:
    def takeoff(self): pass
    def move(self, action): pass
    def land(self): pass


class CourseDrone:
    """Week-13 uav.UAV adapter. Flight position is command-based odometry."""
    def __init__(self, port, cell_cm, altitude_cm, speed, dwell):
        from uav import UAV
        self.uav = UAV()
        self.port = port if port.startswith('FH0C:') else 'FH0C:'+port
        self.cell_cm, self.altitude_cm, self.speed, self.dwell = cell_cm, altitude_cm, speed, dwell
        self.uav.add_uav(self.port)
        self.uav.sleep(2)

    def _send(self, method, *args):
        result = getattr(self.uav, method)(self.port, *args)
        if result is False:
            raise RuntimeError(f'{method} returned False; position is uncertain')

    def takeoff(self):
        self._send('takeoff',self.altitude_cm)
        self.uav.sleep(5)
        if hasattr(self.uav,'speed'):
            self._send('speed',self.speed)

    def move(self, action):
        self._send(('left','forward','right','back')[action],self.cell_cm)
        self.uav.sleep(max(self.dwell,self.cell_cm/self.speed+1.))

    def land(self):
        self._send('land')
        self.uav.sleep(5)


def run_episode(lake, policy, seed, backend, notify, stop=None):
    rng = np.random.default_rng(seed)
    s = 0
    rows = [dict(step=0,state=0,row=0,col=0,intended='',actual='',reward=0.,status='start')]
    notify(rows[-1])
    try:
        backend.takeoff()
        for t in range(1,lake.horizon+1):
            if stop is not None and stop.is_set():
                break
            a = int(policy[s])
            nxt, reward, done, actual = lake.step(s,a,rng)
            # The physical direction is sampled once. Do not apply a second slip.
            if nxt != s:
                backend.move(actual)
            status = 'goal' if nxt==lake.goal else 'hole' if done else 'timeout' if t==lake.horizon else 'flight'
            s = nxt
            r,c = divmod(s,lake.width)
            rows.append(dict(step=t,state=s,row=r,col=c,intended=a,actual=actual,reward=reward,status=status))
            notify(rows[-1])
            if done:
                break
    finally:
        backend.land()
    return rows


def save_log(rows, path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def gui(args, lake, policy, training_seed):
    import tkinter as tk
    from tkinter import ttk
    root = tk.Tk()
    root.title('FrozenLake | 无人机冰湖飞行演示')
    root.configure(bg='#f4f7fb')
    root.geometry('950x680')
    root.minsize(920,630)
    frame = ttk.Frame(root,padding=18)
    frame.pack(fill='both',expand=True)
    ttk.Label(frame,text='无人机飞越冰湖',font=('Microsoft YaHei UI',22,'bold')).pack(anchor='w')
    ttk.Label(frame,text=f'{args.mode}  /  {args.method}  /  训练种子 {training_seed}  /  '+('实机·指令推算位置' if args.fly else '仿真演示'),font=('Microsoft YaHei UI',11)).pack(anchor='w',pady=(2,15))
    panel=ttk.Frame(frame);panel.pack(fill='both',expand=True)
    canvas=tk.Canvas(panel,width=510,height=510,bg='white',highlightthickness=0)
    canvas.pack(side='left',fill='both',expand=True)
    sidebar=ttk.Frame(panel,padding=(16,0));sidebar.pack(side='right',fill='y')
    current=tk.StringVar(value='当前位置   S0 (0,0)')
    status=tk.StringVar(value='等待启动')
    detail=tk.StringVar(value='步数 0   →  目标 S'+str(lake.goal))
    ttk.Label(sidebar,textvariable=current,font=('Microsoft YaHei UI',16,'bold')).pack(anchor='w',pady=10)
    ttk.Label(sidebar,textvariable=status,font=('Microsoft YaHei UI',12)).pack(anchor='w',pady=5)
    ttk.Label(sidebar,textvariable=detail,font=('Microsoft YaHei UI',11)).pack(anchor='w',pady=5)
    ttk.Label(sidebar,text='蓝色轨迹 · 红色冰洞 · 绿色目标\nP 策略方向   A 实际方向',wraplength=300).pack(anchor='w',pady=8)
    event_log=tk.Listbox(sidebar,width=32,height=15,font=('Consolas',10))
    event_log.pack(fill='both',expand=True,pady=8)
    buttons=ttk.Frame(sidebar);buttons.pack(fill='x')
    events=queue.Queue();stop=threading.Event();running=False;rows=[];path=[]
    colors={'S':'#d7f1f4','F':'#e5eef9','H':'#f6c8cc','G':'#bde8c9'}

    def draw():
        canvas.delete('all')
        size=min(max(canvas.winfo_width(),460),max(canvas.winfo_height(),460))-50
        step=size/lake.width; x0=25; y0=25
        for s,tile in enumerate(lake.tiles):
            r,c=divmod(s,lake.width); x=x0+c*step;y=y0+r*step
            canvas.create_rectangle(x,y,x+step-3,y+step-3,fill=colors[tile],outline='white',width=2)
            canvas.create_text(x+10,y+10,text=f'{s}  {tile}',anchor='nw',fill='#344b65',font=('Consolas',10))
            if tile not in 'HG':
                canvas.create_text(x+step/2,y+step/2,text=ARROWS[policy[s]],fill='#7689a2',font=('Microsoft YaHei UI',23))
        def point(s):
            r,c=divmod(s,lake.width);return x0+(c+.5)*step,y0+(r+.5)*step
        points=[coord for s in path for coord in point(s)]
        if len(points)>2:canvas.create_line(*points,fill='#276bd3',width=4,joinstyle='round')
        cx,cy=point(path[-1] if path else 0)
        canvas.create_oval(cx-13,cy-13,cx+13,cy+13,fill='#174ea6',outline='white',width=3)
        canvas.create_oval(cx-4,cy-4,cx+4,cy+4,fill='white',outline='')

    def work():
        try:
            backend=CourseDrone(args.port,args.cell_cm,args.altitude_cm,args.speed,args.dwell) if args.fly else SimulatedDrone()
            def notify(row):
                events.put(('step',row))
                if not args.fly:stop.wait(args.interval)
            run_episode(lake,policy,args.seed,backend,notify,stop)
            events.put(('done',None))
        except Exception as exc:
            events.put(('error',str(exc)))

    def start():
        nonlocal running
        if running:return
        rows.clear();path.clear();event_log.delete(0,'end');stop.clear();running=True
        start_button.configure(state='disabled');status.set('飞行中');draw()
        threading.Thread(target=work,daemon=False).start()

    def poll():
        nonlocal running
        while not events.empty():
            event,value=events.get()
            if event=='step':
                rows.append(value);path.append(value['state']);draw()
                current.set(f"当前位置  S{value['state']} ({value['row']},{value['col']})")
                detail.set(f"步数 {value['step']}   →   目标 S{lake.goal}")
                if value['step']:
                    event_log.insert('end',f"{value['step']:03d} P:{ARROWS[value['intended']]} A:{ARROWS[value['actual']]}  S{value['state']}")
                    event_log.see('end')
                status.set({'start':'准备起飞','flight':'飞行中','hole':'冰洞 · 本轮结束','goal':'到达目标','timeout':'本轮超时'}[value['status']])
            else:
                running=False;start_button.configure(state='normal')
                if rows:
                    save_log(rows,ROOT/'results'/'flight_logs'/f'{args.mode}_{"hardware" if args.fly else "sim"}_{time.time_ns()}.csv')
                if event=='error':status.set('异常：'+value)
                elif stop.is_set():status.set('已停止并执行降落')
        root.after(70,poll)

    start_button=ttk.Button(buttons,text='开始 / 重试',command=start);start_button.pack(side='left')
    ttk.Button(buttons,text='停止 / 降落',command=stop.set).pack(side='left',padx=8)
    def close():
        if running:
            stop.set();status.set('等待当前动作结束并降落');root.after(300,close)
        else:root.destroy()
    root.protocol('WM_DELETE_WINDOW',close)
    canvas.bind('<Configure>',lambda _:draw());root.after(70,poll);draw();root.mainloop()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['deterministic','stochastic','guarded'],default='deterministic')
    p.add_argument('--method',choices=['Q-learning','Expected SARSA','Dyna-Q','DQN','Double DQN','Value iteration'],default='Q-learning')
    p.add_argument('--seed',type=int,default=8)
    p.add_argument('--headless',action='store_true')
    p.add_argument('--interval',type=float,default=.4)
    p.add_argument('--fly',action='store_true')
    p.add_argument('--port');p.add_argument('--cell-cm',type=int);p.add_argument('--altitude-cm',type=int,default=80)
    p.add_argument('--speed',type=int,default=20);p.add_argument('--dwell',type=float,default=3.)
    args=p.parse_args()
    if args.fly:
        if args.headless or args.mode=='stochastic' or not args.port or not args.cell_cm or args.cell_cm<=0 or args.speed<=0:
            p.error('实机需 GUI、deterministic/guarded、真实串口、实测正数格距和速度')
        if input('确认场地、机头方向、格距、串口、遥控器与监护人员就绪，输入 FLY 启用实机：')!='FLY':return
    lake=Lake(mode=args.mode)
    policy,training_seed=load_policy(args.mode,args.method)
    if args.headless:
        rows=run_episode(lake,policy,args.seed,SimulatedDrone(),lambda r:print(r))
        save_log(rows,ROOT/'results'/'flight_logs'/f'{args.mode}_sim_seed{args.seed}.csv')
    else:gui(args,lake,policy,training_seed)


if __name__=='__main__':main()
