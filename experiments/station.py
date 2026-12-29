"""Local Tk display for the paired FH0C link and faithful event-log replay."""
import argparse
import json
import queue
import threading
import time
from pathlib import Path
from PIL import Image,ImageDraw
from render_flights import Video, draw_drone, txt, WHITE, MUTED, TEAL, GOLD, RED, BG, PANEL, SIZE, VIDEOS

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'integration'
LABEL={'deterministic':'确定性冰湖','guarded':'边界保护随机冰湖','weighted':'加权冰湖',
       'wind8':'加权风场 8×8','stochastic':'标准随机冰湖'}
STATUS={'goal':'到达目标','running':'飞行中','hole':'落入冰洞','timeout':'步数用尽','paused':'暂停核对','aborted':'中止任务'}
DIRECTIONS=['左','前','右','后']


def panel(s,title=''):
    image=Image.new('RGB',SIZE,BG)
    d=ImageDraw.Draw(image)
    grid=s['grid']
    n=len(grid)
    side=512//n
    origin=(88,139)
    def center(r,c):
        return origin[0]+c*side+side//2,origin[1]+(n-1-r)*side+side//2
    physical=s['backend']=='fh0c_real'
    txt(d,(48,28),title or LABEL[s['mode']],33)
    txt(d,(49,81),f"飞手视角    /    左下为起点    /    行号向前递增    /    {s['source'].upper()}    /    种子 {s['seed']}",18,MUTED)
    pill='实机串口  ·  本机记录' if physical else '离线串口仿真  ·  无实机'
    d.rounded_rectangle((936,31,1230,84),24,fill='#31435c')
    txt(d,(1083,56),pill,21,GOLD if physical else TEAL,'mm')
    d.rounded_rectangle((42,115,645,692),18,fill=PANEL)
    d.rounded_rectangle((668,115,1237,692),18,fill=PANEL)
    for r,row in enumerate(grid):
        for c,typ in enumerate(row):
            x,y=center(r,c)
            a,b=x-side//2,y-side//2
            w=s['weights'][r][c]
            color={'S':'#91e4dc','H':'#f0969c','G':'#8de5b1','F':'#ddebf5'}[typ]
            if w>1:color='#f8cb7d' if w>=5 else '#f4e1b2'
            d.rounded_rectangle((a+3,b+3,a+side-3,b+side-3),7,fill=color)
            txt(d,(a+10,b+7),f'{r*n+c:02d}',15 if n==8 else 19,'#244459')
            if typ!='F':txt(d,(a+side-11,b+7),typ,16 if n==8 else 20,'#193c53','ra')
            if w>1:txt(d,(x,b+side-7),f'×{w:g}',14 if n==8 else 17,'#754830','ms')
    path=[center(r,c) for r,c in s['trajectory']]
    if len(path)>1:d.line(path,fill='#3273b7',width=6,joint='curve')
    for x,y in path[:-1]:d.ellipse((x-5,y-5,x+5,y+5),fill='#1d5699')
    x,y=path[-1]
    draw_drone(d,x,y,12 if n==8 else 19)
    txt(d,(344,671),'红色 H 为洞    ·    绿色 G 为目标    ·    黄色为高代价格',16,MUTED,'mm')
    last=s['last_step'] or {}
    step=s['step_count']
    landing=s.get('landing',{})
    uncertainty=s['position_uncertain'] or landing.get('status','success')!='success'
    tone=RED if uncertainty or s['outcome'] in ('aborted','hole') else TEAL
    txt(d,(704,143),STATUS[s['outcome']],30,tone)
    txt(d,(1206,151),f"第 {step} / {s['limit']} 步",21,WHITE,'ra')
    txt(d,(704,204),f"格号   S{s['current_state']:02d}       目标   G{n*n-1:02d}",29)
    note='位置待核对，停止自主移动' if uncertainty else '格号来自运动指令，遥测用于核对'
    if not uncertainty and 'estimated_slip' in s:
        note=f"侧滑概率估计 {s['estimated_slip']:.1%}      仿真设定 50%"
    txt(d,(705,254),note,18,tone if uncertainty else MUTED)
    d.line((704,297,1203,297),fill='#34516b',width=2)
    if last:
        planned=DIRECTIONS[last['intended_action']]
        actual='悬停' if last['boundary_blocked'] else DIRECTIONS[last['executed_action']]
        txt(d,(704,317),f'策略意图   {planned}        执行动作   {actual}',23)
        ack='无需发送' if last['boundary_blocked'] else '收到' if last['ack_received'] else '未收到'
        txt(d,(704,368),f"方向字节   {last['protocol_dir'] or '—'}        序号   {last['order_count'] or '—'}        ACK   "+ack,18,MUTED)
    else:txt(d,(704,325),'检查链路与起飞状态',23)
    tele=s.get('telemetry') or {}
    if tele:
        x,y,z=tele['loc_cm']
        txt(d,(704,420),f'X  {x:.0f}       Y  {y:.0f}       Z  {z:.0f}   cm',25)
        txt(d,(705,465),f"回传电压 {tele['battery_v']:.2f} V      基础帧 {tele['raw_extra']['parser_stats']['base_frames']}",18,MUTED)
    d.line((704,507,1203,507),fill='#34516b',width=2)
    tail=' → '.join(str(r*n+c) for r,c in s['trajectory'][-9:])
    txt(d,(704,526),'最近轨迹',17,MUTED)
    txt(d,(704,558),tail,18)
    if landing:msg='降落回执和连续三帧地面高度已确认' if landing['status']=='success' else '降落未确认，请飞手立即接管'
    elif s.get('paused_reason'):msg='已停止后续平移，准备请求降落'
    elif s['outcome']=='aborted':msg=s['notes']
    else:msg=last.get('command_message','起飞位置已核对')
    if s.get('paused_reason') or s['outcome']=='aborted':
        reason=(s.get('paused_reason') or s['notes'] or '').split(' | ')[0]
        if last.get('action_status') in ('timeout','failed','aborted'):reason=last['command_message']
        if 'AprilTag' in reason:reason='AprilTag 识别结果与推算位置不一致'
        if reason:txt(d,(704,598),reason if len(reason)<=26 else reason[:24]+'…',17,RED)
    txt(d,(704,639),msg if len(msg)<=25 else msg[:24]+'…',18,tone)
    return image


def live(execute,save,opts,autoclose=False):
    import tkinter as tk
    from PIL import ImageTk
    window=tk.Tk()
    window.title('冰湖飞行地面站  |  '+('FH0C 现场' if opts['real'] else '离线串口仿真'))
    scale=min(1.,window.winfo_screenwidth()*.95/1280,(window.winfo_screenheight()-170)/720)
    size=tuple(int(scale*x) for x in SIZE)
    view=tk.Label(window,bg=BG)
    view.pack(fill='both',expand=True)
    status=tk.StringVar(value='启动检查中，请等待遥测')
    tk.Label(window,textvariable=status,font=('Microsoft YaHei',11),bg=PANEL,fg=WHITE).pack(fill='x')
    events=queue.Queue()
    stop=threading.Event()
    done=threading.Event()
    def abort(*_):
        if done.is_set():window.destroy()
        else:
            stop.set()
            status.set('停止请求已提交，等待控制器返回。未确认降落时请飞手立即接管。')
    button=tk.Button(window,text='停止移动并请求降落   Esc',command=abort,bg='#963647',fg='white',font=('Microsoft YaHei',12))
    button.pack(fill='x')
    window.bind('<Escape>',abort)
    window.protocol('WM_DELETE_WINDOW',abort)
    def worker():
        try:
            result=execute(**opts,event=events.put,stop=stop,pace=0 if opts['real'] else .32)
            save(result)
            landing=result.get('landing') or {}
            events.put(landing.get('message') or result['notes'] or result['outcome'])
        except Exception as exc:
            events.put('程序异常，请飞手确认设备状态。'+str(exc)[:70])
    def update():
        while not events.empty():
            value=events.get()
            if isinstance(value,str):
                status.set(value)
                done.set()
                button.config(text='关闭')
                if autoclose:window.after(400,window.destroy)
                return
            image=panel(value).resize(size,Image.Resampling.LANCZOS)
            view.photo=ImageTk.PhotoImage(image)
            view.config(image=view.photo)
            status.set(value.get('paused_reason') or (value['last_step'] or {}).get('command_message','正在运行'))
        window.after(50,update)
    window.after(100,lambda:threading.Thread(target=worker,daemon=False).start())
    window.after(25,update)
    window.mainloop()


def replay(files,output):
    video=Video(output)
    try:
        for path in files:
            record=json.loads(path.read_text(encoding='utf8'))
            for i,s in enumerate(record['events']):
                title={'fault_no_motion':'保护测试  /  已回执，未到位','fault_landing_high':'保护测试  /  未确认降落'}.get(path.stem)
                if s['source']=='adaptive':title='在线估计风况  /  8×8 加权避障'
                pic=panel(s,title or LABEL[s['mode']])
                if i==12 and path.stem=='pair_q_guarded_0':pic.save(OUT/'station.png')
                if i==1 and path.stem=='fault_no_motion':pic.save(OUT/'fault.png')
                video.hold(pic,2.3 if s['outcome']!='running' else 1.2 if i==0 else .48)
    finally:video.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--record',type=Path)
    args=parser.parse_args()
    if args.record:
        replay([args.record],args.record.with_suffix('.mp4'))
    else:
        replay([OUT/(name+'.json') for name in ('pair_q_deterministic_0','pair_q_guarded_0',
                'pair_q_weighted_0','pair_q_wind8_0','pair_adaptive_wind8_0','fault_no_motion','fault_landing_high')],
               VIDEOS/'08_FH0C离线全程与故障保护.mp4')
