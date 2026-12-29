"""Render full flight paths and genuine sampled training episodes as 720p MP4."""
import csv
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from lake import Lake, ARROWS
from demo import load_policy, run_episode, SimulatedDrone
from advanced import challenge, score, TRAIN_SLIP, GAMMA, COST_PENALTY, HOLE_PENALTY

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'
VIDEOS=RESULTS/'videos'
VIDEOS.mkdir(exist_ok=True)
SIZE=(1280,720)
FPS=20
FONT=Path('C:/Windows/Fonts/msyh.ttc')
if not FONT.exists():FONT=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if not FONT.exists():FONT=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
FONT_CACHE={}
BG='#0e2136';PANEL='#172f47';WHITE='#edf5ff';MUTED='#9eb5cb';TEAL='#48d7c1';RED='#ec8796';GOLD='#efc579'


def font(size):
    if size not in FONT_CACHE:FONT_CACHE[size]=ImageFont.truetype(str(FONT),size)
    return FONT_CACHE[size]


def txt(draw,position,text,size=20,color=WHITE,anchor=None):
    draw.text(position,str(text),font=font(size),fill=color,anchor=anchor)


def trace(lake,policy,seed):
    rows=run_episode(lake,policy,seed,SimulatedDrone(),lambda _:None)
    return rows


def draw_drone(draw,x,y,r=16):
    draw.line((x-r,y-r,x+r,y+r),fill='#203a57',width=5)
    draw.line((x-r,y+r,x+r,y-r),fill='#203a57',width=5)
    for dx,dy in [(-r,-r),(-r,r),(r,-r),(r,r)]:
        draw.ellipse((x+dx-7,y+dy-7,x+dx+7,y+dy+7),fill='#cce7f6',outline='#174e82',width=2)
    draw.ellipse((x-10,y-10,x+10,y+10),fill='#184e91',outline='white',width=3)
    draw.polygon([(x,y-10),(x-5,y-2),(x+5,y-2)],fill='white')


def render(lake,rows,policy,title,subtitle,frame_step,frac,extra=None):
    img=Image.new('RGB',SIZE,BG);d=ImageDraw.Draw(img)
    txt(d,(35,24),title,32);txt(d,(36,72),subtitle,19,MUTED)
    d.rounded_rectangle((30,120,720,687),18,fill=PANEL)
    d.rounded_rectangle((742,120,1250,687),18,fill=PANEL)
    tile_size=min(510//lake.width,510//len(lake.grid));ox=375-tile_size*lake.width/2;oy=145
    def center(s):
        r,c=divmod(int(s),lake.width);return (ox+(c+.5)*tile_size,oy+(r+.5)*tile_size)
    for s,tile in enumerate(lake.tiles):
        r,c=divmod(s,lake.width);x=ox+c*tile_size;y=oy+r*tile_size
        fill={'S':'#b6e6e4','F':'#e3eef9','H':'#e58794','G':'#87d8ad'}[tile]
        if tile=='F' and lake.cost[s]>1:fill='#efc579' if lake.cost[s]>=5 else '#f5e5b4'
        d.rounded_rectangle((x+3,y+3,x+tile_size-3,y+tile_size-3),min(8,tile_size//8),fill=fill)
        txt(d,(x+8,y+6),f'{s:02d} {tile}',13 if lake.width==8 else 18,'#25415c')
        if tile not in 'HG':txt(d,center(s),ARROWS[policy[s]],20 if lake.width==8 else 36,'#7e95aa',anchor='mm')
        if lake.cost[s]>1:txt(d,(x+8,y+tile_size-20),f'w={lake.cost[s]:g}',11 if lake.width==8 else 15,'#765026')
    past=rows[:frame_step+1];points=[center(r['state']) for r in past]
    a=points[-1]
    if frame_step+1<len(rows):
        b=center(rows[frame_step+1]['state']);current=(a[0]+(b[0]-a[0])*frac,a[1]+(b[1]-a[1])*frac)
    else:current=a
    line=points+[current]
    if len(line)>1:d.line(line,fill='#216fd3',width=5,joint='curve')
    draw_drone(d,*current,15 if lake.width==8 else 20)
    row=rows[frame_step];terminal=frame_step==len(rows)-1
    status=row['status'];color=TEAL if status=='goal' else RED if status=='hole' else GOLD if status=='timeout' else WHITE
    txt(d,(770,146),'实时飞行状态',25,TEAL)
    txt(d,(770,190),f"当前位置 S{row['state']:02d}  →  目标 S{lake.goal:02d}",27)
    txt(d,(770,239),f"已执行 {row['step']} 步 / {lake.horizon} 步上限",20,MUTED)
    # Render intended and sampled executed action separately.
    if row['step']:
        txt(d,(770,284),f"策略指令  {ARROWS[int(row['intended'])]}",24)
        txt(d,(1000,284),f"实际动作  {ARROWS[int(row['actual'])]}",24,TEAL)
    cost=sum(lake.cost[r['state']] for r in past[1:])
    txt(d,(770,336),f"累计路径代价   {cost:.1f}",22,GOLD)
    status_cn={'start':'准备起飞','flight':'飞行中','goal':'成功抵达','hole':'进入冰洞 · 终止','timeout':'超时 · 终止'}[status]
    txt(d,(770,380),status_cn,25,color)
    d.rounded_rectangle((770,430,1222,443),6,fill='#334e68')
    fraction=min(1.,row['step']/max(1,len(rows)-1))
    if fraction:d.rounded_rectangle((770,430,770+452*fraction,443),6,fill=TEAL if status!='hole' else RED)
    txt(d,(770,465),'轨迹（最近 12 格）',18,MUTED)
    seq=' → '.join(f'{r["state"]:02d}' for r in past[-12:])
    if len(seq)>35:
        txt(d,(770,497),seq[:35],17);txt(d,(770,524),seq[35:],17)
    else:txt(d,(770,497),seq,17)
    if extra:
        for i,t in enumerate(extra):txt(d,(770,566+i*27),t,17,MUTED)
    return img


class Video:
    def __init__(self,path):
        self.writer=imageio_ffmpeg.write_frames(str(path),SIZE,fps=FPS,codec='libx264',quality=7,pix_fmt_in='rgb24',pix_fmt_out='yuv420p',macro_block_size=2)
        self.writer.send(None)

    def frame(self,image):self.writer.send(np.asarray(image))
    def hold(self,image,seconds=1.):
        for _ in range(round(FPS*seconds)):self.frame(image)
    def episode(self,lake,rows,policy,title,subtitle,extra=None,seconds_per_step=.38):
        count=max(3,round(FPS*seconds_per_step));self.hold(render(lake,rows,policy,title,subtitle,0,0,extra),.8)
        for i in range(len(rows)-1):
            for j in range(count):self.frame(render(lake,rows,policy,title,subtitle,i,j/count,extra))
        self.hold(render(lake,rows,policy,title,subtitle,len(rows)-1,0,extra),1.8)
    def close(self):self.writer.close()


def exploration():
    """One additional real online training run, saving full selected episode traces."""
    lake=Lake(mode='guarded');rng=np.random.default_rng(61);q=np.zeros((16,4));visits=np.zeros_like(q)
    selected={0,20,100,300,600,1200,2000,2999};episodes=[];history=[]
    for ep in range(3000):
        s=0;epsilon=max(.06,1.-ep/2100);rows=[dict(step=0,state=0,intended='',actual='',reward=0,status='start')];policy=q.argmax(1).copy()
        for t in range(1,101):
            intended=int(rng.integers(4) if rng.random()<epsilon else q[s].argmax())
            nxt,reward,done,actual=lake.step(s,intended,rng);visits[s,intended]+=1
            alpha=max(.015,.6/(1+visits[s,intended]/60)**.65)
            q[s,intended]+=alpha*(reward+.995*(not done)*q[nxt].max()-q[s,intended]);s=nxt
            status='goal' if s==15 else 'hole' if done else 'timeout' if t==100 else 'flight'
            rows.append(dict(step=t,state=s,intended=intended,actual=actual,reward=reward,status=status))
            if done:break
        history.append(int(status=='goal'))
        if ep in selected:episodes.append(dict(episode=ep+1,epsilon=epsilon,rolling_success=float(np.mean(history[-100:])),policy=policy.tolist(),rows=rows,visits=visits.sum(1).tolist()))
    final_policy=q.argmax(1);result={'seed':61,'episodes':episodes,'all_successes':history,'final_policy':final_policy.tolist()}
    (VIDEOS/'exploration_trace.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    video=Video(VIDEOS/'04_真实训练探索过程.mp4')
    for episode in episodes:
        video.episode(lake,episode['rows'],episode['policy'],'Q-learning · 在线探索实录',
                      f"训练回合 {episode['episode']} / 3000 · ε = {episode['epsilon']:.3f} · 固定间隔采样完整回合",
                      [f"近100回合训练成功率 {episode['rolling_success']:.1%}",f"访问状态总次数 {int(sum(episode['visits']))}"],seconds_per_step=.18)
    rows=trace(lake,final_policy,0)
    video.episode(lake,rows,final_policy,'Q-learning · 训练后贪婪策略','同一训练运行的最终 Q 表 · 关闭探索 · 独立演示种子 0',seconds_per_step=.27)
    video.close()


def main():
    for number,mode,filename,heading in [(1,'deterministic','确定性完整飞行','Deterministic · 六步安全路径'),(2,'stochastic','标准随机完整飞行','Stochastic · 随机侧滑'),(3,'guarded','边界保护随机完整飞行','Guarded · 随机侧滑与边界保护')]:
        lake=Lake(mode=mode);policy,seed=load_policy(mode);video=Video(VIDEOS/f'{number:02d}_{filename}.mp4')
        video.episode(lake,trace(lake,policy,0),policy,heading,f'4×4 FrozenLake · Q-learning 训练种子 {seed} · 测试演示种子 0',seconds_per_step=.42)
        if mode!='deterministic':
            failed_seed=12 if mode=='stochastic' else 1
            video.episode(lake,trace(lake,policy,failed_seed),policy,heading,f'独立失败样例 · 种子 {failed_seed} · 显示完整终止回合',seconds_per_step=.27)
        video.close()
    exploration()
    data=json.loads((RESULTS/'advanced'/'advanced.json').read_text());lake=challenge();video=Video(VIDEOS/'05_8x8加权避障与风扰动.mp4')
    examples={}
    for name in ('Nominal shortest Q','Wind Q (goal reward)','Weighted Q','Weighted Dyna-Q'):
        runs=data['methods'][name];run=max(runs,key=lambda r:r['validation_score']);policy=np.array(run['policy']);rows=trace(lake,policy,0)
        metrics=np.mean([r['test']['success'] for r in runs]);cost=np.mean([r['test']['cost'] for r in runs]);examples[name]=[r['state'] for r in rows]
        video.episode(lake,rows,policy,'8×8 加权冰湖 · 风扰动对照',name+' · 同一侧滑概率 25% · 同一演示种子 0',
                      [f'五种子独立测试成功率 {metrics:.2%}',f'全体回合平均代价 {cost:.2f}'],seconds_per_step=.26)
    video.close();(VIDEOS/'advanced_demo_traces.json').write_text(json.dumps(examples,indent=2),encoding='utf8')
    print('Rendered',len(list(VIDEOS.glob('*.mp4'))),'videos',flush=True)


if __name__=='__main__':main()
