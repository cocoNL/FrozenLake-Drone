"""Render an isometric 3-D visualization of saved discrete flight trajectories."""
import csv,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from render_flights import Video,VIDEOS,SIZE,txt,BG,PANEL,WHITE,MUTED,TEAL,GOLD,RED
from advanced import challenge
from lake import Lake

ROOT=Path(__file__).resolve().parent


def render(lake,points,completed,position,title,subtitle,h,status):
    image=Image.new('RGB',SIZE,BG);d=ImageDraw.Draw(image)
    txt(d,(36,24),title,31);txt(d,(36,69),subtitle,18,MUTED)
    d.rounded_rectangle((30,112,925,687),16,fill=PANEL)
    d.rounded_rectangle((945,112,1250,687),16,fill=PANEL)
    scale=64 if lake.width==8 else 110
    ox=477;oy=150 if lake.width==8 else 215
    def project(r,c,z=0.):return (ox+(c-r)*scale*.68,oy+(r+c)*scale*.37-z*scale*.75)
    for r in range(lake.width):
        for c in range(lake.width):
            s=r*lake.width+c;t=lake.tiles[s];weight=lake.cost[s]
            color={'S':'#72c8d0','G':'#56c38a','F':'#bed8ed','H':'#a54a58'}[t]
            if t=='F' and weight>1:color='#bf8f43' if weight>=5 else '#e5c98c'
            corners=[project(r,c),project(r,c+1),project(r+1,c+1),project(r+1,c)]
            d.polygon(corners,fill=color,outline='#7892a5',width=2)
            if t=='H':
                inner=[project(r+.12,c+.12,-.06),project(r+.12,c+.88,-.06),project(r+.88,c+.88,-.06),project(r+.88,c+.12,-.06)]
                d.polygon(inner,fill='#4a2839',outline='#ed8f91',width=2)
            x,y=project(r+.5,c+.5)
            txt(d,(x,y-2),f'{s:02d}',12 if lake.width==8 else 17,'#18334c' if t!='H' else '#f9c9cf',anchor='mm')
    trail=[project(r+.5,c+.5) for r,c in points[:completed+1]]
    ground=project(position[0]+.5,position[1]+.5)
    if len(trail)>1:d.line(trail,fill='#1f66b8',width=5,joint='curve')
    if trail:d.line((trail[-1],ground),fill='#1f66b8',width=5)
    x,y=project(position[0]+.5,position[1]+.5,h)
    gx,gy=ground
    d.ellipse((gx-13,gy-5,gx+13,gy+5),fill='#233950')
    d.line((gx,gy,x,y),fill='#6592af',width=2)
    for r,c in [(-.18,-.18),(-.18,.18),(.18,-.18),(.18,.18)]:
        px,py=project(position[0]+.5+r,position[1]+.5+c,h)
        d.line((x,y,px,py),fill='#e6f6ff',width=5)
        d.ellipse((px-8,py-4,px+8,py+4),fill='#70cce1',outline='#173f68',width=2)
    d.rounded_rectangle((x-12,y-7,x+12,y+7),4,fill='#236ec8',outline='white',width=2)
    txt(d,(965,139),'三维轨迹',24,TEAL)
    s=int(round(position[0]))*lake.width+int(round(position[1]))
    txt(d,(965,188),f'当前位置约 S{s:02d}',21)
    txt(d,(965,230),f'目标 S{lake.goal:02d}',21,MUTED)
    txt(d,(965,276),f'已到达 {completed} / {len(points)-1} 步',18)
    txt(d,(965,323),f'示意高度 {h:.2f} 格距',18,GOLD)
    txt(d,(965,374),status,22,TEAL if status=='到达目标' else WHITE)
    txt(d,(965,439),'图例',20,MUTED)
    for i,(name,color) in enumerate([('安全冰格','#bed8ed'),('加权高风险区','#bf8f43'),('冰洞','#a54a58'),('任务目标','#56c38a')]):
        d.rounded_rectangle((967,478+i*35,989,500+i*35),4,fill=color);txt(d,(1001,476+i*35),name,16)
    txt(d,(965,648),'基于真实轨迹状态的渲染',13,MUTED)
    return image


def episode(video,lake,path,title,subtitle):
    points=[divmod(s,lake.width) for s in path];height=1.0
    for j in range(24):video.frame(render(lake,points,0,points[0],title,subtitle,height*j/23,'起飞'))
    for i,(start,end) in enumerate(zip(points,points[1:])):
        for j in range(10):
            f=j/10;position=(start[0]+(end[0]-start[0])*f,start[1]+(end[1]-start[1])*f)
            video.frame(render(lake,points,i,position,title,subtitle,height,'执行策略动作'))
    status='到达目标' if path[-1]==lake.goal else '接近冰洞 · 终止'
    video.hold(render(lake,points,len(points)-1,points[-1],title,subtitle,height,status),1.)
    for j in range(24):video.frame(render(lake,points,len(points)-1,points[-1],title,subtitle,height*(1-j/23),'降落'))
    video.hold(render(lake,points,len(points)-1,points[-1],title,subtitle,0,status),1.5)


def main():
    video=Video(VIDEOS/'07_三维飞行轨迹渲染.mp4')
    with (ROOT/'results'/'platform_sdk'/'deterministic_telemetry.csv').open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    path=[int(r['state']) for r in rows[:-1]]
    episode(video,Lake(mode='deterministic'),path,'4×4 原生SDK实测路径 · 三维渲染','轨迹来自平台反馈确认的六个航点 · 离散轨迹可视化')
    traces=json.loads((VIDEOS/'advanced_demo_traces.json').read_text());lake=challenge()
    episode(video,lake,traces['Weighted Q'],'8×8 加权避障飞行 · 三维渲染','Q-learning · 25% 随机侧滑 · 固定种子0 · 原始仿真轨迹')
    video.close()


if __name__=='__main__':main()
