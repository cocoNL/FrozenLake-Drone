"""Export an independent script for PhantasyIsland 6.x Python editor."""
from pathlib import Path
from demo import load_policy

ROOT=Path(__file__).resolve().parent

TEMPLATE='''# -*- coding: utf-8 -*-
# PhantasyIsland 6.0.4, Python 编程模式。仅依赖平台内置 API。
# 实验前匹配场地、机头方向及格距，起点 S0，前方为行号递增。
# TARGET="dry" 默认不发送指令；simulation 对应平台模拟模式；hardware 对应实机模式。
TARGET = "dry"
MODE = "deterministic"   # 实验二改为 guarded（Stochastic，越界重采样）
PORT = "COM5"            # 实机按设备管理器修改，程序自动加 FH0C:
CELL_CM = 0              # 启用飞行前填实测相邻格中心距离(cm)
ALTITUDE_CM = 80
SPEED_CM_S = 20
DWELL_SECONDS = 3
SEED = 0                 # 可换种子复现实验；成功/失败均有可能
MAX_STEPS = 100

import random

POLICIES = __POLICIES__
GRID = "SFFFFHFHFFFHHFFG"
DIRECTIONS = [(0,-1),(1,0),(0,1),(-1,0)]
NAMES = ["left", "forward", "right", "back"]


def neighbor(state, action):
    r,c = divmod(state,4)
    dr,dc = DIRECTIONS[action]
    r,c = r+dr,c+dc
    return r*4+c if 0<=r<4 and 0<=c<4 else state


def display(state, trail, step, requested, actual, status, position):
    print("Step",step,"State",state,"(row,col)",divmod(state,4),"Goal 15",status)
    if step:
        print("Policy:",NAMES[requested],"Executed:",NAMES[actual])
    print("Position estimate from completed commands; raw telemetry", position)
    print("Trail:", " -> ".join(str(x) for x in trail))
    for row in range(4):
        cells=[]
        for col in range(4):
            s=row*4+col
            symbol="@" if s==state else "*" if s in trail and GRID[s]=="F" else GRID[s]
            cells.append("%02d:%s" % (s,symbol))
        print(" | ".join(cells))
    print("-"*34)


def check(result, name):
    if result is False:
        raise RuntimeError("Command rejected: "+name)


def run():
    if MODE not in POLICIES or TARGET not in ("dry","simulation","hardware"):
        raise ValueError("Invalid MODE/TARGET")
    if TARGET != "dry" and (CELL_CM <= 0 or SPEED_CM_S <= 0):
        raise ValueError("Measure and set CELL_CM and SPEED_CM_S first")
    random.seed(SEED)
    client=None
    port=PORT
    if TARGET == "simulation":
        from ph0apy import FH0A
        client=FH0A()
    if TARGET == "hardware":
        from uav import UAV
        client=UAV()
        port="FH0C:"+PORT
    state=0
    trail=[state]
    if client is not None:
        client.add_uav(port)
        client.sleep(2)
    try:
        if client is not None:
            if TARGET=="simulation":check(client.mode(port,4),"mode")
            check(client.takeoff(port,ALTITUDE_CM),"takeoff")
            client.sleep(5)
            check(client.speed(port,SPEED_CM_S),"speed")
        display(state,trail,0,0,0,"start",None)
        for step in range(1,MAX_STEPS+1):
            intended=POLICIES[MODE][state]
            actual=intended
            if MODE=="guarded":
                options=[a for a in [(intended-1)%4,intended,(intended+1)%4] if neighbor(state,a)!=state]
                actual=random.choice(options)
            nxt=neighbor(state,actual)
            if nxt!=state and client is not None:
                check(getattr(client,NAMES[actual])(port,CELL_CM),NAMES[actual])
                client.sleep(max(DWELL_SECONDS, CELL_CM/SPEED_CM_S+1))
            state=nxt
            trail.append(state)
            status="goal" if GRID[state]=="G" else "hole" if GRID[state]=="H" else "timeout" if step==MAX_STEPS else "flight"
            position=client.get_position(port) if client is not None else None
            display(state,trail,step,intended,actual,status,position)
            if status!="flight":break
    finally:
        if client is not None:
            check(client.land(port),"land")
            client.sleep(5)
    return trail


run()
'''


def main():
    policies={mode:load_policy(mode)[0].tolist() for mode in ('deterministic','guarded')}
    (ROOT/'平台内置飞行程序.py').write_text(TEMPLATE.replace('__POLICIES__',repr(policies)),encoding='utf8')


if __name__=='__main__':main()
