"""Assemble recorded platform-window samples without inventing missing frames."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps
from render_flights import Video,SIZE,VIDEOS,txt,BG

ROOT=Path(__file__).resolve().parent
EVIDENCE=ROOT/'results'/'platform_sdk'


def card(path,title):
    source=Image.open(path).convert('RGB')
    res=Image.new('RGB',SIZE,BG);draw=ImageDraw.Draw(res)
    txt(draw,(24,12),title,21)
    image=ImageOps.contain(source,(1270,675))
    res.paste(image,((1280-image.width)//2,41+(675-image.height)//2))
    return res


def main():
    video=Video(VIDEOS/'06_原生SDK实测片段.mp4')
    video.hold(card(EVIDENCE/'01_校准反馈.png','PhantasyIsland 6.0.4 模拟模式 · SDK 起降及左右运动校准'),2.6)
    frames=sorted((EVIDENCE/'deterministic_frames').glob('*.png'))
    for i,path in enumerate(frames):
        delay=frames[i+1].stat().st_mtime-path.stat().st_mtime if i+1<len(frames) else .8
        video.hold(card(path,'原生SDK飞行 · 起飞阶段窗口采样（非连续录屏）'),max(.25,min(1.5,delay)))
    video.hold(card(EVIDENCE/'02_确定性全程成功.png','原生平台实测终态 · S15 / 六步路径 / 遥测确认降落'),4.5)
    random_result=EVIDENCE/'03_随机全程成功.png'
    if random_result.exists():video.hold(card(random_result,'原生平台实测终态 · 随机侧滑路径及降落反馈'),4.5)
    video.close()


if __name__=='__main__':main()
