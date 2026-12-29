import numpy as np, imageio_ffmpeg as ff,subprocess,sys,json,ast
from pathlib import Path
D=Path(__file__).resolve().parent
def detect(name):
 p=subprocess.Popen([ff.get_ffmpeg_exe(),'-loglevel','error','-i',str(D/(name+'.mp4')),'-vf','fps=8,scale=1280:752,crop=480:460:660:140','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],stdout=subprocess.PIPE)
 pts=[]
 while b:=p.stdout.read(480*460*3):
  im=np.frombuffer(b,dtype=np.uint8).reshape(460,480,3)
  if not pts:bg=im.copy()
  if len(pts)==100:bg[37:83,22:68]=im[37:83,22:68]
  r,g,bl=im.transpose(2,0,1)
  y,x=np.where((r>85)&(g<84)&(bl<78)&(np.abs(g.astype(np.int16)-bg[:,:,1])>38)&(r.astype(np.int16)-g>48))
  pts.append([int(np.median(x))+660,int(np.median(y))+140,len(x)] if len(x) else [0,0,0])
 assert p.wait()==0
 np.savetxt(D/(name+'.txt'),pts,fmt='%d')
 print(name,pts[::24])
def route(name):
 pts=np.loadtxt(D/(name+'.txt'),dtype=int)
 runs=[]
 for i,(x,y,count) in enumerate(pts):
  r=round((y-169)/55);c=round((x-709)/54)
  if count<6 or not(0<=r<8 and 0<=c<8) or abs(x-709-54*c-r*.7)>13 or abs(y-169-55*r+c*.65)>13:continue
  k=8*r+c
  if not runs or runs[-1][0]!=k:runs.append([k,i,i,1])
  else:runs[-1][2:]=[i,runs[-1][3]+1]
 runs=[a for a in runs if a[3]>=3]
 print(name,[a[0] for a in runs],min(a[3] for a in runs))
 return runs
from PIL import Image,ImageDraw,ImageFont
import csv
def render(name):
 runs=route(name)
 path=[a[0] for a in runs]
 src=(D/(name+'.py')).read_text('utf8')
 get=lambda key:ast.literal_eval(next(l.split('=',1)[1] for l in src.splitlines() if l.startswith(key+'=')))
 grid=get('GRID');cost=list(map(int,get('COST')))
 assert path==next(j['logical_path'] for j in json.loads((D.parents[2]/'platform/recordings/offline_expectations.json').read_text('utf8')) if j['file']==name[1:]+'_custom.py')
 assert all(grid[k]!='H' for k in path)
 title={'c02':'加权 Q   /   25% 侧滑','c03':'自适应 Q   /   50% 侧滑','c05':'固定 Q   /   50% 侧滑'}[name[:3]]
 colors={1:'#badcf7',3:'#f3d59c',5:'#f69a51','S':'#52cfdc','G':'#5adcab','H':'#bb3350'}
 base=Image.new('RGB',(520,536),'#101f33')
 d=ImageDraw.Draw(base)
 fonts={i:ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',i) for i in (15,16,18,20,24)}
 def label(x,y,t,n=16,c='white'):d.text((x,y),t,fill=c,font=fonts[n],anchor='lm')
 label(26,30,title,24)
 label(26,65,'红色 H 为冰洞     数字为入格代价     S 起点  /  G 终点',16,'#bed7e7')
 def xy(k):return (85+50*(k%8),114+50*(k//8))
 for k,v in enumerate(grid):
  x,y=xy(k); key=v if v!='F' else cost[k]
  d.rounded_rectangle((x-24,y-24,x+23,y+23),4,colors[key])
  label(x-19,y-14,str(key),15,'white' if key=='H' else '#102039')
 frames=[]
 with (D/(name+'.csv')).open('w',newline='') as f:
  tab=csv.writer(f);tab.writerow(['step','cell','first_near_s','last_near_s','samples','entry_cost','cumulative'])
  for i,(k,a,b,num) in enumerate(runs):
   img=base.copy();d=ImageDraw.Draw(img)
   total=sum(cost[v] for v in path[1:i+1]); tab.writerow([i,k,a/8,b/8,num,cost[k] if i else 0,total])
   pts=[xy(v) for v in path[:i+1]]
   if i:d.line(pts,'white',10);d.line(pts,'#1847cd',6)
   x,y=pts[-1];d.ellipse((x-10,y-10,x+10,y+10),'#173fb3','white',3)
   label(26,511,f'录屏识别    第 {i:02} 步      格号 {k:02}      累计代价 {total}',20,'#88edde')
   frames.append(img.tobytes())
 img.save(D/(name+'_map.png'))
 p=subprocess.Popen([ff.get_ffmpeg_exe(),'-loglevel','error','-y','-i',str(D/(name+'.mp4')),'-f','rawvideo','-pix_fmt','rgb24','-video_size','520x536','-framerate','8','-i','pipe:0','-filter_complex','[0:v]scale=1280:752[orig];[orig][1:v]overlay=76:68','-c:v','libx264','-crf','17','-preset','veryfast','-threads','4','-pix_fmt','yuv420p','-movflags','+faststart',str(D/(name+'_trace.mp4'))],stdin=subprocess.PIPE)
 for t in range(runs[-1][1]+2):
  p.stdin.write(frames[max([0]+[j for j,v in enumerate(runs) if v[1]<=t])])
 p.stdin.close();assert p.wait()==0
if __name__=='__main__':
 for name in sys.argv[1:]:
  if not (D/(name+'.txt')).exists():detect(name)
  render(name)
