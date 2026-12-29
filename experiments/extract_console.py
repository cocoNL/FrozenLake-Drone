import imageio_ffmpeg as ff,subprocess
from pathlib import Path
D=Path('results/platform_sdk/energy')
for p in [*D.glob('e??.mp4'),*(D.parent/'color_1228').glob('c*.mp4')]:
 if 'trace' in p.name:continue
 subprocess.run([ff.get_ffmpeg_exe(),'-loglevel','error','-y','-sseof','-1','-i',str(p),'-vf','crop=884:158:1000:926,scale=1768:316,format=gray,eq=contrast=1.7','-frames:v','1',str(D/(p.stem+'_ocr.png'))],check=True)
r=subprocess.run(['powershell.exe','-NoProfile','-File',str(D/'ocr.ps1')],stdout=subprocess.PIPE,check=True)
(D/'ocr.txt').write_bytes(r.stdout)
print(r.stdout.decode(errors='replace'))
