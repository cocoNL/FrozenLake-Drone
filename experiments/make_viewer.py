from pathlib import Path
import csv,re
D=Path('results/platform_sdk/energy')
ocr=(D/'ocr.txt').read_text('utf8')
page="""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>飞越冰湖 · 五组课程实录</title><style>
body{margin:4% auto;background:#101e31;color:#edf5ff;max-width:1120px;padding:0 20px;font:16px/1.7 "Microsoft YaHei",sans-serif}
p,small{color:#b7cddd}h1,h2{line-height:1.3}section{padding:20px 0;border-top:1px solid #496174}
article{display:grid;grid-template-columns:3fr 1fr;gap:18px}video,img{width:100%;border-radius:8px}
a{display:inline-block;color:#80ebd8;text-decoration:none;margin:0 12px 8px 0}
nav a,details a{background:#223b56;border-radius:6px;padding:4px 10px}summary{cursor:pointer}
@media(max-width:740px){article{display:block}article img{max-width:240px}} </style>
<h1>飞越冰湖 · 五组课程实录</h1><p>8 × 8 加权地图　 /　 60 cm 格距　 /　 模拟飞行　 /　 PhantasyIslandV2 6.0.4</p>
<p>左侧轨迹由录屏追踪生成，右侧为平台画面。浅蓝、米黄和橙色的代价为 1、3 和 5。红色 H 为冰洞。展开逐步回看可跳转到独立视频的对应时刻。</p>"""
names={'c03_adaptive':'自适应 Q','c05_fixed50':'固定 Q','c02_weighted':'加权 Q','e02':'预算规划 · 入洞','e80':'预算规划 · 到达'}
page+='<nav>'+''.join(f'<a href="#{k}">{v}</a>' for k,v in names.items())+'</nav>'
for k,title in names.items():
    prefix='' if k.startswith('e') else '../color_1228/'
    p=prefix+k
    rows=list(csv.DictReader((D/(p+'.csv')).open()))
    end=rows[-1];n=end['step'];c=end['cumulative'];cell=end['cell']
    text=ocr.split(k+'_ocr.png')[1].strip().splitlines()[0]
    clean=re.sub(r'\s','',text)
    for key,value in [('STEPS',n),('CELL',cell),('COST',c)]:
        assert key+value in clean
    print(k,n,cell,c)
    page+=f"""<section id="{k}"><h2>{title}</h2><p>侧滑 {25 if k=='c02_weighted' else 50}%　·　种子 {7 if k=='e80' else 2}　·　{n} 步　·　累计代价 {c}　·　终格 {cell}</p>
    <article><video controls preload="none" poster="{p}_map.png" style="aspect-ratio:1280/752;background:#0b1524" src="{p}_trace.mp4"></video>
    <div><img src="{p}_map.png" alt="最终轨迹"><a href="{p}.csv">时间表</a><a href="{k}_ocr.png">控制台</a><a href="{p}.py">程序</a></div></article>
    <details><summary>逐步回看</summary>"""
    for r in rows:
        page+=f"""<a href="{p}_trace.mp4#t={float(r['first_near_s'])+.25}" target="_blank">第 {r['step']} 步 · 格 {r['cell']}</a>"""
    page+='</details></section>'
page+='<p>预算为入格代价单位。种子 7 是预筛选的成功样例。请结合报告第 7.6 节阅读总体概率。</p></html>'
for link in re.findall(r'(?:src|href)="([^"#]+)',page):
    assert (D/link).is_file(),link
(D/'play.html').write_text(page,'utf8')
