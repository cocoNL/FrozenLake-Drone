"""Export LaTeX rows from the measured summary, avoiding transcription errors."""
import csv
from pathlib import Path

base=Path(__file__).resolve().parent/'results'
with (base/'summary.csv').open(encoding='utf-8-sig') as f:
    data={(r['scenario'],r['method']):r for r in csv.DictReader(f)}


def rate(r):
    return f"{100*float(r['success']):.2f} $\\pm$ {100*float(r['success_sd']):.2f}"


methods=['Random','Value iteration','Q-learning','Expected SARSA','Dyna-Q','DQN','Double DQN','Double DQN + shaping']
lines=[]
for m in methods:
    if ('deterministic',m) not in data:continue
    cells=[rate(data[(s,m)]) if (s,m) in data else '--' for s in ('deterministic','stochastic','guarded')]
    lines.append(' & '.join([m,str(data[('deterministic',m)]['seeds']),*cells])+r' \\')
(base/'report_core.tex').write_text('\\newcommand{\\coreRows}{%\n'+'\n'.join(lines)+'\n}\n',encoding='utf8')
lines=[]
for s in ('deterministic','stochastic','guarded'):
    r=data[(s,'Q-learning')]
    lines.append(' & '.join([s.capitalize(),f"{float(r['exact_success'])*100:.2f}",f"{float(r['hole'])*100:.2f}",f"{float(r['timeout'])*100:.2f}",f"{float(r['steps']):.2f}",f"{float(r['success_steps']):.2f}"])+r' \\')
(base/'report_q.tex').write_text('\\newcommand{\\qRows}{%\n'+'\n'.join(lines)+'\n}\n',encoding='utf8')
