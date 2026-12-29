"""Finite-horizon reachability, team checkpoints and reproducible paired evaluations."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from lake import Lake, evaluate_exact
from demo import load_policy

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'src'))
from frozenlake_drone.core import GridMap, BoundaryPolicy, ExecutionMode, RewardConfig
from frozenlake_drone.rl import load_model_bundle
from frozenlake_drone.rl.agents import TabularPolicy

OUT = ROOT/'results'/'integration'
OUT.mkdir(parents=True, exist_ok=True)
HORIZONS = [6, 10, 16, 20, 30, 50, 100]


def best(mode, method='Q-learning'):
    src = 'tabular' if method == 'Q-learning' else 'deep'
    data = json.loads((ROOT/'results'/f'{src}.json').read_text(encoding='utf8'))
    return max(data[mode][method], key=lambda r:r['validation_score'])


def export_models():
    ids = []
    for mode in ('deterministic', 'stochastic', 'guarded'):
        for method, code in [('Q-learning','q'), ('Double DQN','ddqn')]:
            run = best(mode, method)
            mid = f'fusion_{code}_{mode}'
            dest = ROOT.parent/'models'/mid
            grid = GridMap.load('4x4_standard')
            assert grid.grid == list(Lake().grid)
            q = np.asarray(run['q'])
            assert q.shape == (16,4) and np.isfinite(q).all()
            assert np.array_equal(q.argmax(axis=1),run['policy'])
            dest.mkdir(exist_ok=True)
            np.savez_compressed(dest/'q_table.npz', q_table=q)
            data = dict(schema_version='1.0', model_id=mid, algorithm=method,
                mode='deterministic' if mode=='deterministic' else 'stochastic',
                is_slippery=mode!='deterministic',
                boundary_policy='resample_in_bounds' if mode=='guarded' else 'stay_in_place',
                reward_config=RewardConfig().to_dict(),
                map={**grid.to_dict(),'hash':grid.compute_hash(),'rows':grid.rows,'cols':grid.cols},
                training=dict(seed=run['seed'],checkpoint=run['checkpoint'],
                              validation_score=run['validation_score'],learning_curve=run['history']),
                evaluation={**run['test'],'success_rate':run['test']['success']})
            (dest/'metadata.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')
            b=load_model_bundle(mid)
            b.validate_compatibility(grid,ExecutionMode(data['mode']),BoundaryPolicy(data['boundary_policy']))
            assert b.policy.greedy_action_map()==run['policy']
            ids.append(mid)
    return ids


def schedule(lake, horizon, fallback):
    """q[k,s,a] = P(reach G in at most k steps | s,a, optimal continuation)."""
    v = np.zeros(lake.n)
    v[lake.goal] = 1.
    tables = np.zeros((horizon+1,lake.n,4))
    actions = np.tile(fallback, (horizon+1,1))
    for k in range(1,horizon+1):
        q = tables[k] = lake.p @ v
        v = q.max(axis=1)
        # Among ties keep the learned action when possible. Terminal states are absorbing.
        switch = q[np.arange(lake.n),fallback] < v - 1e-13
        actions[k,switch] = q[switch].argmax(axis=1)
    return actions, tables


def metrics(lake, actions, horizon, uniforms):
    live = np.eye(lake.n)[0]
    goal = holes = total = 0.
    simulated = np.zeros(uniforms.shape[1],dtype=int)
    for t in range(horizon):
        act = actions[horizon-t]
        trans = lake.p[np.arange(lake.n),act]
        total += live.sum()
        live = live @ trans
        goal += live[lake.goal]
        holes += live[lake.terminal].sum() - live[lake.goal]
        live[lake.terminal]=0
        # Absorbing terminal rows keep finished simulations at their final cell.
        cdf=trans.cumsum(1)
        cdf[:,-1]=1.
        simulated=(cdf[simulated] <= uniforms[t,:,None]).sum(axis=1)
    assert abs(goal+holes+live.sum()-1.)<1e-10
    won=simulated==lake.goal
    assert abs(won.mean()-goal)<.018
    return dict(success=float(goal),hole=float(holes),timeout=float(live.sum()),
                mean_steps=float(total),mc_success=float(won.mean())),won


def main():
    print('Added web models:',export_models())
    lake=Lake(mode='guarded')
    policies={'Team Q':'qlearning_4x4_stoch_resample','Team VI':'vi_4x4_stoch_resample',
              'Q-learning':'fusion_q_guarded','Double DQN':'fusion_ddqn_guarded'}
    schedules={}
    for name,mid in policies.items():
        bundle=load_model_bundle(mid)
        bundle.validate_compatibility(GridMap.load('4x4_standard'),ExecutionMode.STOCHASTIC,BoundaryPolicy.RESAMPLE_IN_BOUNDS)
        schedules[name]=np.tile(bundle.policy.greedy_action_map(), (101,1))
    fitted=load_policy('guarded')[0]
    dynamic,q = schedule(lake,100,fitted)
    schedules['Budget DP']=dynamic
    np.savez_compressed(OUT/'budget_dp.npz',policy=dynamic,q=q)
    stream=np.random.default_rng(20261225).random((100,20000))
    rows=[]
    for h in HORIZONS:
        for name,actions in schedules.items():
            m,won=metrics(lake, actions,h,stream)
            if name=='Q-learning': base=won
            if name!='Budget DP':
                assert abs(m['success']-evaluate_exact(Lake(mode='guarded',horizon=h),actions[0])['success'])<1e-10
            else:
                assert abs(m['success']-q[h,0].max())<1e-10
                diff=won.astype(float)-base
                se=float(diff.std(ddof=1)/np.sqrt(len(diff)))
                m.update(paired_delta=float(diff.mean()),ci_low=float(diff.mean()-1.96*se),ci_high=float(diff.mean()+1.96*se))
            rows.append(dict(horizon=h,method=name,**m))
        print(h,[(r['method'],round(r['success'],4),round(r['hole'],4)) for r in rows[-5:]])
    with (OUT/'horizons.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[-1].keys())
        w.writeheader()
        w.writerows(rows)
    lines=[]
    for h in HORIZONS:
        ref,dp=[r for r in rows if r['horizon']==h and r['method'] in ('Q-learning','Budget DP')]
        values=[r[col]*100 for col in ('success','hole') for r in (ref,dp)]
        lines.append(str(h)+' & '+' & '.join(f'{v:.2f}' for v in values)+r'\\')
    (OUT/'budget_rows.tex').write_text('\n'.join(lines)+'\n'+r'\bottomrule'+'\n',encoding='utf8')


if __name__=='__main__':
    main()
