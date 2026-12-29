"""Reproducible tabular experiments with independent validation and test seeds."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from numba import njit
from lake import Lake, evaluate_exact, evaluate_mc, oracle

SEEDS = [11, 23, 37, 51, 79]
SCENARIOS = {
    'deterministic': dict(mode='deterministic'),
    'stochastic': dict(mode='stochastic'),
    'guarded': dict(mode='guarded'),
    'weighted': dict(mode='deterministic', weighted=True),
    'large': dict(map_name='8x8', mode='deterministic', horizon=150),
    'large_shaped': dict(map_name='8x8', mode='deterministic', horizon=150),
}


@njit
def train_chunk(cdf, rewards, terminal, q, visits, counts, s, age, start, stop,
                budget, gamma, method, horizon, seed):
    np.random.seed(seed)
    n = q.shape[0]
    for t in range(start, stop):
        epsilon = max(.06, 1.-t/(budget*.70))
        a = np.random.randint(4) if np.random.random() < epsilon else np.argmax(q[s])
        nxt = np.searchsorted(cdf[s,a], np.random.random(), side='right')
        done = terminal[nxt]
        visits[s,a] += 1
        alpha = max(.015, .6/(1+visits[s,a]/60)**.65)
        bootstrap = 0.
        if not done:
            bootstrap = np.max(q[nxt])
            if method == 1:  # Expected SARSA: expectation under epsilon-greedy.
                bootstrap = (1-epsilon)*bootstrap + epsilon*np.mean(q[nxt])
        target = rewards[s,a,nxt] + gamma*bootstrap
        q[s,a] += alpha*(target-q[s,a])
        if method == 2:
            # Dyna-Q: learn the transition distribution from experience, then plan.
            counts[s,a,nxt] += 1
            for _ in range(8):
                ps, pa = np.random.randint(n), np.random.randint(4)
                total = counts[ps,pa].sum()
                if total:
                    expected = 0.
                    for i in range(n):
                        if counts[ps,pa,i]:
                            v = 0. if terminal[i] else np.max(q[i])
                            expected += counts[ps,pa,i]*(rewards[ps,pa,i]+gamma*v)/total
                    q[ps,pa] += .2*(expected-q[ps,pa])
        age += 1
        s = nxt
        if done or age >= horizon:
            s, age = 0, 0
    return s, age


def validation_score(lake, metrics):
    return metrics['success'] - .025*metrics['cost'] if lake.weighted else metrics['success'] - .0001*metrics['steps']


def fit(lake, method, seed, budget, shaped=False):
    started = time.perf_counter()
    q = np.zeros((lake.n,4))
    visits = np.zeros_like(q)
    counts = np.zeros_like(lake.p)
    history, best, best_score = [], None, -np.inf
    s, age = 0, 0
    gamma = .995 if not lake.weighted else .99
    rewards = lake.reward.copy()
    if shaped:
        # Potential-based shaping: close to the goal is informative even before
        # the first success. Terminal potentials are zero, preserving the objective.
        distances = np.array([abs(s//lake.width-lake.goal//lake.width) + abs(s%lake.width-lake.goal%lake.width)
                              for s in range(lake.n)])
        potential = .04 * (distances[0] - distances)
        potential[lake.terminal] = 0.
        rewards += gamma*potential[None,None,:] - potential[:,None,None]
    for i in range(1, 21):
        start, stop = (i-1)*budget//20, i*budget//20
        s, age = train_chunk(lake.cdf, rewards, lake.terminal, q, visits, counts,
                             s, age, start, stop, budget, gamma, method, lake.horizon, seed*100+i)
        policy = q.argmax(axis=1)
        metrics = evaluate_mc(lake, policy, 900000+seed, count=1500)
        score = validation_score(lake, metrics)
        history.append(dict(transitions=stop, **metrics))
        if score > best_score:
            best, best_score = (policy.copy(), q.copy(), stop), score
    policy, q, checkpoint = best
    return dict(seed=seed, policy=policy.tolist(), q=q.tolist(), history=history,
                checkpoint=checkpoint, validation_score=float(best_score),
                seconds=time.perf_counter()-started, exact=evaluate_exact(lake, policy),
                test=evaluate_mc(lake, policy, 800000+seed, count=10000))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='results/tabular.json')
    parser.add_argument('--budget', type=int, default=160000)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--scenario', choices=SCENARIOS, nargs='+')
    args = parser.parse_args()
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(output.read_text(encoding='utf8')) if args.scenario and output.exists() else {}
    for scenario, config in SCENARIOS.items():
        if args.scenario and scenario not in args.scenario:
            continue
        lake = Lake(**config)
        if scenario in ('deterministic','stochastic','large'):
            lake.gym_check()
        reference, _ = oracle(lake, .995 if not lake.weighted else .99)
        data[scenario] = {'config':config, 'Random':[dict(exact=evaluate_exact(lake,None), test=evaluate_mc(lake,None,800011,10000))],
                          'Value iteration':[dict(policy=reference.tolist(),exact=evaluate_exact(lake,reference),test=evaluate_mc(lake,reference,800011,10000))]}
        for method, name in enumerate(('Q-learning','Expected SARSA','Dyna-Q')):
            data[scenario][name] = []
            for seed in SEEDS[:args.seeds]:
                result = fit(lake, method, seed, args.budget, scenario == 'large_shaped')
                data[scenario][name].append(result)
                print(scenario, name, seed, round(result['test']['success'],3), 'cost',round(result['test']['cost'],2), flush=True)
                output.write_text(json.dumps(data, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
