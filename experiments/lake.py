"""FrozenLake dynamics shared by training, evaluation and flight demonstration.

Gym action convention: 0=left, 1=down/forward, 2=right, 3=up/back.
Rows increase away from the pilot. A hole and the goal terminate an episode.
"""
from dataclasses import dataclass
import numpy as np

MAPS = {
    '4x4': ('SFFF', 'FHFH', 'FFFH', 'HFFG'),
    '8x8': ('SFFFFFFF', 'FFFFFFFF', 'FFFHFFFF', 'FFFFFHFF',
            'FFFHFFFF', 'FHHFFFHF', 'FHFFHFHF', 'FFFHFFFG'),
}
DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))
ARROWS = ('←', '↓', '→', '↑')


@dataclass
class Lake:
    map_name: str = '4x4'
    mode: str = 'stochastic'
    slip: float = 2/3
    weighted: bool = False
    horizon: int = 100

    def __post_init__(self):
        self.grid = MAPS[self.map_name]
        self.width = len(self.grid[0])
        self.tiles = ''.join(self.grid)
        self.n = len(self.tiles)
        self.goal = self.tiles.index('G')
        self.terminal = np.array([cell in 'HG' for cell in self.tiles])
        self.cost = np.ones(self.n)
        if self.weighted:
            # High-cost but safe cells on the usual shortest route.
            self.cost[[1, 2, 6]] = 5.0
        self.p = np.zeros((self.n, 4, self.n))
        self.reward = np.zeros((self.n, 4, self.n))
        for s in range(self.n):
            for a in range(4):
                for actual, nxt, probability in self.outcomes(s, a):
                    self.p[s, a, nxt] += probability
                    self.reward[s, a, nxt] = self.reward_for(s, nxt)
        self.cdf = self.p.cumsum(axis=2)
        self.cdf[:, :, -1] = 1.

    def neighbor(self, s, a):
        r, c = divmod(s, self.width)
        dr, dc = DIRECTIONS[a]
        r += dr
        c += dc
        if 0 <= r < len(self.grid) and 0 <= c < self.width:
            return r * self.width + c
        return s

    def outcomes(self, s, a):
        if self.terminal[s]:
            return [(a, s, 1.)]
        slip = 0. if self.mode == 'deterministic' else self.slip
        options = [(a, 1-slip), ((a-1) % 4, slip/2), ((a+1) % 4, slip/2)]
        valid = [(b, self.neighbor(s, b), p) for b, p in options if p > 0]
        if self.mode == 'guarded':
            valid = [(b, nxt, p) for b, nxt, p in valid if s != nxt]
        total = sum(p for _, _, p in valid)
        return [(b, nxt, p/total) for b, nxt, p in valid] if total else [(a, s, 1.)]

    def reward_for(self, s, nxt):
        if self.terminal[s]:
            return 0.
        reward = float(nxt == self.goal)
        if self.weighted:
            reward -= .025 * self.cost[nxt]
        return reward

    def step(self, s, a, rng):
        options = self.outcomes(s, a)
        choice = rng.choice(len(options), p=[x[2] for x in options])
        actual, nxt, _ = options[choice]
        return nxt, self.reward_for(s, nxt), bool(self.terminal[nxt]), actual

    def gym_check(self):
        """Compare our standard transition kernel against Gymnasium exactly."""
        import gymnasium as gym
        env = gym.make('FrozenLake-v1', desc=list(self.grid),
                       is_slippery=self.mode != 'deterministic')
        reference = np.zeros_like(self.p)
        for s in range(self.n):
            for a in range(4):
                for p, nxt, reward, done in env.unwrapped.P[s][a]:
                    reference[s, a, nxt] += p
                    assert np.isclose(reward, self.reward[s, a, nxt])
        env.close()
        np.testing.assert_allclose(self.p, reference, atol=1e-12)


def policy_matrix(policy, n):
    if policy is None:
        return np.full((n, 4), .25)
    return np.eye(4)[np.asarray(policy, dtype=int)]


def evaluate_exact(lake, policy):
    """Finite-horizon distribution propagation, including timeout and cost."""
    transition = np.einsum('sa,san->sn', policy_matrix(policy, lake.n), lake.p)
    active = np.zeros(lake.n)
    active[0] = 1.
    goal, hole, steps, cost, success_steps = 0., 0., 0., 0., 0.
    for t in range(1, lake.horizon + 1):
        steps += active.sum()
        nxt = active @ transition
        cost += nxt @ lake.cost
        goal += nxt[lake.goal]
        success_steps += t * nxt[lake.goal]
        hole += nxt[lake.terminal].sum() - nxt[lake.goal]
        nxt[lake.terminal] = 0.
        active = nxt
    return dict(success=float(goal), hole=float(hole), timeout=float(active.sum()),
                steps=float(steps), cost=float(cost), success_steps=float(success_steps/goal) if goal else None)


def oracle(lake, gamma=.999):
    """Stationary discounted value iteration with known dynamics (reference only)."""
    q = np.zeros((lake.n, 4))
    for _ in range(20000):
        nxt = q.max(axis=1) * ~lake.terminal
        updated = np.sum(lake.p * (lake.reward + gamma*nxt), axis=2)
        if abs(updated-q).max() < 1e-11:
            return updated.argmax(axis=1), updated
        q = updated
    return q.argmax(axis=1), q


def evaluate_mc(lake, policy, seed, count=3000):
    rng = np.random.default_rng(seed)
    states = np.zeros(count, dtype=int)
    active = np.ones(count, dtype=bool)
    steps = np.zeros(count, dtype=int)
    costs = np.zeros(count)
    for _ in range(lake.horizon):
        idx = np.flatnonzero(active)
        if not len(idx):
            break
        s = states[idx]
        a = rng.integers(4, size=len(idx)) if policy is None else np.asarray(policy)[s]
        nxt = (rng.random(len(idx))[:, None] >= lake.cdf[s, a]).sum(axis=1)
        states[idx] = nxt
        steps[idx] += 1
        costs[idx] += lake.cost[nxt]
        active[idx] = ~lake.terminal[nxt]
    success = states == lake.goal
    return dict(success=float(success.mean()), hole=float((lake.terminal[states] & ~success).mean()),
                timeout=float(active.mean()), steps=float(steps.mean()), cost=float(costs.mean()),
                success_steps=float(steps[success].mean()) if success.any() else None,
                episodes=count)
