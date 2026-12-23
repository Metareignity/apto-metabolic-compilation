"""Milestone 6.2 Track 2: Underactuated Nonlinear Pendulum (`obs = [theta, theta_dot]`).

Pure raw angle coordinates (ZERO `sin/cos` hint leaked into `obs`!):
- `ddth = 10.0 * g_scale * sin(th) + 4.1 * act_scale * u - c_d * thd * |thd| - 0.12 * thd`
- Starts hanging down (`|th| in [2.2, pi]`); strictly underactuated (`8.2 / 10.0 = 0.82`).
- Smooth dense reward (`max_episode_steps = 200`):
  `r_t = 0.5 * (1 + cos(th)) + exp(-3 * th^2) - 0.02 * min(thd^2, 9.0) - 0.005 * u^2`
  (perfect upright ≈ +2.0/step → max ~+340–360/ep; `u=0` ≈ 0.4/ep).

Continual 100k-step schedule (`A1(20k) -> B(15k) -> C(15k) -> A2(15k) -> B2(15k) -> A3(20k)`):
- `A`: `act_scale = +1.00, g_scale = 1.00, c_d = 0.15`
- `B`: `act_scale = -1.00, g_scale = 1.00, c_d = 0.15` (full polarity inversion)
- `C`: `act_scale = +0.85, g_scale = 1.08, c_d = 0.18` (torque drop + heavier gravity + higher quadratic drag)

Zero regime IDs, zero flip timestamps, and zero physics parameters exposed (`info == {}`).
"""

from dataclasses import dataclass
from typing import List, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np


@dataclass(frozen=True)
class HybridRegime:
    name: str
    steps: int
    act_scale: float
    g_scale: float
    c_d: float


HYBRID_REGIMES_100K: Tuple[HybridRegime, ...] = (
    HybridRegime("A1", steps=20_000, act_scale=1.00, g_scale=1.00, c_d=0.15),
    HybridRegime("B", steps=15_000, act_scale=-1.00, g_scale=1.00, c_d=0.15),
    HybridRegime("C", steps=15_000, act_scale=0.85, g_scale=1.08, c_d=0.18),
    HybridRegime("A2", steps=15_000, act_scale=1.00, g_scale=1.00, c_d=0.15),
    HybridRegime("B2", steps=15_000, act_scale=-1.00, g_scale=1.00, c_d=0.15),
    HybridRegime("A3", steps=20_000, act_scale=1.00, g_scale=1.00, c_d=0.15),
)


class HybridSwitchSpec:
    env_id = "UnderactuatedPend-v6"
    short_name = "UnderactuatedPend-v6"
    max_episode_steps = 200
    bin_size = 2000
    regimes = HYBRID_REGIMES_100K

    @property
    def total_steps(self) -> int:
        return sum(r.steps for r in self.regimes)

    @property
    def boundaries(self) -> List[Tuple[str, int, int]]:
        out: List[Tuple[str, int, int]] = []
        cur = 0
        for r in self.regimes:
            out.append((r.name, cur, cur + r.steps))
            cur += r.steps
        return out

    @property
    def flip_steps(self) -> List[int]:
        return [lo for (_n, lo, _hi) in self.boundaries[1:]]


class HybridSwitchEnv(gym.Env):
    """Underactuated nonlinear pendulum in pure raw `[theta, theta_dot]` coordinates (`info == {}`)."""

    metadata = {"render_modes": []}

    def __init__(self, continual: bool = True, fixed_regime: HybridRegime = HYBRID_REGIMES_100K[0]):
        super().__init__()
        self.continual = bool(continual)
        self.fixed_regime = fixed_regime
        self.spec_cfg = HybridSwitchSpec()
        self._bounds = self.spec_cfg.boundaries
        self.max_episode_steps = 200

        hi = np.array([3.5, 10.0], dtype=np.float32)
        self.observation_space = spaces.Box(-hi, hi, dtype=np.float32)
        self.action_space = spaces.Box(
            low=np.array([-2.0], dtype=np.float32),
            high=np.array([2.0], dtype=np.float32),
            dtype=np.float32,
        )

        self._rng = np.random.default_rng(0)
        self.global_step: int = 0
        self.ep_step: int = 0
        self.th: float = np.pi
        self.thd: float = 0.0

    def _active_regime(self) -> HybridRegime:
        if not self.continual:
            return self.fixed_regime
        for i, (_n, lo, hi) in enumerate(self._bounds):
            if lo <= self.global_step < hi:
                return self.spec_cfg.regimes[i]
        return self.spec_cfg.regimes[-1]

    def _obs(self) -> np.ndarray:
        return np.array([self.th, self.thd], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        self.ep_step = 0
        sign = 1.0 if float(self._rng.random()) >= 0.5 else -1.0
        self.th = float(sign * self._rng.uniform(2.2, 3.14))
        self.thd = float(self._rng.uniform(-0.6, 0.6))
        return self._obs(), {}

    def step(self, action):
        rc = self._active_regime()
        u = float(np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[0], -2.0, 2.0))
        h = 0.025
        th, thd = self.th, self.thd
        g = 10.0 * rc.g_scale
        for _ in range(2):
            acc = g * np.sin(th) + 4.1 * rc.act_scale * u - rc.c_d * thd * abs(thd) - 0.12 * thd
            thd = float(np.clip(thd + h * acc, -8.0, 8.0))
            th = th + h * thd
        self.th = float((th + np.pi) % (2.0 * np.pi) - np.pi)
        self.thd = thd
        self.ep_step += 1
        self.global_step += 1

        rew = float(
            0.5 * (1.0 + np.cos(self.th))
            + np.exp(-3.0 * self.th * self.th)
            - 0.02 * min(thd * thd, 9.0)
            - 0.005 * (u * u)
        )
        truncated = bool(self.ep_step >= self.max_episode_steps)
        return self._obs(), rew, False, truncated, {}


def make_hybrid_env_v6(
    seed: int = 0, continual: bool = True, regime_idx: int = 0
) -> Tuple[HybridSwitchEnv, HybridSwitchSpec]:
    env = HybridSwitchEnv(continual=continual, fixed_regime=HYBRID_REGIMES_100K[regime_idx])
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return env, env.spec_cfg
