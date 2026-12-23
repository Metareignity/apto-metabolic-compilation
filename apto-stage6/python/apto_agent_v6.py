"""Milestone 6.1: Integrated `APTOAgentV6` (`ADAPT` -> `SHADOW_VERIFY` -> `FULL_CRUISE`).

Teacher-agnostic continual organism wrapping a pluggable `ADAPT` teacher
(default: pure-NumPy `[64, 64]` `TD3AdaptTeacher`, zero JAX/PyTorch overhead) with:
- Always-on M6.0 Rust `DynMonitor` (`apto_ptge_vm.dll`) across ALL modes.
- Zero-wake Rust `GermlineArchive(8)` hot-swap (teacher stays parked through all 16 probe steps).
- General non-LQR `PTGE` distiller (`ptge_distiller.py`, `max_nmse=0.08`) + 500-step live
  `SHADOW_VERIFY` with explicit fall-count guard (`shadow_falls <= max(1, ceil(1.5 * expected_falls_500))`).
- Policy-Health Watchdog (`mean(cruise_win) < 0.65 * promoted_teacher_rps` OR
  `falls_in_500 > max(4, 3 * promoted_falls_per_500)`).
- `ADAPT` hysteresis (`confirm >= 8.0` or recall) vs sharp `FULL_CRUISE` (`confirm >= 2.3`).
"""

from collections import deque
import math
from pathlib import Path
import sys
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

_STAGE6_PY = Path(__file__).resolve().parent
if str(_STAGE6_PY) not in sys.path:
    sys.path.insert(0, str(_STAGE6_PY))

from ptge_ctypes import CCruiseTelemetry, RustPtgeRuntime, VM_OK
from ptge_distiller import DistillResult, TeacherDataset, distill_teacher_to_bytecode
from ppo_adapt_teacher import PPOAdaptTeacher

# Pure-kinematics monitor analytical MAC x 2 FLOPs per tick (matches v5e _LinearDynMonitor)
SHADOW_STEPS: int = 500
WATCHDOG_WIN: int = 500
DISTILL_COOLDOWN_STEPS: int = 1500
DISTILL_MIN_STEPS_IN_REGIME: int = 1500
DISTILL_PLATEAU_STEPS: int = 6000
ADAPT_HARD_MELT_CONFIRM: float = 8.0
WATCHDOG_PROBE_GRACE_STEPS: int = 120


class APTOAgentV6:
    """Unified Stage 6.1 continual agent (pluggable ADAPT teacher)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        act_low: np.ndarray,
        act_high: np.ndarray,
        max_episode_steps: int = 1000,
        seed: int = 0,
        enable_cruise_bytecode: bool = True,
        enable_archive: bool = True,
        enable_v5_internal_cruise: bool = True,
        teacher: Optional[Any] = None,
        mastery_ep_ret_bar: float = 750.0,
        plateau_ep_ret_bar: float = 400.0,
        min_shadow_ep_len: int = 250,
        shadow_steps: int = SHADOW_STEPS,
        align_shadow_to_episode: bool = False,
        watchdog_win: int = WATCHDOG_WIN,
    ):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.act_low = np.asarray(act_low, dtype=np.float32)
        self.act_high = np.asarray(act_high, dtype=np.float32)
        self.max_episode_steps = int(max_episode_steps)
        self.mastery_ep_ret_bar = float(mastery_ep_ret_bar)
        self.plateau_ep_ret_bar = float(plateau_ep_ret_bar)
        self.min_shadow_ep_len = int(min_shadow_ep_len)
        self.shadow_target_steps = int(shadow_steps)
        self.align_shadow_to_episode = bool(align_shadow_to_episode)
        self.watchdog_win = int(watchdog_win)
        self.seed = int(seed)
        self.enable_cruise_bytecode = bool(enable_cruise_bytecode)
        self.enable_archive = bool(enable_archive)
        _ = enable_v5_internal_cruise  # retained for call-site compatibility

        # Pluggable ADAPT teacher (default: lightweight pure-NumPy [64, 64] PPO)
        if teacher is not None:
            self.teacher = teacher
        else:
            self.teacher = PPOAdaptTeacher(
                obs_dim=self.obs_dim,
                act_dim=self.act_dim,
                act_low=self.act_low,
                act_high=self.act_high,
                seed=self.seed,
            )

        # Always-on M6.0 Rust VM + decoupled pure-kinematics monitor + GermlineArchive(8)
        self.rt = RustPtgeRuntime(obs_dim=self.obs_dim, act_dim=self.act_dim, seed=self.seed + 30_000)
        self.mon_fwd_flops = 2.0 * ((self.obs_dim + self.act_dim) * 32 + 32 * self.obs_dim)
        self.mon_step_flops = 4.0 * self.mon_fwd_flops  # fwd + bwd + update

        self.ds = TeacherDataset(self.obs_dim, self.act_dim, capacity=2048)

        # State machine: "ADAPT" | "SHADOW_VERIFY" | "FULL_CRUISE"
        self.mode: str = "ADAPT"
        self.step_count: int = 0
        self.steps_in_regime: int = 0
        self.cur_ep_steps: int = 0
        self.cur_ep_ret: float = 0.0
        self.prev_done: bool = True
        self._need_cruise_reset: bool = True
        self._prev_obs_t: Optional[np.ndarray] = None
        self._prev_act_t: Optional[np.ndarray] = None

        # Per-regime episode tracking (no oracle info!)
        self.recent_ep_rets: Deque[float] = deque(maxlen=5)
        self.recent_ep_lens: Deque[int] = deque(maxlen=5)
        self.recent_ep_falls: Deque[int] = deque(maxlen=5)
        self.ep_obs_buf: List[np.ndarray] = []
        self.healthy_obs_buf: Deque[np.ndarray] = deque(maxlen=1024)
        self.recent_obs_buf: Deque[np.ndarray] = deque(maxlen=1000)
        self._best_5ep_mean_regime: float = -1e9
        self._cur_ep_snap: Optional[Dict] = None
        self._best_ep_obs: List[np.ndarray] = []
        self._best_ep_snap: Optional[Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]] = None
        self._best_ep_ret_regime: float = -1e9
        self._best_ep_len_regime: int = 0
        self._best_ep_fall_regime: int = 1
        self._just_won_single_ep: bool = False
        self.regime_archived: bool = False
        self.distill_cooldown: int = 0

        # SHADOW_VERIFY state
        self._shadow_awaiting_reset: bool = False
        self._shadow_steps_done: int = 0
        self._shadow_rew_sum: float = 0.0
        self._shadow_falls: int = 0
        self._shadow_fault_base: int = 0
        self._shadow_teacher_rps: float = 1.0
        self._shadow_teacher_falls_500: float = 0.0
        self._shadow_teacher_ret: float = 0.0
        self._pending_distill: Optional[DistillResult] = None

        # Recall slot blacklist & per-slot crystallized baselines
        self._last_recalled_slot: Optional[int] = None
        self._recalled_eval_window: int = 0
        self._blacklisted_slots: set = set()
        self._slot_rps: Dict[int, float] = {}
        self._slot_falls_500: Dict[int, float] = {}

        # FULL_CRUISE Policy-Health Watchdog state
        self._cruise_grace: int = 0
        self._in_monitor_probe: bool = False
        self._wd_pending: bool = False
        self._wd_pending_steps: int = 0
        self._wd_pending_meta: Optional[Dict] = None
        self._cruise_rew_win: Deque[float] = deque(maxlen=self.watchdog_win)
        self._cruise_fall_win: Deque[int] = deque(maxlen=self.watchdog_win)
        self._promoted_rps: float = 1.0
        self._promoted_falls_500: float = 0.0
        self._active_prog_ops: int = 0
        self._active_prog_family: str = ""

        # Counters & logs
        self.adapt_steps: int = 0
        self.shadow_steps: int = 0
        self.cruise_steps: int = 0
        self.jax_steps: int = 0
        self.jax_wakeups: int = 0
        self.distill_attempts: int = 0
        self.distill_passes: int = 0
        self.shadow_passes: int = 0
        self.shadow_fails: int = 0
        self.watchdog_demotions: int = 0
        self.melts_total: int = 0
        self.adapt_ignored_spikes: int = 0
        self.cancelled_transients: int = 0
        self.recalls_total: int = 0
        self.zero_wake_recalls: int = 0
        self.blacklisted_recalls_blocked: int = 0
        self.severe_collapse_resets: int = 0
        self.last_step_flops: float = 0.0
        self.last_mode: str = "ADAPT"
        self.last_zero_wake_flag: int = 0
        self.melt_events: List[Dict] = []
        self.distill_events: List[Dict] = []

    def close(self) -> None:
        self.rt.close()

    # ------------------------------------------------------------------
    # Trigger / Teacher Health Checks (explicit fall-count guards!)
    # ------------------------------------------------------------------
    def _teacher_summary(self) -> Tuple[float, float, float]:
        """Return `(teacher_rps, expected_falls_per_500, mean_ep_ret)` over recent episodes."""
        if not self.recent_ep_rets:
            return 0.0, 50.0, 0.0
        total_r = float(sum(self.recent_ep_rets))
        total_l = max(int(sum(self.recent_ep_lens)), 1)
        total_f = float(sum(self.recent_ep_falls))
        rps = total_r / float(total_l)
        falls_500 = 500.0 * (total_f / float(total_l))
        mean_ret = total_r / float(len(self.recent_ep_rets))
        return rps, falls_500, mean_ret

    def _capture_actor_snap(self) -> Dict:
        return self.teacher.capture_actor_snap()

    def _ready_to_distill(self) -> bool:
        if not self.enable_cruise_bytecode or self.mode != "ADAPT" or self._shadow_awaiting_reset:
            return False
        if self.distill_cooldown > 0 or self.steps_in_regime < DISTILL_MIN_STEPS_IN_REGIME:
            return False
        if len(self.recent_ep_rets) < 1:
            return False

        # Opportunistic single-episode crystallization (verified live by SHADOW_VERIFY)
        if self._just_won_single_ep and self._best_ep_snap is not None and len(self._best_ep_obs) >= self.min_shadow_ep_len:
            return True

        if self.ds.count < 400:
            return False

        # Primary mastery bar (zero raw rps=(L-1)/L loophole!)
        if len(self.recent_ep_rets) >= 2:
            last2 = list(self.recent_ep_rets)[-2:]
            if float(np.mean(last2)) >= self.mastery_ep_ret_bar:
                return True
        if self.recent_ep_rets[-1] >= float(self.max_episode_steps) - 1.0 and self.cur_ep_steps >= min(500, self.max_episode_steps):
            return True

        # Plateau fallback for hard regimes
        if self.steps_in_regime >= DISTILL_PLATEAU_STEPS and len(self.recent_ep_rets) >= 5:
            rets5 = np.asarray(self.recent_ep_rets, dtype=np.float64)
            mean5 = float(np.mean(rets5))
            std5 = float(np.std(rets5))
            if mean5 >= self.plateau_ep_ret_bar and std5 <= 0.35 * max(mean5, 1.0):
                return True
        return False

    def _reset_regime_counters(self) -> None:
        self.steps_in_regime = 0
        self.cur_ep_steps = 0
        self.cur_ep_ret = 0.0
        self.recent_ep_rets.clear()
        self.recent_ep_lens.clear()
        self.recent_ep_falls.clear()
        self.ep_obs_buf.clear()
        self.healthy_obs_buf.clear()
        self.recent_obs_buf.clear()
        self._best_5ep_mean_regime = -1e9
        self._cur_ep_snap = None
        self._best_ep_obs.clear()
        self._best_ep_snap = None
        self._best_ep_ret_regime = -1e9
        self._best_ep_len_regime = 0
        self._best_ep_fall_regime = 1
        self._just_won_single_ep = False
        self.regime_archived = False

    def _reset_teacher_for_novel_regime(self) -> None:
        """Reset pluggable ADAPT teacher cleanly for a novel regime."""
        self.teacher.reset_for_novel_regime()
        self.ds.flush()
        self._reset_regime_counters()

    def _handle_probe_resolve(self, tel: CCruiseTelemetry, from_mode: str) -> None:
        is_trans = bool(tel.cancelled_transient == 1)
        recalled = bool(tel.recalled == 1)

        if is_trans:
            self.cancelled_transients += 1
            return

        # Ignore blacklisted archive slots for the remainder of the current regime.
        # Note: monitor.rs already hot-swapped vm/w on recalled==1, so in FULL_CRUISE/SHADOW_VERIFY
        # we MUST step back to ADAPT rather than blindly cruising on a blacklisted slot.
        if recalled and int(tel.arch_idx) in self._blacklisted_slots:
            self.blacklisted_recalls_blocked += 1
            if from_mode in ("FULL_CRUISE", "SHADOW_VERIFY"):
                self.mode = "ADAPT"
                self.jax_wakeups += 1
                self._in_monitor_probe = False
                self._wd_pending = False
                self._wd_pending_steps = 0
                self._wd_pending_meta = None
                self._shadow_awaiting_reset = False
                self._pending_distill = None
                self.distill_cooldown = 0
            return

        # Option A/C Fix 2 + collapse-aware flip gate: During ADAPT, act immediately on recall,
        # keep FULL_CRUISE sharp (confirm >= 2.3), ignore mid-climb noise (confirm < 8.0), EXCEPT
        # allow a confirmed dynamics flip (confirm >= 2.3) if 5-ep return genuinely collapsed!
        if from_mode == "ADAPT" and not recalled:
            confirm = float(tel.confirm_ratio)
            collapsed = False
            if len(self.recent_ep_rets) >= 5 and self._best_5ep_mean_regime >= 0.5 * self.plateau_ep_ret_bar:
                rec_mean = float(np.mean(self.recent_ep_rets))
                collapsed = rec_mean < 0.5 * self._best_5ep_mean_regime
            if confirm < ADAPT_HARD_MELT_CONFIRM:
                if not (collapsed and confirm >= 2.3):
                    self.adapt_ignored_spikes += 1
                    return
            elif len(self.recent_ep_rets) >= 3:
                rec_mean = float(np.mean(self.recent_ep_rets))
                degraded = (rec_mean < 25.0) or (
                    self._best_5ep_mean_regime > 0.0 and rec_mean < 0.5 * self._best_5ep_mean_regime
                )
                if not degraded:
                    self.adapt_ignored_spikes += 1
                    return

        self.melts_total += 1
        ev = {
            "step": int(self.step_count),
            "from_mode": from_mode,
            "arch_idx": int(tel.arch_idx),
            "archive_len": int(self.rt.archive_len()),
            "confirm_ratio": round(float(tel.confirm_ratio), 3),
            "cur_lin_topk": round(float(tel.cur_lin_topk), 4),
            "cur_topk": round(float(tel.cur_topk), 5),
            "best_topk": round(float(tel.best_topk), 5),
            "recalled": recalled,
            "zero_wake": bool(recalled and from_mode in ("FULL_CRUISE", "SHADOW_VERIFY")),
        }
        if len(self.melt_events) < 64:
            self.melt_events.append(ev)

        if recalled:
            slot_i = int(tel.arch_idx)
            self.recalls_total += 1
            self._last_recalled_slot = slot_i
            self._recalled_eval_window = 2 * self.watchdog_win + WATCHDOG_PROBE_GRACE_STEPS + 200
            if slot_i in self._slot_rps:
                self._promoted_rps = self._slot_rps[slot_i]
                self._promoted_falls_500 = self._slot_falls_500.get(slot_i, 0.0)
            self._shadow_awaiting_reset = False
            self._wd_pending = False
            self._wd_pending_steps = 0
            self._wd_pending_meta = None
            self._cruise_rew_win.clear()
            self._cruise_fall_win.clear()
            self._cruise_grace = self.watchdog_win
            self.regime_archived = True
            self.distill_cooldown = 0
            if from_mode in ("FULL_CRUISE", "SHADOW_VERIFY"):
                # Rust already hot-swapped (prog, consts, mon_w, obs_mu, obs_std)! JAX stays parked!
                self.zero_wake_recalls += 1
                self.last_zero_wake_flag = 1
                self.mode = "FULL_CRUISE"
                self._need_cruise_reset = True
            else:
                # Recalled while in ADAPT and archive slot already holds verified bytecode -> promote!
                if self.enable_cruise_bytecode:
                    self.mode = "FULL_CRUISE"
                    self._need_cruise_reset = True
            return

        # Genuinely novel regime -> wake ADAPT teacher immediately (cancels any pending WD wait)!
        was_parked = from_mode in ("FULL_CRUISE", "SHADOW_VERIFY")
        self.mode = "ADAPT"
        self._in_monitor_probe = False
        self._shadow_awaiting_reset = False
        self._wd_pending = False
        self._wd_pending_steps = 0
        self._wd_pending_meta = None
        self._last_recalled_slot = None
        self._recalled_eval_window = 0
        self._blacklisted_slots.clear()
        if was_parked:
            self.jax_wakeups += 1
        self._pending_distill = None
        self.distill_cooldown = 0
        self._reset_teacher_for_novel_regime()

    @staticmethod
    def _is_probe_start(tel: CCruiseTelemetry) -> bool:
        return bool(tel.melt_triggered == 1 and tel.confirm_ratio == 0.0 and tel.cur_topk == 0.0)

    @staticmethod
    def _is_probe_resolve(tel: CCruiseTelemetry) -> bool:
        return bool(tel.melt_triggered == 1 and tel.confirm_ratio > 0.0)

    # ------------------------------------------------------------------
    # Public Step Interface: `select_action(obs)` -> `observe(...)`
    # ------------------------------------------------------------------
    def select_action(self, obs: np.ndarray) -> np.ndarray:
        obs_f = np.asarray(obs, dtype=np.float32)
        self.last_step_flops = 0.0
        self.last_mode = self.mode
        self.last_zero_wake_flag = 0

        if self.mode in ("FULL_CRUISE", "SHADOW_VERIFY"):
            is_rst = bool(self.prev_done or self._need_cruise_reset)
            act_scalar, tel = self.rt.cruise_tick(obs_f, is_reset=is_rst)
            self._need_cruise_reset = False
            self.last_step_flops += self.mon_step_flops + 2.0 * float(tel.ops_used)

            if self._is_probe_start(tel):
                self._in_monitor_probe = True
            if self._is_probe_resolve(tel):
                self._in_monitor_probe = False
                self._handle_probe_resolve(tel, from_mode=self.last_mode)

            self._prev_obs_t = obs_f
            act = np.array([act_scalar], dtype=np.float32)
            self._prev_act_t = act
            return act

        # ADAPT mode (JAX APTOAgentV5 teacher)
        act = np.asarray(self.teacher.act(obs_f), dtype=np.float32)
        self.last_step_flops += float(self.teacher.last_step_flops)
        self._prev_obs_t = obs_f
        self._prev_act_t = act
        return act

    def observe(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
        truncated: bool,
    ) -> None:
        done = bool(terminated or truncated)
        is_fall = bool(terminated and not truncated)
        self.step_count += 1
        self.steps_in_regime += 1
        self.cur_ep_steps += 1
        self.cur_ep_ret += float(reward)
        if self.distill_cooldown > 0:
            self.distill_cooldown -= 1

        if self.last_mode == "FULL_CRUISE":
            self.cruise_steps += 1
            if self._cruise_grace > 0:
                self._cruise_grace -= 1
            if self._recalled_eval_window > 0:
                self._recalled_eval_window -= 1
                if self._recalled_eval_window == 0:
                    self._last_recalled_slot = None
            self._cruise_rew_win.append(float(reward))
            self._cruise_fall_win.append(1 if is_fall else 0)
            # Policy-Health Watchdog (probe-first precision!):
            # Wait up to 120 steps for DynMonitor to resolve a flip/recall before waking ADAPT.
            if self.mode == "FULL_CRUISE" and self._wd_pending:
                self._wd_pending_steps += 1
                if not self._in_monitor_probe and self._wd_pending_steps >= WATCHDOG_PROBE_GRACE_STEPS:
                    meta = self._wd_pending_meta or {}
                    self._execute_watchdog_demote(meta)
            elif (
                self.mode == "FULL_CRUISE"
                and not self._in_monitor_probe
                and self._cruise_grace == 0
                and len(self._cruise_rew_win) >= self.watchdog_win
            ):
                cur_rps = float(sum(self._cruise_rew_win)) / float(self.watchdog_win)
                falls_win = int(sum(self._cruise_fall_win))
                falls_500 = falls_win * (500.0 / float(self.watchdog_win))
                fall_cap = max(8, int(math.ceil(3.0 * self._promoted_falls_500)))
                if cur_rps < 0.65 * self._promoted_rps or falls_500 > fall_cap:
                    self._wd_pending = True
                    self._wd_pending_steps = 0
                    self._wd_pending_meta = {
                        "cur_rps": round(cur_rps, 4),
                        "promoted_rps": round(self._promoted_rps, 4),
                        "falls_500": int(round(falls_500)),
                        "fall_cap": fall_cap,
                    }

        elif self.last_mode == "SHADOW_VERIFY":
            self.shadow_steps += 1
            if self.mode == "SHADOW_VERIFY":
                self._shadow_steps_done += 1
                self._shadow_rew_sum += float(reward)
                if is_fall:
                    self._shadow_falls += 1
                if self._shadow_steps_done >= self.shadow_target_steps:
                    self._finalize_shadow_verify()

        else:
            # ADAPT step
            self.adapt_steps += 1
            self.jax_steps += 1
            # Pass `is_fall` for TD bootstrapping AND `episode_ended=done` for episode-end updates
            try:
                self.teacher.observe(obs, act, float(reward), next_obs, is_fall, episode_ended=done)
            except TypeError:
                self.teacher.observe(obs, act, float(reward), next_obs, is_fall)
            self.last_step_flops = float(self.teacher.last_step_flops)

            # Track clean episode state buffer + deterministic actor snapshot in ADAPT
            if self.cur_ep_steps == 1 or self._cur_ep_snap is None:
                self._cur_ep_snap = self._capture_actor_snap()
            elif self.cur_ep_steps in (250, 500):
                self._cur_ep_snap = self._capture_actor_snap()
            if len(self.ep_obs_buf) < 1000:
                self.ep_obs_buf.append(np.asarray(obs, dtype=np.float32))
            self.recent_obs_buf.append(np.asarray(obs, dtype=np.float32))

            # Record teacher sample (fallback pool for plateau distill)
            self.ds.push(np.asarray(obs, dtype=np.float32), np.asarray(act, dtype=np.float32))

            # Always-on Rust pure-kinematics monitor on non-terminal transitions
            if not done:
                tel = self.rt.monitor_step_direct(obs, act, next_obs)
                self.last_step_flops += self.mon_step_flops
                if self._is_probe_resolve(tel):
                    self._handle_probe_resolve(tel, from_mode="ADAPT")

        self._just_won_single_ep = False
        if done:
            ep_r = self.cur_ep_ret
            ep_l = self.cur_ep_steps
            ep_f = 1 if is_fall else 0
            self.recent_ep_rets.append(ep_r)
            self.recent_ep_lens.append(ep_l)
            self.recent_ep_falls.append(ep_f)
            if self.last_mode == "ADAPT":
                if len(self.recent_ep_rets) >= 5:
                    m5 = float(np.mean(self.recent_ep_rets))
                    if m5 > self._best_5ep_mean_regime:
                        self._best_5ep_mean_regime = m5
                if ep_r >= 0.15 * self.mastery_ep_ret_bar:
                    for ob in self.ep_obs_buf:
                        self.healthy_obs_buf.append(ob)
                if ep_r > self._best_ep_ret_regime and self._cur_ep_snap is not None:
                    self._best_ep_ret_regime = ep_r
                    self._best_ep_len_regime = ep_l
                    self._best_ep_fall_regime = ep_f
                    self._best_ep_snap = self._cur_ep_snap
                    self._best_ep_obs = list(self.ep_obs_buf)
                if ep_r >= self.mastery_ep_ret_bar:
                    self._just_won_single_ep = True
            self.ep_obs_buf.clear()
            self._cur_ep_snap = None
            self.cur_ep_steps = 0
            self.cur_ep_ret = 0.0

        self.prev_done = done

        # Enter deferred episode-aligned SHADOW_VERIFY cleanly at the start of the next episode
        if done and self._shadow_awaiting_reset and self.mode == "ADAPT":
            self._shadow_awaiting_reset = False
            self._shadow_steps_done = 0
            self._shadow_rew_sum = 0.0
            self._shadow_falls = 0
            self._shadow_fault_base = self.rt.fault_count()
            self.mode = "SHADOW_VERIFY"
            self._need_cruise_reset = True

        # Trigger non-LQR PTGE distillation if teacher cleared mastery bar
        if self._ready_to_distill():
            self._attempt_distill()

    def _execute_watchdog_demote(self, meta: Dict) -> None:
        self._wd_pending = False
        self._wd_pending_steps = 0
        self._wd_pending_meta = None
        self._shadow_awaiting_reset = False
        self.watchdog_demotions += 1
        self.jax_wakeups += 1
        self.mode = "ADAPT"
        self.distill_cooldown = DISTILL_COOLDOWN_STEPS
        self._cruise_rew_win.clear()
        self._cruise_fall_win.clear()

        blacklisted_slot: Optional[int] = None
        if self._last_recalled_slot is not None and self._recalled_eval_window > 0:
            self._blacklisted_slots.add(self._last_recalled_slot)
            blacklisted_slot = int(self._last_recalled_slot)
        self._last_recalled_slot = None
        self._recalled_eval_window = 0

        cur_rps = float(meta.get("cur_rps", 1.0))
        promoted_rps = float(meta.get("promoted_rps", 1.0))
        severe_collapse = bool(promoted_rps > 0.0 and cur_rps < 0.25 * promoted_rps)
        stale_recall_reset = bool(blacklisted_slot is not None)
        if severe_collapse or stale_recall_reset:
            self.severe_collapse_resets += 1
            self._reset_teacher_for_novel_regime()
        else:
            self._best_ep_snap = None
            self._best_ep_obs.clear()
            self._best_ep_ret_regime = -1e9
            self._best_ep_len_regime = 0
            self._best_ep_fall_regime = 1
            self._best_5ep_mean_regime = -1e9
            self._cur_ep_snap = None
            self.ep_obs_buf.clear()
            self.healthy_obs_buf.clear()
            self.recent_obs_buf.clear()
            self.recent_ep_rets.clear()
            self.recent_ep_lens.clear()
            self.recent_ep_falls.clear()
            self.ds.flush()
        if len(self.distill_events) < 64:
            ev = {
                "step": int(self.step_count),
                "event": "watchdog_demote",
                "blacklisted_slot": blacklisted_slot,
                "severe_collapse_reset": severe_collapse,
                "stale_recall_reset": stale_recall_reset,
            }
            ev.update(meta)
            self.distill_events.append(ev)

    def _attempt_distill(self) -> None:
        self.distill_attempts += 1
        use_single_win = bool(self._just_won_single_ep and self._best_ep_snap is not None and len(self._best_ep_obs) >= 250)

        # Diverse up-to-2,000-state coverage balancing winning-episode states with
        # recent recovery/swing-up states (plus TeacherDataset fallback if needed).
        ds_obs, _ = self.ds.arrays()
        rec_pool = list(self.recent_obs_buf)
        if self._best_ep_snap is not None and len(self._best_ep_obs) >= (250 if use_single_win else 200):
            win_list = list(self._best_ep_obs)[:1000]
            if len(rec_pool) > 0:
                rec_take = min(len(rec_pool), max(2000 - len(win_list), 500))
                rec_list = rec_pool[-rec_take:]
            else:
                rec_list = list(self.healthy_obs_buf)[-min(len(self.healthy_obs_buf), 1000):]
            parts = [np.stack((win_list + rec_list)[:2000], axis=0).astype(np.float32)]
            if parts[0].shape[0] < 2000 and ds_obs.shape[0] > 0:
                need = 2000 - parts[0].shape[0]
                parts.append(ds_obs[-need:].astype(np.float32))
            obs_arr = np.concatenate(parts, axis=0)[:2000].astype(np.float32)
            snap = self._best_ep_snap
        else:
            parts = []
            if len(rec_pool) > 0:
                parts.append(np.stack(rec_pool[-1000:], axis=0).astype(np.float32))
            if ds_obs.shape[0] > 0:
                parts.append(ds_obs.astype(np.float32))
            if len(self.healthy_obs_buf) > 0:
                parts.append(np.stack(list(self.healthy_obs_buf)[-1000:], axis=0).astype(np.float32))
            obs_arr = np.concatenate(parts, axis=0)[:2000].astype(np.float32) if parts else ds_obs
            snap = self.teacher.capture_actor_snap()

        # Query deterministic (noise-free) actor weights mu(s) directly (zero exploration noise!)
        det_acts = self.teacher.eval_actor_det_batch(snap, obs_arr)

        res = distill_teacher_to_bytecode(
            obs_arr, det_acts, self.act_low, self.act_high, max_nmse=0.08, seed=self.seed + self.distill_attempts
        )
        self.last_step_flops += float(res.distill_flops)

        if not res.ok:
            self.distill_cooldown = DISTILL_COOLDOWN_STEPS
            if len(self.distill_events) < 64:
                self.distill_events.append(
                    {
                        "step": int(self.step_count),
                        "event": "distill_reject",
                        "reason": res.reason,
                        "family": res.family,
                        "n_ops": res.n_ops,
                        "val_nmse": round(res.val_nmse, 5) if np.isfinite(res.val_nmse) else None,
                    }
                )
            return

        self.distill_passes += 1
        st_load = self.rt.load_bytecode(res.prog, res.consts)
        if st_load != VM_OK:
            self.distill_cooldown = DISTILL_COOLDOWN_STEPS
            return

        # Enter 500-step live SHADOW_VERIFY (teacher stays frozen in RAM, archive NOT saved yet!)
        if use_single_win and self._best_ep_len_regime > 0:
            rps = float(self._best_ep_ret_regime) / float(self._best_ep_len_regime)
            falls_500 = 500.0 * (float(self._best_ep_fall_regime) / float(self._best_ep_len_regime))
            mean_ret = float(self._best_ep_ret_regime)
        else:
            rps, falls_500, mean_ret = self._teacher_summary()
        self._pending_distill = res
        self._shadow_steps_done = 0
        self._shadow_rew_sum = 0.0
        self._shadow_falls = 0
        self._shadow_fault_base = self.rt.fault_count()
        self._shadow_teacher_rps = max(rps, 1e-4)
        self._shadow_teacher_falls_500 = falls_500
        self._shadow_teacher_ret = mean_ret
        deferred = bool(self.align_shadow_to_episode and not self.prev_done)
        if deferred:
            self._shadow_awaiting_reset = True
        else:
            self._shadow_awaiting_reset = False
            self.mode = "SHADOW_VERIFY"
            self._need_cruise_reset = True

        if len(self.distill_events) < 64:
            self.distill_events.append(
                {
                    "step": int(self.step_count),
                    "event": "distill_pass",
                    "src": "single_win" if use_single_win else "rolling",
                    "n_samples": int(obs_arr.shape[0]),
                    "family": res.family,
                    "n_ops": res.n_ops,
                    "val_r2": round(res.val_r2, 5),
                    "val_nmse": round(res.val_nmse, 5),
                    "parity_err": float(f"{res.parity_max_err:.2e}"),
                    "shadow_deferred": deferred,
                }
            )

    def _finalize_shadow_verify(self) -> None:
        shadow_rps = self._shadow_rew_sum / float(self.shadow_target_steps)
        fault_delta = self.rt.fault_count() - self._shadow_fault_base
        expected_falls = self._shadow_teacher_falls_500 * (float(self.shadow_target_steps) / 500.0)
        # Require shadow_falls == 0 when mastered teacher had 0 expected falls in shadow window
        if expected_falls <= 1e-6:
            fall_cap = 0
        else:
            fall_cap = max(1, int(math.ceil(1.5 * expected_falls)))
        rps_ok = shadow_rps >= 0.88 * self._shadow_teacher_rps
        falls_ok = self._shadow_falls <= fall_cap
        passed = bool(rps_ok and falls_ok and fault_delta == 0)

        res = self._pending_distill
        if passed and res is not None:
            self.shadow_passes += 1
            self.mode = "FULL_CRUISE"
            self._need_cruise_reset = True
            self._promoted_rps = max(shadow_rps, 1e-4)
            self._promoted_falls_500 = float(self._shadow_falls) * (500.0 / float(self.shadow_target_steps))
            self._cruise_grace = self.watchdog_win
            self._cruise_rew_win.clear()
            self._cruise_fall_win.clear()
            self._last_recalled_slot = None
            self._recalled_eval_window = 0
            self._blacklisted_slots.clear()
            self._active_prog_ops = res.n_ops
            self._active_prog_family = res.family
            saved_slot = -1
            # Only archive once per distinct regime (same-regime watchdog re-distill updates VM in-place!)
            if self.enable_archive and not self.regime_archived:
                saved_slot = self.rt.archive_save(float(self._shadow_teacher_ret))
                if int(saved_slot) >= 0:
                    self._slot_rps[int(saved_slot)] = float(self._promoted_rps)
                    self._slot_falls_500[int(saved_slot)] = float(self._promoted_falls_500)
                self.regime_archived = True
            if len(self.distill_events) < 64:
                self.distill_events.append(
                    {
                        "step": int(self.step_count),
                        "event": "shadow_promote",
                        "family": res.family,
                        "n_ops": res.n_ops,
                        "shadow_rps": round(shadow_rps, 4),
                        "shadow_falls": self._shadow_falls,
                        "fall_cap": fall_cap,
                        "saved_slot": int(saved_slot),
                        "archive_len": int(self.rt.archive_len()),
                    }
                )
        else:
            self.shadow_fails += 1
            self.mode = "ADAPT"
            self.distill_cooldown = DISTILL_COOLDOWN_STEPS
            if len(self.distill_events) < 64:
                self.distill_events.append(
                    {
                        "step": int(self.step_count),
                        "event": "shadow_reject",
                        "shadow_rps": round(shadow_rps, 4),
                        "teacher_rps": round(self._shadow_teacher_rps, 4),
                        "shadow_falls": self._shadow_falls,
                        "fall_cap": fall_cap,
                        "fault_delta": fault_delta,
                    }
                )
        self._pending_distill = None
