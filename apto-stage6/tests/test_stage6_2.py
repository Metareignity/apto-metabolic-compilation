r"""Verification Suite for Track 2 and the OS Fault Sandbox (`apto-stage6/`)."""

import json
from pathlib import Path
import sys

_STAGE6_PY = Path(__file__).resolve().parent.parent / "python"
_AGI_ROOT = _STAGE6_PY.parent.parent
sys.path.insert(0, str(_STAGE6_PY))

from hybrid_env_v6 import make_hybrid_env_v6


def test_pillar2_tier2_fault_soak_artifact():
    p = _AGI_ROOT / "telemetry" / "stage6_2_fault_soak.jsonl"
    assert p.exists(), "Missing stage6_2_fault_soak.jsonl"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    faults = [r for r in rows if r["record"] == "fault"]
    summary = [r for r in rows if r["record"] == "summary"][0]
    assert len(faults) == 20
    assert summary["total_contained"] == 20
    assert summary["containment_rate"] == 1.0
    assert summary["host_crashes"] == 0
    assert summary["max_host_rss_delta_kb"] < 1024
    assert summary["active_pids_after_exit"] == 0

    tiers = {r["fault_class"]: r["tier"] for r in faults}
    assert tiers["access_violation"] == "tier2_os"
    assert tiers["infinite_loop"] == "tier2_os"
    assert tiers["ram_bomb"] == "tier2_os"
    assert tiers["nan_inject"] == "tier1_vm"
    codes = {r["fault_class"]: r["exit_code_hex"] for r in faults}
    assert codes["access_violation"] == "0xC0000005"
    assert codes["infinite_loop"] == "0xDEADC0DE"
    assert codes["ram_bomb"] == "0xC0000017"
    assert codes["nan_inject"] == "0x00000002"


def test_track2_env_zero_oracle_info_and_bounds():
    env, spec = make_hybrid_env_v6(seed=0, continual=True)
    assert spec.total_steps == 100_000
    assert spec.flip_steps == [20_000, 35_000, 50_000, 65_000, 80_000]
    obs, info = env.reset(seed=0)
    assert obs.shape == (2,) and info == {}
    for _ in range(10):
        obs, _r, te, tr, info = env.step([0.5])
        assert info == {}
        if te or tr:
            obs, info = env.reset()
            assert info == {}
    env.close()

    bp = _AGI_ROOT / "telemetry" / "stage6_2_track2_bounds.json"
    assert bp.exists(), "Missing stage6_2_track2_bounds.json"
    b = json.loads(bp.read_text(encoding="utf-8"))
    assert b["lqr_impossible_pass"] is True
    assert b["raw_lqr_ratio"] < 0.45 and b["norm_lqr_ratio"] < 0.45
    assert b["ppo_learnable_pass"] is True


def test_track2_smoke_non_lqr_distillation_and_zero_leaks():
    sp = _AGI_ROOT / "telemetry" / "stage6_2_track2_smoke.jsonl"
    if not sp.exists():
        return
    rows = [json.loads(l) for l in sp.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 6
    assert max(r["active_procs_after_exit"] for r in rows) == 0
    v6 = [r for r in rows if r["agent"] == "APTO-v6"][0]
    proms = [d for d in v6.get("distill_events", []) if d.get("event") == "shadow_promote"]
    assert len(proms) >= 1, "expected APTO-v6 to crystallize at least one non-LQR program"
    assert any(d["family"] != "linear" and d["n_ops"] <= 128 for d in proms)


def test_recall_blacklist_severe_reset_and_aligned_shadow():
    import numpy as np
    from apto_agent_v6 import APTOAgentV6
    from ptge_ctypes import CCruiseTelemetry

    class _DummyTeacher:
        def __init__(self):
            self.resets = 0
            self.last_step_flops = 10.0

        def act(self, obs):
            return np.zeros(1, dtype=np.float32)

        def observe(self, obs, act, reward, next_obs, done, episode_ended=False):
            pass

        def reset_for_novel_regime(self):
            self.resets += 1

        def capture_actor_snap(self):
            return {}

        def eval_actor_det_batch(self, snap, obs_arr):
            return np.zeros((obs_arr.shape[0], 1), dtype=np.float32)

    tchr = _DummyTeacher()
    ag = APTOAgentV6(
        obs_dim=2, act_dim=1,
        act_low=np.array([-2.0], dtype=np.float32),
        act_high=np.array([2.0], dtype=np.float32),
        max_episode_steps=200, seed=0,
        teacher=tchr,
        shadow_steps=600,
        align_shadow_to_episode=True,
    )
    try:
        # 1) Simulate recall of slot 0 from ADAPT -> enters FULL_CRUISE with eval window
        tel_rec = CCruiseTelemetry(
            melt_triggered=1, recalled=1, cancelled_transient=0,
            arch_idx=0, confirm_ratio=4.0, cur_lin_topk=0.4, cur_topk=0.5, best_topk=0.05,
        )
        ag._handle_probe_resolve(tel_rec, from_mode="ADAPT")
        assert ag.mode == "FULL_CRUISE"
        assert ag._last_recalled_slot == 0 and ag._recalled_eval_window > 0

        # 2) Watchdog demotes with severe collapse (< 0.25 * promoted_rps) -> blacklists slot 0 + resets teacher
        ag.steps_in_regime = 700
        ag._execute_watchdog_demote({"cur_rps": -0.04, "promoted_rps": 1.0, "falls_500": 0, "fall_cap": 8})
        assert ag.mode == "ADAPT"
        assert 0 in ag._blacklisted_slots
        assert ag.severe_collapse_resets == 1
        assert tchr.resets == 1
        assert ag.steps_in_regime == 0

        # 3) Subsequent recall of blacklisted slot 0 is blocked (in ADAPT stays ADAPT, in FULL_CRUISE wakes ADAPT)
        ag._handle_probe_resolve(tel_rec, from_mode="ADAPT")
        assert ag.mode == "ADAPT"
        assert ag.blacklisted_recalls_blocked == 1
        ag.mode = "FULL_CRUISE"
        ag._handle_probe_resolve(tel_rec, from_mode="FULL_CRUISE")
        assert ag.mode == "ADAPT"
        assert ag.blacklisted_recalls_blocked == 2

        # 4) Novel melt clears blacklist
        tel_nov = CCruiseTelemetry(
            melt_triggered=1, recalled=0, cancelled_transient=0,
            arch_idx=-1, confirm_ratio=9.5, cur_lin_topk=0.9, cur_topk=0.9, best_topk=0.9,
        )
        ag._handle_probe_resolve(tel_nov, from_mode="ADAPT")
        assert len(ag._blacklisted_slots) == 0
        assert tchr.resets == 2

        # 5) Episode-aligned SHADOW_VERIFY waits for done==True before starting counter
        ag.shadow_target_steps = 600
        ag.prev_done = False
        ag._shadow_awaiting_reset = True
        z = np.zeros(2, dtype=np.float32)
        a = np.zeros(1, dtype=np.float32)
        ag.last_mode = "ADAPT"
        ag.observe(z, a, 1.0, z, terminated=False, truncated=False)
        assert ag.mode == "ADAPT" and ag._shadow_awaiting_reset is True
        ag.observe(z, a, 1.0, z, terminated=False, truncated=True)
        assert ag.mode == "SHADOW_VERIFY" and ag._shadow_awaiting_reset is False
        assert ag._shadow_steps_done == 0
    finally:
        ag.close()


def test_family_d_compact_tanh_mlp_accuracy_bounds_and_fuzz():
    import numpy as np
    from ptge_distiller import (
        MAX_CONSTS,
        MAX_OPS,
        OUT_REG_BASE,
        _compile_compact_mlp_candidate,
        _fit_compact_tanh_mlp,
        _verify_and_fuzz_bytecode,
    )

    rng = np.random.default_rng(123)
    obs = np.column_stack([
        rng.uniform(-np.pi, np.pi, size=1600),
        rng.uniform(-4.0, 4.0, size=1600),
    ]).astype(np.float32)
    # Smooth strongly nonlinear 2-D policy with phase coupling & saturation
    z = 1.8 * np.sin(obs[:, 0]) + 0.55 * obs[:, 1] * np.cos(0.7 * obs[:, 0]) - 0.35 * np.tanh(obs[:, 1])
    act = (2.0 * np.tanh(z)).reshape(-1, 1).astype(np.float32)
    lo, hi = -2.0, 2.0

    obs_tr, y_tr = obs[:1280], act[:1280, 0].astype(np.float64)
    obs_va, y_va = obs[1280:], act[1280:, 0].astype(np.float64)
    W1_f, b1_f, w2, b2, half_m, mid_m, pred_va = _fit_compact_tanh_mlp(
        obs_tr, y_tr, obs_va, y_va, lo, hi, hidden=7, seed=13
    )
    r2 = 1.0 - float(np.mean((pred_va - y_va) ** 2)) / max(float(np.var(y_va)), 1e-6)
    comp = _compile_compact_mlp_candidate(2, W1_f, b1_f, w2, b2, half_m, mid_m, lo, hi)
    assert comp is not None, "Family D failed to compile within MAX_CONSTS/MAX_OPS"
    prog, consts = comp
    assert len(prog) <= MAX_OPS
    assert len(consts) <= MAX_CONSTS
    assert all(ins.dst <= OUT_REG_BASE for ins in prog)
    assert r2 >= 0.99, f"expected R2 >= 0.99, got {r2:.5f}"

    ok_fz, max_err, ext_faults, nan_ok, reason = _verify_and_fuzz_bytecode(2, 1, prog, consts, obs_va, lo, hi)
    assert ok_fz, f"fuzz failed: {reason}"
    assert max_err < 1e-4
    assert ext_faults == 0
    assert nan_ok is True
    print(f"[Family D compact_tanh_mlp] ops={len(prog)} consts={len(consts)} R2={r2:.5f} parity={max_err:.2e}")


def test_per_slot_rps_restore_and_unconditional_stale_recall_reset():
    import numpy as np
    from apto_agent_v6 import APTOAgentV6
    from ptge_ctypes import CCruiseTelemetry

    class _DummyTeacher:
        def __init__(self):
            self.resets = 0
            self.last_step_flops = 10.0

        def act(self, obs):
            return np.zeros(1, dtype=np.float32)

        def observe(self, obs, act, reward, next_obs, done, episode_ended=False):
            pass

        def reset_for_novel_regime(self):
            self.resets += 1

        def capture_actor_snap(self):
            return {}

        def eval_actor_det_batch(self, snap, obs_arr):
            return np.zeros((obs_arr.shape[0], 1), dtype=np.float32)

    tchr = _DummyTeacher()
    ag = APTOAgentV6(
        obs_dim=2, act_dim=1,
        act_low=np.array([-2.0], dtype=np.float32),
        act_high=np.array([2.0], dtype=np.float32),
        max_episode_steps=200, seed=0,
        teacher=tchr,
    )
    try:
        # Simulate slot 0 (0.82 rps, 0 falls) and slot 1 (1.06 rps, 2 falls)
        ag._slot_rps[0] = 0.82
        ag._slot_falls_500[0] = 0.0
        ag._slot_rps[1] = 1.06
        ag._slot_falls_500[1] = 2.0
        ag._promoted_rps = 1.06
        ag._promoted_falls_500 = 2.0

        # (a) Recalling slot 0 from FULL_CRUISE restores slot 0's own baseline (0.82, 0.0)
        tel_rec0 = CCruiseTelemetry(
            melt_triggered=1, recalled=1, cancelled_transient=0,
            arch_idx=0, confirm_ratio=3.5, cur_lin_topk=0.22, cur_topk=0.22, best_topk=0.05,
        )
        ag._handle_probe_resolve(tel_rec0, from_mode="FULL_CRUISE")
        assert abs(ag._promoted_rps - 0.82) < 1e-6
        assert abs(ag._promoted_falls_500 - 0.0) < 1e-6
        assert ag._last_recalled_slot == 0 and ag._recalled_eval_window > 0

        # (b) Watchdog demoting freshly recalled slot 0 unconditionally resets stale teacher
        # even when cur_rps (0.35) > 0.25 * promoted_rps (0.205)!
        ag._execute_watchdog_demote({"cur_rps": 0.35, "promoted_rps": 0.82, "falls_500": 0, "fall_cap": 8})
        assert 0 in ag._blacklisted_slots
        assert tchr.resets == 1
        assert ag.steps_in_regime == 0
    finally:
        ag.close()
