r"""Unit Tests for the Rust PTGE Bytecode VM and Monitor (`apto-stage6/`)."""

import json
from pathlib import Path
import sys

import numpy as np

_STAGE6_ROOT = Path(__file__).resolve().parent.parent
_AGI_ROOT = _STAGE6_ROOT.parent
sys.path.insert(0, str(_STAGE6_ROOT / "python"))

from ptge_ctypes import (
    CInstruction,
    OP_DIV_SAFE,
    OP_HALT,
    OP_LOAD_CONST,
    OP_MUL,
    OP_NOP,
    RustPtgeRuntime,
    VM_INVALID_PROGRAM,
    VM_NON_FINITE,
    VM_OK,
    build_non_lqr_program,
    py_ref_non_lqr,
)


def test_non_lqr_bytecode_matches_python_reference():
    rt = RustPtgeRuntime(obs_dim=4, act_dim=1, seed=42)
    prog, consts = build_non_lqr_program()
    assert len(prog) == 49
    assert rt.load_bytecode(prog, consts) == VM_OK

    rng = np.random.default_rng(123)
    max_err = 0.0
    for _ in range(50):
        obs = rng.uniform(-1.5, 1.5, size=4).astype(np.float32)
        st, act_rs, ops = rt.eval_vm_only(obs)
        assert st == VM_OK
        assert ops <= 128
        act_py = py_ref_non_lqr(obs)
        max_err = max(max_err, abs(act_rs - act_py))
    rt.close()
    print(f"\n[Non-LQR parity] max_err={max_err:.2e}")
    assert max_err < 1e-5


def test_instruction_budget_div_safe_and_nan_inf_guards():
    rt = RustPtgeRuntime(obs_dim=4, act_dim=1, seed=0)

    # Oversized (> 128) rejected at load time
    oversized = [CInstruction(OP_NOP, 0, 0, 0, 0, 0)] * 129
    assert rt.load_bytecode(oversized, []) == VM_INVALID_PROGRAM

    # Invalid opcode rejected
    assert rt.load_bytecode([CInstruction(255, 0, 0, 0, 0, 0)], []) == VM_INVALID_PROGRAM

    # OOB register rejected
    assert rt.load_bytecode([CInstruction(OP_LOAD_CONST, 99, 0, 0, 0, 0)], [1.0]) == VM_INVALID_PROGRAM

    # DIV_SAFE(10.0, 0.0) -> 0.0 (no NaN)
    prog_div = [
        CInstruction(OP_LOAD_CONST, 4, 0, 0, 0, 0),
        CInstruction(OP_LOAD_CONST, 5, 1, 0, 0, 0),
        CInstruction(OP_DIV_SAFE, 28, 4, 5, 0, 0),
        CInstruction(OP_HALT, 0, 0, 0, 0, 0),
    ]
    assert rt.load_bytecode(prog_div, [10.0, 0.0]) == VM_OK
    st, act, _ = rt.eval_vm_only([0.0, 0.0, 0.0, 0.0])
    assert st == VM_OK and act == 0.0

    # Overflow 1e30 * 1e30 -> NonFinite, output zeroed, fault_count incremented
    prog_ovf = [
        CInstruction(OP_LOAD_CONST, 4, 0, 0, 0, 0),
        CInstruction(OP_MUL, 28, 4, 4, 0, 0),
        CInstruction(OP_HALT, 0, 0, 0, 0, 0),
    ]
    assert rt.load_bytecode(prog_ovf, [1e30]) == VM_OK
    st_ovf, act_ovf, _ = rt.eval_vm_only([0.0, 0.0, 0.0, 0.0])
    assert st_ovf == VM_NON_FINITE and act_ovf == 0.0
    assert rt.fault_count() == 1

    # NaN input -> NonFinite, output zeroed
    st_nan, act_nan, _ = rt.eval_vm_only([float("nan"), 0.0, 0.0, 0.0])
    assert st_nan == VM_NON_FINITE and act_nan == 0.0
    assert rt.fault_count() == 2
    rt.close()


def test_decoupled_monitor_archive_hotswap_and_stationary():
    rt = RustPtgeRuntime(obs_dim=4, act_dim=1, seed=42)
    prog_a, consts_a = build_non_lqr_program()
    assert rt.load_bytecode(prog_a, consts_a) == VM_OK

    # Train monitor on stationary synthetic kinematics: s_{t+1} = s_t + 0.05*a
    rng = np.random.default_rng(7)
    s = np.zeros(4, dtype=np.float32)
    for t in range(1400):
        a = rng.uniform(-1.0, 1.0, size=1).astype(np.float32)
        sn = np.clip(s * 0.9 + np.array([0.02, 0.08, 0.15, 0.20], dtype=np.float32) * a[0], -2.0, 2.0)
        tel = rt.monitor_step_direct(s, a, sn)
        assert tel.cancelled_transient == 0 or tel.recalled == 0
        s = sn if (t % 200 != 0) else np.zeros(4, dtype=np.float32)
    # Save healthy Regime A snapshot (includes full bytecode program!)
    slot_idx = rt.archive_save(recent_ep_ret=500.0)
    assert slot_idx == 0 and rt.archive_len() == 1

    # Load a distinct Regime B bytecode program (constant output -1.0) & mutate monitor on inverted physics
    prog_b = [
        CInstruction(OP_LOAD_CONST, 28, 0, 0, 0, 0),
        CInstruction(OP_HALT, 0, 0, 0, 0, 0),
    ]
    assert rt.load_bytecode(prog_b, [-1.0]) == VM_OK
    for t in range(400):
        a = rng.uniform(-1.0, 1.0, size=1).astype(np.float32)
        sn = np.clip(s * 0.9 - np.array([0.02, 0.08, 0.15, 0.20], dtype=np.float32) * a[0], -2.0, 2.0)
        tel = rt.monitor_step_direct(s, a, sn)
        s = sn

    # Return abruptly to Regime A -> monitor must trigger AND hot-swap bytecode back to prog_a!
    recalled = False
    for _ in range(120):
        a = rng.uniform(-1.0, 1.0, size=1).astype(np.float32)
        sn = np.clip(s * 0.9 + np.array([0.02, 0.08, 0.15, 0.20], dtype=np.float32) * a[0], -2.0, 2.0)
        tel = rt.monitor_step_direct(s, a, sn)
        if tel.recalled == 1 and tel.arch_idx == 0:
            recalled = True
            break
        s = sn
    # Verify active VM bytecode hot-swapped back to prog_a (NOT constant -1.0!)
    st, out_val, ops = rt.eval_vm_only([0.1, 0.2, 0.0, 0.1])
    rt.close()
    print(f"[Monitor+Archive hot-swap] recalled={recalled} out_val={out_val:.4f} ops={ops}")
    assert recalled
    assert st == VM_OK and ops == 49 and abs(out_val - py_ref_non_lqr([0.1, 0.2, 0.0, 0.1])) < 1e-5


def test_audit_jsonl_crossover_and_zero_leaks():
    """Verify 100k audit artifact (if generated) clears marginal_cpu_s < 2.0s, tf <= 1.25, ActivePIDs == 0."""
    audit_path = _AGI_ROOT / "telemetry" / "stage6_0_audit.jsonl"
    if not audit_path.exists():
        print("[Audit JSONL] not yet generated (run bench_stage6_0.py)")
        return
    rows = [json.loads(l) for l in audit_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 5
    assert max(r["active_procs_after_exit"] for r in rows) == 0
    paired = [r for r in rows if r["mode"] == "Py_ctypes_Plus_Env_100k"][0]
    print(f"[Audit JSONL] marginal_cpu_s={paired['marginal_cpu_s']:.3f}s tf={paired['thread_factor']:.3f}")
    assert paired["marginal_cpu_s"] < 2.0
    assert paired["thread_factor"] <= 1.25
