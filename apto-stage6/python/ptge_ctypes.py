"""Thin zero-dependency ctypes bridge to `apto_ptge_vm.dll` + Stage-2-compatible bytecode builder."""

import ctypes
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

DLL_PATH = Path(__file__).resolve().parent.parent / "rust-ptge-vm" / "target" / "release" / "apto_ptge_vm.dll"

OP_NOP = 0
OP_LOAD_CONST = 1
OP_LOAD_OBS = 2
OP_ADD = 3
OP_SUB = 4
OP_MUL = 5
OP_DIV_SAFE = 6
OP_SIN = 7
OP_COS = 8
OP_TANH = 9
OP_CLIP = 10
OP_IF_GT = 11
OP_RELU = 12
OP_ABS_MUL = 13
OP_HALT = 14

VM_OK = 0
VM_INVALID_PROGRAM = 1
VM_NON_FINITE = 2
VM_BUDGET_EXCEEDED = 3


class CInstruction(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("dst", ctypes.c_uint8),
        ("a", ctypes.c_uint8),
        ("b", ctypes.c_uint8),
        ("c", ctypes.c_uint8),
        ("d", ctypes.c_uint8),
    ]


class CCruiseTelemetry(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_uint8),
        ("melt_triggered", ctypes.c_uint8),
        ("recalled", ctypes.c_uint8),
        ("cancelled_transient", ctypes.c_uint8),
        ("arch_idx", ctypes.c_int32),
        ("ops_used", ctypes.c_uint32),
        ("fault_count", ctypes.c_uint32),
        ("confirm_ratio", ctypes.c_float),
        ("cur_lin_topk", ctypes.c_float),
        ("best_topk", ctypes.c_float),
        ("cur_topk", ctypes.c_float),
    ]


def build_non_lqr_program() -> Tuple[List[CInstruction], List[float]]:
    """Exact 49-op non-LQR control program matching Rust `build_non_lqr_benchmark_program()`."""
    consts = [
        0.0, 1.0, -1.0, 3.0, -3.0, 0.015, 8.5, 1.8, 0.65, 0.35,
        0.45, 0.22, 0.15, 0.5, 2.0, 0.05, 0.75, 0.40,
    ]
    I = CInstruction
    prog = [
        I(OP_LOAD_CONST, 4, 0, 0, 0, 0),
        I(OP_LOAD_CONST, 5, 5, 0, 0, 0),
        I(OP_LOAD_CONST, 6, 6, 0, 0, 0),
        I(OP_LOAD_CONST, 7, 7, 0, 0, 0),
        I(OP_LOAD_CONST, 8, 8, 0, 0, 0),
        I(OP_LOAD_CONST, 9, 9, 0, 0, 0),
        I(OP_LOAD_CONST, 10, 10, 0, 0, 0),
        I(OP_LOAD_CONST, 11, 11, 0, 0, 0),
        I(OP_LOAD_CONST, 12, 12, 0, 0, 0),
        I(OP_LOAD_CONST, 13, 13, 0, 0, 0),
        I(OP_LOAD_CONST, 14, 14, 0, 0, 0),
        I(OP_LOAD_CONST, 15, 15, 0, 0, 0),
        I(OP_LOAD_CONST, 16, 16, 0, 0, 0),
        I(OP_LOAD_CONST, 17, 17, 0, 0, 0),
        I(OP_LOAD_CONST, 18, 4, 0, 0, 0),
        I(OP_LOAD_CONST, 19, 3, 0, 0, 0),
        I(OP_MUL, 20, 1, 6, 0, 0),
        I(OP_MUL, 21, 3, 7, 0, 0),
        I(OP_ADD, 22, 20, 21, 0, 0),
        I(OP_MUL, 20, 0, 8, 0, 0),
        I(OP_MUL, 21, 2, 9, 0, 0),
        I(OP_ADD, 20, 20, 21, 0, 0),
        I(OP_ADD, 22, 22, 20, 0, 0),
        I(OP_SIN, 20, 1, 0, 0, 0),
        I(OP_COS, 21, 1, 0, 0, 0),
        I(OP_MUL, 23, 20, 10, 0, 0),
        I(OP_ADD, 22, 22, 23, 0, 0),
        I(OP_SUB, 23, 14, 21, 0, 0),
        I(OP_DIV_SAFE, 24, 20, 23, 0, 0),
        I(OP_MUL, 24, 24, 12, 0, 0),
        I(OP_ADD, 22, 22, 24, 0, 0),
        I(OP_ABS_MUL, 23, 3, 0, 0, 0),
        I(OP_MUL, 23, 23, 11, 0, 0),
        I(OP_ADD, 22, 22, 23, 0, 0),
        I(OP_ABS_MUL, 23, 2, 0, 0, 0),
        I(OP_MUL, 23, 23, 15, 0, 0),
        I(OP_ADD, 22, 22, 23, 0, 0),
        I(OP_MUL, 24, 22, 13, 0, 0),
        I(OP_TANH, 24, 24, 0, 0, 0),
        I(OP_MUL, 25, 24, 19, 0, 0),
        I(OP_RELU, 26, 21, 0, 0, 0),
        I(OP_IF_GT, 26, 26, 13, 16, 17),
        I(OP_MUL, 25, 25, 26, 0, 0),
        I(OP_ABS_MUL, 27, 1, 0, 0, 0),
        I(OP_IF_GT, 27, 27, 5, 25, 22),
        I(OP_TANH, 24, 27, 0, 0, 0),
        I(OP_MUL, 24, 24, 19, 0, 0),
        I(OP_CLIP, 28, 24, 18, 19, 0),
        I(OP_HALT, 0, 0, 0, 0, 0),
    ]
    return prog, consts


def py_ref_non_lqr(obs: Sequence[float]) -> float:
    """Exact Python float32-compatible reference for `build_non_lqr_program()`."""
    x, th, xd, thd = [float(obs[i]) for i in range(4)]
    u_lin = th * 8.5 + thd * 1.8 + x * 0.65 + xd * 0.35
    s, c = float(np.sin(th)), float(np.cos(th))
    den = 2.0 - c
    div_t = 0.0 if abs(den) < 1e-6 else s / den
    u = u_lin + 0.45 * s + 0.15 * div_t + 0.22 * (thd * abs(thd)) + 0.05 * (xd * abs(xd))
    sm = 3.0 * float(np.tanh(0.5 * u))
    gain = 0.75 if max(0.0, c) > 0.5 else 0.40
    sm *= gain
    sel = sm if (th * abs(th)) > 0.015 else u
    return float(np.clip(3.0 * float(np.tanh(sel)), -3.0, 3.0))


class RustPtgeRuntime:
    def __init__(self, obs_dim: int = 4, act_dim: int = 1, seed: int = 42, dll_path: Path = DLL_PATH):
        if not dll_path.exists():
            raise FileNotFoundError(f"Missing Rust DLL: {dll_path}")
        lib = ctypes.CDLL(str(dll_path))
        self._lib = lib
        lib.apto_s6_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64]
        lib.apto_s6_create.restype = ctypes.c_void_p
        lib.apto_s6_destroy.argtypes = [ctypes.c_void_p]
        lib.apto_s6_destroy.restype = None
        lib.apto_s6_load_bytecode.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(CInstruction),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
        ]
        lib.apto_s6_load_bytecode.restype = ctypes.c_uint8
        lib.apto_s6_eval_vm_only.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.apto_s6_eval_vm_only.restype = ctypes.c_uint8
        lib.apto_s6_cruise_tick.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint8,
            ctypes.POINTER(CCruiseTelemetry),
        ]
        lib.apto_s6_cruise_tick.restype = ctypes.c_uint8
        lib.apto_s6_archive_save.argtypes = [ctypes.c_void_p, ctypes.c_float]
        lib.apto_s6_archive_save.restype = ctypes.c_int32
        lib.apto_s6_get_archive_len.argtypes = [ctypes.c_void_p]
        lib.apto_s6_get_archive_len.restype = ctypes.c_uint32
        lib.apto_s6_monitor_step_direct.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(CCruiseTelemetry),
        ]
        lib.apto_s6_monitor_step_direct.restype = ctypes.c_uint8
        lib.apto_s6_get_fault_count.argtypes = [ctypes.c_void_p]
        lib.apto_s6_get_fault_count.restype = ctypes.c_uint32

        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self._ptr = lib.apto_s6_create(self.obs_dim, self.act_dim, int(seed))
        if not self._ptr:
            raise MemoryError("apto_s6_create returned NULL")
        # Pre-allocated reusable C arrays (zero per-tick heap alloc on Python side!)
        self._obs_buf = (ctypes.c_float * self.obs_dim)()
        self._act_buf = (ctypes.c_float * self.act_dim)()
        self._tel = CCruiseTelemetry()
        self._ops_out = ctypes.c_uint32(0)

    def close(self) -> None:
        if self._ptr:
            self._lib.apto_s6_destroy(self._ptr)
            self._ptr = None

    def __del__(self):
        self.close()

    def load_bytecode(self, prog: Sequence[CInstruction], consts: Sequence[float]) -> int:
        p_arr = (CInstruction * max(1, len(prog)))(*prog) if prog else None
        c_arr = (ctypes.c_float * max(1, len(consts)))(*[float(x) for x in consts]) if consts else None
        return int(self._lib.apto_s6_load_bytecode(self._ptr, p_arr, len(prog), c_arr, len(consts)))

    def eval_vm_only(self, obs: Sequence[float]) -> Tuple[int, float, int]:
        for i in range(self.obs_dim):
            self._obs_buf[i] = float(obs[i])
        st = int(
            self._lib.apto_s6_eval_vm_only(
                self._ptr, self._obs_buf, self.obs_dim, self._act_buf, self.act_dim, ctypes.byref(self._ops_out)
            )
        )
        return st, float(self._act_buf[0]), int(self._ops_out.value)

    def cruise_tick(self, obs: Sequence[float], is_reset: bool = False) -> Tuple[float, CCruiseTelemetry]:
        for i in range(self.obs_dim):
            self._obs_buf[i] = float(obs[i])
        self._lib.apto_s6_cruise_tick(
            self._ptr, self._obs_buf, self.obs_dim, self._act_buf, self.act_dim,
            1 if is_reset else 0, ctypes.byref(self._tel),
        )
        return float(self._act_buf[0]), self._tel

    def archive_save(self, recent_ep_ret: float) -> int:
        return int(self._lib.apto_s6_archive_save(self._ptr, float(recent_ep_ret)))

    def archive_len(self) -> int:
        return int(self._lib.apto_s6_get_archive_len(self._ptr))

    def monitor_step_direct(self, s: Sequence[float], a: Sequence[float], sn: Sequence[float]) -> CCruiseTelemetry:
        sb = (ctypes.c_float * self.obs_dim)(*[float(x) for x in s])
        ab = (ctypes.c_float * self.act_dim)(*[float(x) for x in a])
        snb = (ctypes.c_float * self.obs_dim)(*[float(x) for x in sn])
        tel = CCruiseTelemetry()
        self._lib.apto_s6_monitor_step_direct(self._ptr, sb, ab, snb, ctypes.byref(tel))
        return tel

    def fault_count(self) -> int:
        return int(self._lib.apto_s6_get_fault_count(self._ptr))
