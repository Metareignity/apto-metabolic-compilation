"""General Non-LQR PTGE Bytecode Distiller (reusable for M6.2 Track 2).

Compiles compact acyclic programs targeting the full `vm.rs` instruction set:
`ADD, SUB, MUL, DIV_SAFE, SIN, COS, TANH, RELU, ABS_MUL, IF_GT, CLIP, HALT`.

Features:
- Strictly zero env-specific equations or hardcoded gains.
- Bounded `TeacherDataset(capacity=2048)` ring buffer (`O(1)` RAM).
- Three candidate families compared on an 80/20 held-out split:
  - `linear_tanh`: sparse linear basis + optional `tanh` + `clip`
  - `nonlinear_stlsq`: sparse linear + `sin/cos/abs_mul/relu/cross` + optional `tanh` + `clip`
  - `piecewise_ifgt`: shallow 1-split branchless `IF_GT` tree over top-2 variance/residual features
- Explicit scratch-register allocator respecting `OUT_REG_BASE = 28` and `MAX_OPS = 128`,
  `MAX_CONSTS = 32` (reuses `acc, tmp_a, tmp_b, tmp_c` so multi-term programs fit even on `obs_dim=11`).
- Offline Shadow + Adversarial Fuzz Gate run on a **disposable** `RustPtgeRuntime` handle so
  intentional `NaN`/`Inf` fuzzing never pollutes the live runtime's fault counter.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ptge_ctypes import (
    CInstruction,
    OP_ABS_MUL,
    OP_ADD,
    OP_CLIP,
    OP_COS,
    OP_DIV_SAFE,
    OP_HALT,
    OP_IF_GT,
    OP_LOAD_CONST,
    OP_LOAD_OBS,
    OP_MUL,
    OP_NOP,
    OP_RELU,
    OP_SIN,
    OP_SUB,
    OP_TANH,
    RustPtgeRuntime,
    VM_NON_FINITE,
    VM_OK,
)

MAX_OPS = 128
MAX_REGS = 32
MAX_CONSTS = 32
OUT_REG_BASE = 28


class TeacherDataset:
    """Fixed-capacity ring buffer of `(obs, act)` teacher samples (strict O(1) RAM)."""

    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 2048):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.act = np.zeros((self.capacity, self.act_dim), dtype=np.float32)
        self.cursor = 0
        self.count = 0

    def push(self, obs: np.ndarray, act: np.ndarray) -> None:
        i = self.cursor
        self.obs[i] = obs
        self.act[i] = act
        self.cursor = (i + 1) % self.capacity
        self.count = min(self.count + 1, self.capacity)

    def flush(self) -> None:
        self.cursor = 0
        self.count = 0

    def arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.count < self.capacity:
            return self.obs[: self.count].copy(), self.act[: self.count].copy()
        return self.obs.copy(), self.act.copy()


@dataclass(frozen=True)
class FeatureAtom:
    kind: str  # "lin", "sin", "cos", "absmul", "relu", "cross"
    i: int
    j: int = -1


@dataclass
class DistillResult:
    ok: bool
    reason: str
    family: str = ""
    prog: List[CInstruction] = None  # type: ignore[assignment]
    consts: List[float] = None  # type: ignore[assignment]
    n_ops: int = 0
    val_mse: float = float("inf")
    val_nmse: float = float("inf")
    val_r2: float = -1.0
    parity_max_err: float = float("inf")
    fuzz_extreme_faults: int = -1
    fuzz_nan_safe: bool = False
    distill_flops: float = 0.0

    def __post_init__(self):
        if self.prog is None:
            self.prog = []
        if self.consts is None:
            self.consts = []


def _eval_atom(obs: np.ndarray, atom: FeatureAtom) -> np.ndarray:
    xi = obs[:, atom.i]
    if atom.kind == "lin":
        return xi
    if atom.kind == "sin":
        return np.sin(xi)
    if atom.kind == "cos":
        return np.cos(xi)
    if atom.kind == "absmul":
        return xi * np.abs(xi)
    if atom.kind == "relu":
        return np.maximum(xi, 0.0)
    if atom.kind == "cross":
        return xi * obs[:, atom.j]
    raise ValueError(f"Unknown atom kind: {atom.kind}")


def _build_feature_bank(obs: np.ndarray, include_nonlinear: bool) -> List[FeatureAtom]:
    d = obs.shape[1]
    atoms: List[FeatureAtom] = [FeatureAtom("lin", i) for i in range(d)]
    if not include_nonlinear:
        return atoms
    for i in range(d):
        atoms.append(FeatureAtom("sin", i))
        atoms.append(FeatureAtom("cos", i))
        atoms.append(FeatureAtom("absmul", i))
        atoms.append(FeatureAtom("relu", i))
    # Cap cross terms to top-4 highest-variance pairs (strictly bounded search)
    stds = np.std(obs, axis=0)
    top_dims = np.argsort(-stds)[: min(d, 4)]
    added = 0
    for a_idx in range(len(top_dims)):
        for b_idx in range(a_idx + 1, len(top_dims)):
            atoms.append(FeatureAtom("cross", int(top_dims[a_idx]), int(top_dims[b_idx])))
            added += 1
            if added >= 4:
                return atoms
    return atoms


def _design_matrix(obs: np.ndarray, atoms: Sequence[FeatureAtom]) -> np.ndarray:
    cols = [_eval_atom(obs, a) for a in atoms]
    return np.stack(cols, axis=1).astype(np.float64)


def _fit_stlsq_ridge(
    X: np.ndarray,
    y: np.ndarray,
    max_terms: int,
    ridge: float = 1e-3,
    n_iters: int = 3,
) -> Tuple[np.ndarray, float]:
    """Bounded STLSQ ridge fit with intercept returning `(weights, bias)`."""
    n, p = X.shape
    if n < 8 or p == 0:
        return np.zeros((p,), dtype=np.float64), float(np.mean(y)) if n > 0 else 0.0
    x_mu = np.mean(X, axis=0)
    y_mu = float(np.mean(y))
    Xc = X - x_mu
    yc = y - y_mu
    scales = np.std(Xc, axis=0)
    valid = scales > 1e-7
    active = valid.copy()

    w = np.zeros((p,), dtype=np.float64)
    for _ in range(n_iters):
        idx = np.where(active)[0]
        if idx.size == 0:
            w[:] = 0.0
            break
        Xs = Xc[:, idx]
        A = Xs.T @ Xs + ridge * n * np.eye(idx.size, dtype=np.float64)
        rhs = Xs.T @ yc
        try:
            wi = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            wi = np.linalg.lstsq(A, rhs, rcond=None)[0]
        w[:] = 0.0
        w[idx] = wi
        # Keep top `max_terms` by standardized contribution `|w_k| * scale_k`
        contrib = np.abs(w) * np.where(valid, scales, 0.0)
        mx = float(np.max(contrib)) if contrib.size > 0 else 0.0
        if mx <= 1e-12:
            w[:] = 0.0
            break
        if np.count_nonzero(contrib > 0.0) > max_terms:
            top = np.argsort(-contrib)[:max_terms]
            new_act = np.zeros((p,), dtype=bool)
            new_act[top] = True
            active = new_act & valid
        else:
            active = valid & (contrib >= 1e-3 * mx)
        if not np.any(active):
            break

    # Final refit on exact active support
    idx = np.where(active)[0]
    w_final = np.zeros((p,), dtype=np.float64)
    if idx.size > 0:
        Xs = Xc[:, idx]
        A = Xs.T @ Xs + ridge * n * np.eye(idx.size, dtype=np.float64)
        try:
            w_final[idx] = np.linalg.solve(A, Xs.T @ yc)
        except np.linalg.LinAlgError:
            w_final[idx] = np.linalg.lstsq(A, Xs.T @ yc, rcond=None)[0]
    bias = y_mu - float(x_mu @ w_final)
    return w_final, float(bias)


def _fit_single_output_link(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    act_lo: float,
    act_hi: float,
    max_terms: int,
    use_tanh: bool,
) -> Tuple[np.ndarray, float, float, float, np.ndarray]:
    if not use_tanh:
        w, b = _fit_stlsq_ridge(X_tr, y_tr, max_terms=max_terms)
        pred_va = np.clip(X_va @ w + b, act_lo, act_hi)
        return w, b, 1.0, 0.0, pred_va

    # Inverse-tanh target link centered on `[act_lo, act_hi]` (captures smooth policy saturation!)
    mid = 0.5 * (act_lo + act_hi)
    half = max(0.5 * (act_hi - act_lo), 1e-4)
    yn = np.clip((y_tr - mid) / half, -0.97, 0.97)
    yt = np.arctanh(yn)
    w, b = _fit_stlsq_ridge(X_tr, yt, max_terms=max_terms)
    pred_va = np.clip(mid + half * np.tanh(X_va @ w + b), act_lo, act_hi)
    return w, b, half, mid, pred_va


def _eval_prog_py(prog: Sequence[CInstruction], consts: Sequence[float], obs: np.ndarray, act_dim: int) -> np.ndarray:
    """Exact float32-compatible Python mirror of `vm.rs::PtgeVm::eval()`."""
    regs = np.zeros((MAX_REGS,), dtype=np.float32)
    od = min(len(obs), OUT_REG_BASE)
    for i in range(od):
        regs[i] = np.float32(obs[i])
    c_arr = [np.float32(x) for x in consts]
    for ins in prog:
        op, dst, a, b, c, d = ins.op, ins.dst, ins.a, ins.b, ins.c, ins.d
        if op == OP_NOP:
            continue
        if op == OP_HALT:
            break
        if op == OP_LOAD_CONST:
            regs[dst] = c_arr[a]
        elif op == OP_LOAD_OBS:
            regs[dst] = regs[a]
        elif op == OP_ADD:
            regs[dst] = np.float32(regs[a] + regs[b])
        elif op == OP_SUB:
            regs[dst] = np.float32(regs[a] - regs[b])
        elif op == OP_MUL:
            regs[dst] = np.float32(regs[a] * regs[b])
        elif op == OP_DIV_SAFE:
            den = float(regs[b])
            regs[dst] = np.float32(0.0 if abs(den) < 1e-6 else float(regs[a]) / den)
        elif op == OP_SIN:
            regs[dst] = np.float32(np.sin(regs[a]))
        elif op == OP_COS:
            regs[dst] = np.float32(np.cos(regs[a]))
        elif op == OP_TANH:
            regs[dst] = np.float32(np.tanh(regs[a]))
        elif op == OP_RELU:
            regs[dst] = np.float32(max(float(regs[a]), 0.0))
        elif op == OP_ABS_MUL:
            x = float(regs[a])
            regs[dst] = np.float32(x * abs(x))
        elif op == OP_CLIP:
            lo = min(float(regs[b]), float(regs[c]))
            hi = max(float(regs[b]), float(regs[c]))
            regs[dst] = np.float32(min(max(float(regs[a]), lo), hi))
        elif op == OP_IF_GT:
            regs[dst] = regs[c] if float(regs[a]) > float(regs[b]) else regs[d]
    return regs[OUT_REG_BASE : OUT_REG_BASE + act_dim].astype(np.float32)


class _BytecodeBuilder:
    """Compact scratch-register allocator respecting `OUT_REG_BASE = 28` and `MAX_CONSTS = 32`."""

    def __init__(self, obs_dim: int):
        self.obs_dim = int(obs_dim)
        self.prog: List[CInstruction] = []
        self.consts: List[float] = []
        self._const_idx: Dict[float, int] = {}
        self._const_reg: Dict[float, int] = {}
        # Reserve top 6 scratch regs for temporaries & branch accumulators so terms always fit
        # r22..r27 (6 regs): usable for obs_dim <= 21
        if obs_dim > 20:
            raise ValueError(f"obs_dim={obs_dim} leaves insufficient scratch regs")
        self.r_acc = 22
        self.r_t0 = 23
        self.r_t1 = 24
        self.r_lo = 25
        self.r_hi = 26
        self.r_alt = 27
        self._free_const_regs = list(range(obs_dim, 22))

    def _const_id(self, val: float) -> Optional[int]:
        v = float(np.float32(val))
        if v in self._const_idx:
            return self._const_idx[v]
        if len(self.consts) >= MAX_CONSTS:
            return None
        idx = len(self.consts)
        self.consts.append(v)
        self._const_idx[v] = idx
        return idx

    def load_const_into(self, val: float, reg: int) -> bool:
        cid = self._const_id(val)
        if cid is None:
            return False
        self.prog.append(CInstruction(OP_LOAD_CONST, reg, cid, 0, 0, 0))
        return True

    def ensure_const_reg(self, val: float) -> Optional[int]:
        v = float(np.float32(val))
        if v in self._const_reg:
            return self._const_reg[v]
        if not self._free_const_regs:
            return None
        cid = self._const_id(v)
        if cid is None:
            return None
        reg = self._free_const_regs.pop(0)
        self.prog.append(CInstruction(OP_LOAD_CONST, reg, cid, 0, 0, 0))
        self._const_reg[v] = reg
        return reg

    def emit_atom_into(self, atom: FeatureAtom, dst_reg: int) -> Optional[int]:
        """Return register holding `atom(obs)`; emits at most 1 op into `dst_reg` if nonlinear."""
        if atom.kind == "lin":
            return atom.i
        if atom.kind == "sin":
            self.prog.append(CInstruction(OP_SIN, dst_reg, atom.i, 0, 0, 0))
            return dst_reg
        if atom.kind == "cos":
            self.prog.append(CInstruction(OP_COS, dst_reg, atom.i, 0, 0, 0))
            return dst_reg
        if atom.kind == "absmul":
            self.prog.append(CInstruction(OP_ABS_MUL, dst_reg, atom.i, 0, 0, 0))
            return dst_reg
        if atom.kind == "relu":
            self.prog.append(CInstruction(OP_RELU, dst_reg, atom.i, 0, 0, 0))
            return dst_reg
        if atom.kind == "cross":
            self.prog.append(CInstruction(OP_MUL, dst_reg, atom.i, atom.j, 0, 0))
            return dst_reg
        return None

    def emit_term_into(self, atom: FeatureAtom, coeff: float, dst_acc: int, first: bool) -> bool:
        c = float(np.float32(coeff))
        if abs(c) < 1e-8:
            return True
        if atom.kind == "lin":
            src = atom.i
        elif atom.kind == "sin":
            self.prog.append(CInstruction(OP_SIN, self.r_t0, atom.i, 0, 0, 0))
            src = self.r_t0
        elif atom.kind == "cos":
            self.prog.append(CInstruction(OP_COS, self.r_t0, atom.i, 0, 0, 0))
            src = self.r_t0
        elif atom.kind == "absmul":
            self.prog.append(CInstruction(OP_ABS_MUL, self.r_t0, atom.i, 0, 0, 0))
            src = self.r_t0
        elif atom.kind == "relu":
            self.prog.append(CInstruction(OP_RELU, self.r_t0, atom.i, 0, 0, 0))
            src = self.r_t0
        elif atom.kind == "cross":
            self.prog.append(CInstruction(OP_MUL, self.r_t0, atom.i, atom.j, 0, 0))
            src = self.r_t0
        else:
            return False

        # Reuse temp reg for coefficient (keeps const-reg pool free for clip/bounds/thresholds)
        if not self.load_const_into(c, self.r_t1):
            return False
        if first:
            self.prog.append(CInstruction(OP_MUL, dst_acc, src, self.r_t1, 0, 0))
        else:
            self.prog.append(CInstruction(OP_MUL, self.r_t0, src, self.r_t1, 0, 0))
            self.prog.append(CInstruction(OP_ADD, dst_acc, dst_acc, self.r_t0, 0, 0))
        return len(self.prog) < MAX_OPS

    def emit_linear_combo(
        self,
        atoms: Sequence[FeatureAtom],
        weights: np.ndarray,
        bias: float,
        dst_acc: int,
        use_tanh: bool,
        half: float,
        mid: float,
    ) -> bool:
        nz = [(atoms[k], float(weights[k])) for k in range(len(weights)) if abs(float(weights[k])) >= 1e-7]
        first = True
        if abs(float(np.float32(bias))) >= 1e-7 or not nz:
            if not self.load_const_into(bias, dst_acc):
                return False
            first = False
        for atom, coeff in nz:
            if not self.emit_term_into(atom, coeff, dst_acc, first=first):
                return False
            first = False
        if use_tanh:
            self.prog.append(CInstruction(OP_TANH, dst_acc, dst_acc, 0, 0, 0))
            if abs(half - 1.0) > 1e-6:
                if not self.load_const_into(half, self.r_t1):
                    return False
                self.prog.append(CInstruction(OP_MUL, dst_acc, dst_acc, self.r_t1, 0, 0))
            if abs(mid) > 1e-6:
                if not self.load_const_into(mid, self.r_t1):
                    return False
                self.prog.append(CInstruction(OP_ADD, dst_acc, dst_acc, self.r_t1, 0, 0))
        return len(self.prog) < MAX_OPS

    def finish(self) -> Tuple[List[CInstruction], List[float]]:
        self.prog.append(CInstruction(OP_HALT, 0, 0, 0, 0, 0))
        return self.prog, self.consts


def _compile_single_candidate(
    obs_dim: int,
    atoms: Sequence[FeatureAtom],
    weights: np.ndarray,
    bias: float,
    use_tanh: bool,
    half: float,
    mid: float,
    act_lo: float,
    act_hi: float,
) -> Optional[Tuple[List[CInstruction], List[float]]]:
    b = _BytecodeBuilder(obs_dim)
    if not b.load_const_into(act_lo, b.r_lo):
        return None
    if not b.load_const_into(act_hi, b.r_hi):
        return None
    if not b.emit_linear_combo(atoms, weights, bias, b.r_acc, use_tanh, half, mid):
        return None
    b.prog.append(CInstruction(OP_CLIP, OUT_REG_BASE, b.r_acc, b.r_lo, b.r_hi, 0))
    if len(b.prog) + 1 > MAX_OPS:
        return None
    return b.finish()


def _compile_ifgt_candidate(
    obs_dim: int,
    split_atom: FeatureAtom,
    thresh: float,
    atoms: Sequence[FeatureAtom],
    w_hi: np.ndarray,
    b_hi: float,
    tanh_hi: bool,
    half_hi: float,
    mid_hi: float,
    w_lo: np.ndarray,
    b_lo: float,
    tanh_lo: bool,
    half_lo: float,
    mid_lo: float,
    act_lo: float,
    act_hi: float,
) -> Optional[Tuple[List[CInstruction], List[float]]]:
    b = _BytecodeBuilder(obs_dim)
    if not b.load_const_into(act_lo, b.r_lo):
        return None
    if not b.load_const_into(act_hi, b.r_hi):
        return None
    r_thr = b.ensure_const_reg(thresh)
    if r_thr is None:
        return None
    if split_atom.kind == "lin":
        r_pred: Optional[int] = split_atom.i
    else:
        if not b._free_const_regs:
            return None
        r_pred_dst = b._free_const_regs.pop(0)
        r_pred = b.emit_atom_into(split_atom, r_pred_dst)
        if r_pred is None:
            return None
    if not b.emit_linear_combo(atoms, w_hi, b_hi, b.r_acc, tanh_hi, half_hi, mid_hi):
        return None
    if not b.emit_linear_combo(atoms, w_lo, b_lo, b.r_alt, tanh_lo, half_lo, mid_lo):
        return None
    b.prog.append(CInstruction(OP_IF_GT, b.r_acc, r_pred, r_thr, b.r_acc, b.r_alt))
    b.prog.append(CInstruction(OP_CLIP, OUT_REG_BASE, b.r_acc, b.r_lo, b.r_hi, 0))
    if len(b.prog) + 1 > MAX_OPS:
        return None
    return b.finish()


def _fit_compact_tanh_mlp(
    obs_tr: np.ndarray,
    y_tr: np.ndarray,
    obs_va: np.ndarray,
    y_va: np.ndarray,
    act_lo: float,
    act_hi: float,
    hidden: int,
    seed: int,
    n_restarts: int = 3,
    n_steps: int = 380,
    lr: float = 0.04,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, np.ndarray]:
    """Fit 1-hidden-layer `tanh` MLP via fast pure-NumPy full-batch Adam and fold obs norm into `(W1, b1)`.

    Model: `u = mid + half * tanh(w2 @ tanh(W1_f @ obs + b1_f) + b2)`.
    Returns `(W1_f, b1_f, w2, b2, half, mid, pred_va)`.
    """
    n_tr, d = obs_tr.shape
    mu = np.mean(obs_tr, axis=0).astype(np.float64)
    sd = np.maximum(np.std(obs_tr, axis=0).astype(np.float64), 1e-4)
    Xn_tr = ((obs_tr.astype(np.float64) - mu) / sd)
    Xn_va = ((obs_va.astype(np.float64) - mu) / sd)

    mid = 0.5 * (act_lo + act_hi)
    half = max(0.5 * (act_hi - act_lo), 1e-4)
    y_tr64 = y_tr.astype(np.float64)
    y_va64 = y_va.astype(np.float64)
    inv_n = 1.0 / max(n_tr, 1)

    best = None
    for r in range(n_restarts):
        rng = np.random.default_rng(seed + 97 * (r + 1))
        W1 = rng.normal(0.0, np.sqrt(1.0 / max(d, 1)), size=(hidden, d))
        b1 = np.zeros((hidden,), dtype=np.float64)
        w2 = rng.normal(0.0, np.sqrt(1.0 / max(hidden, 1)), size=(hidden,))
        b2 = np.float64(0.0)

        mW1 = np.zeros_like(W1); vW1 = np.zeros_like(W1)
        mb1 = np.zeros_like(b1); vb1 = np.zeros_like(b1)
        mw2 = np.zeros_like(w2); vw2 = np.zeros_like(w2)
        mb2 = 0.0; vb2 = 0.0
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for t in range(1, n_steps + 1):
            # Forward pass
            Z1 = Xn_tr @ W1.T + b1        # (n, H)
            A1 = np.tanh(Z1)              # (n, H)
            z2 = A1 @ w2 + b2             # (n,)
            a2 = np.tanh(z2)              # (n,)
            pred = mid + half * a2        # (n,)

            # MSE backward pass
            err = (pred - y_tr64) * (2.0 * inv_n)
            dz2 = err * half * (1.0 - a2 * a2)
            gw2 = A1.T @ dz2
            gb2 = float(np.sum(dz2))
            dA1 = np.outer(dz2, w2)
            dZ1 = dA1 * (1.0 - A1 * A1)
            gW1 = dZ1.T @ Xn_tr
            gb1 = np.sum(dZ1, axis=0)

            # Tiny L2 regularization for smooth out-of-sample generalization
            gW1 += 1e-4 * W1
            gw2 += 1e-4 * w2

            # Cosine-annealed step size
            step_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * (t - 1) / max(n_steps, 1))))
            b1c = 1.0 - beta1 ** t
            b2c = 1.0 - beta2 ** t

            mW1 = beta1 * mW1 + (1.0 - beta1) * gW1
            vW1 = beta2 * vW1 + (1.0 - beta2) * (gW1 * gW1)
            W1 -= step_lr * (mW1 / b1c) / (np.sqrt(vW1 / b2c) + eps)

            mb1 = beta1 * mb1 + (1.0 - beta1) * gb1
            vb1 = beta2 * vb1 + (1.0 - beta2) * (gb1 * gb1)
            b1 -= step_lr * (mb1 / b1c) / (np.sqrt(vb1 / b2c) + eps)

            mw2 = beta1 * mw2 + (1.0 - beta1) * gw2
            vw2 = beta2 * vw2 + (1.0 - beta2) * (gw2 * gw2)
            w2 -= step_lr * (mw2 / b1c) / (np.sqrt(vw2 / b2c) + eps)

            mb2 = beta1 * mb2 + (1.0 - beta1) * gb2
            vb2 = beta2 * vb2 + (1.0 - beta2) * (gb2 * gb2)
            b2 -= step_lr * (mb2 / b1c) / (np.sqrt(vb2 / b2c) + eps)

        pred_va = np.clip(mid + half * np.tanh(np.tanh(Xn_va @ W1.T + b1) @ w2 + b2), act_lo, act_hi)
        va_mse = float(np.mean((pred_va - y_va64) ** 2))
        if best is None or va_mse < best[0]:
            best = (va_mse, W1.copy(), b1.copy(), w2.copy(), float(b2), pred_va.copy())

    _, W1, b1, w2, b2, pred_va = best  # type: ignore[misc]
    # Fold normalization analytically: W1 @ ((x - mu)/sd) + b1 = (W1 / sd) @ x + (b1 - (W1 / sd) @ mu)
    W1_f = W1 / sd[None, :]
    b1_f = b1 - W1_f @ mu
    return W1_f, b1_f, w2, b2, half, mid, pred_va


def _compile_compact_mlp_candidate(
    obs_dim: int,
    W1_f: np.ndarray,
    b1_f: np.ndarray,
    w2: np.ndarray,
    b2: float,
    half: float,
    mid: float,
    act_lo: float,
    act_hi: float,
) -> Optional[Tuple[List[CInstruction], List[float]]]:
    """Emit flat acyclic `vm.rs` bytecode for a 1-hidden-layer `tanh` MLP within 32 consts & 128 ops."""
    b = _BytecodeBuilder(obs_dim)
    hidden = int(W1_f.shape[0])
    # Scratch allocation: r22=out_acc, r23=h_acc, r24=tmp, r25=lo, r26=hi, r27=const_tmp
    r_out, r_h, r_t, r_lo, r_hi, r_c = b.r_acc, b.r_t0, b.r_t1, b.r_lo, b.r_hi, b.r_alt

    if not b.load_const_into(act_lo, r_lo):
        return None
    if not b.load_const_into(act_hi, r_hi):
        return None
    if not b.load_const_into(b2, r_out):
        return None

    for h in range(hidden):
        if not b.load_const_into(float(b1_f[h]), r_h):
            return None
        for i in range(obs_dim):
            if not b.load_const_into(float(W1_f[h, i]), r_c):
                return None
            b.prog.append(CInstruction(OP_MUL, r_t, i, r_c, 0, 0))
            b.prog.append(CInstruction(OP_ADD, r_h, r_h, r_t, 0, 0))
        b.prog.append(CInstruction(OP_TANH, r_h, r_h, 0, 0, 0))
        if not b.load_const_into(float(w2[h]), r_c):
            return None
        b.prog.append(CInstruction(OP_MUL, r_t, r_h, r_c, 0, 0))
        b.prog.append(CInstruction(OP_ADD, r_out, r_out, r_t, 0, 0))
        if len(b.prog) >= MAX_OPS - 6:
            return None

    b.prog.append(CInstruction(OP_TANH, r_out, r_out, 0, 0, 0))
    if abs(half - 1.0) > 1e-6:
        if abs(float(np.float32(half)) - float(np.float32(act_hi))) <= 1e-7:
            b.prog.append(CInstruction(OP_MUL, r_out, r_out, r_hi, 0, 0))
        else:
            if not b.load_const_into(half, r_c):
                return None
            b.prog.append(CInstruction(OP_MUL, r_out, r_out, r_c, 0, 0))
    if abs(mid) > 1e-6:
        if not b.load_const_into(mid, r_c):
            return None
        b.prog.append(CInstruction(OP_ADD, r_out, r_out, r_c, 0, 0))
    b.prog.append(CInstruction(OP_CLIP, OUT_REG_BASE, r_out, r_lo, r_hi, 0))
    if len(b.prog) + 1 > MAX_OPS or len(b.consts) > MAX_CONSTS:
        return None
    return b.finish()


def _verify_and_fuzz_bytecode(
    obs_dim: int,
    act_dim: int,
    prog: List[CInstruction],
    consts: List[float],
    obs_val: np.ndarray,
    act_lo: float,
    act_hi: float,
) -> Tuple[bool, float, int, bool, str]:
    """Verify exact Python-vs-Rust parity and adversarial fuzzing on a DISPOSABLE Rust handle."""
    rt_fuzz = RustPtgeRuntime(obs_dim=obs_dim, act_dim=act_dim, seed=0)
    try:
        st_load = rt_fuzz.load_bytecode(prog, consts)
        if st_load != VM_OK:
            return False, float("inf"), -1, False, f"load_status={st_load}"

        # 1. Parity check on up to 64 held-out observations
        n_chk = min(64, obs_val.shape[0])
        max_err = 0.0
        for k in range(n_chk):
            o = obs_val[k]
            st, act_rs, ops = rt_fuzz.eval_vm_only(o)
            if st != VM_OK or ops > MAX_OPS:
                return False, float("inf"), -1, False, f"parity_vm_status={st}_ops={ops}"
            act_py = float(_eval_prog_py(prog, consts, o, act_dim)[0])
            max_err = max(max_err, abs(act_rs - act_py))
        if max_err >= 1e-4:
            return False, max_err, -1, False, f"parity_err={max_err:.2e}"

        # 2. Extreme finite fuzz (`±1e6`, zeros, small eps) -> must be VM_OK, finite, clipped, 0 faults
        f0 = rt_fuzz.fault_count()
        extremes = [
            np.zeros((obs_dim,), dtype=np.float32),
            np.full((obs_dim,), 1e6, dtype=np.float32),
            np.full((obs_dim,), -1e6, dtype=np.float32),
            np.full((obs_dim,), 1e-8, dtype=np.float32),
            np.array([((-1.0) ** i) * 1e5 for i in range(obs_dim)], dtype=np.float32),
        ]
        for o in extremes:
            st, act_rs, _ = rt_fuzz.eval_vm_only(o)
            if st != VM_OK or not np.isfinite(act_rs):
                return False, max_err, rt_fuzz.fault_count() - f0, False, f"extreme_status={st}"
            if act_rs < act_lo - 1e-4 or act_rs > act_hi + 1e-4:
                return False, max_err, rt_fuzz.fault_count() - f0, False, f"clip_violation={act_rs}"
        ext_faults = rt_fuzz.fault_count() - f0
        if ext_faults != 0:
            return False, max_err, ext_faults, False, f"extreme_faults={ext_faults}"

        # 3. Non-finite fuzz (`NaN`, `+Inf`, `-Inf`) -> must safely return VM_NON_FINITE & zeroed output
        nan_ok = True
        for bad in (float("nan"), float("inf"), float("-inf")):
            o_bad = np.zeros((obs_dim,), dtype=np.float32)
            o_bad[0] = bad
            st, act_rs, _ = rt_fuzz.eval_vm_only(o_bad)
            if st != VM_NON_FINITE or act_rs != 0.0:
                nan_ok = False
        if not nan_ok:
            return False, max_err, ext_faults, False, "nan_guard_failed"

        return True, max_err, ext_faults, True, "ok"
    finally:
        rt_fuzz.close()


def distill_teacher_to_bytecode(
    obs: np.ndarray,
    act: np.ndarray,
    act_low: np.ndarray,
    act_high: np.ndarray,
    max_nmse: float = 0.08,
    seed: int = 0,
) -> DistillResult:
    """Distill `(obs, act)` into the smallest-op verified non-LQR `vm.rs` bytecode program."""
    obs = np.asarray(obs, dtype=np.float32)
    act = np.asarray(act, dtype=np.float32)
    n, obs_dim = obs.shape
    act_dim = act.shape[1]
    if act_dim != 1:
        return DistillResult(ok=False, reason="multi_act_not_yet_enabled_in_m6_1")
    if n < 200:
        return DistillResult(ok=False, reason=f"insufficient_samples={n}")

    act_lo = float(act_low[0])
    act_hi = float(act_high[0])

    # Deterministic 80/20 split (uses isolated RNG)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    split = int(0.8 * n)
    tr_idx, va_idx = perm[:split], perm[split:]
    obs_tr, y_tr = obs[tr_idx], act[tr_idx, 0].astype(np.float64)
    obs_va, y_va = obs[va_idx], act[va_idx, 0].astype(np.float64)
    var_va = max(float(np.var(y_va)), 1e-6)

    candidates: List[Tuple[str, List[CInstruction], List[float], float, float, float]] = []
    approx_flops = 0.0

    # Family A: sparse linear + identity/tanh
    atoms_lin = _build_feature_bank(obs_tr, include_nonlinear=False)
    X_lin_tr = _design_matrix(obs_tr, atoms_lin)
    X_lin_va = _design_matrix(obs_va, atoms_lin)
    for use_tanh in (False, True):
        w, b, half, mid, pred = _fit_single_output_link(
            X_lin_tr, y_tr, X_lin_va, y_va, act_lo, act_hi, max_terms=min(obs_dim, 6), use_tanh=use_tanh
        )
        mse = float(np.mean((pred - y_va) ** 2))
        nmse = mse / var_va
        r2 = 1.0 - nmse
        approx_flops += 2.0 * X_lin_tr.shape[0] * (X_lin_tr.shape[1] ** 2)
        comp = _compile_single_candidate(obs_dim, atoms_lin, w, b, use_tanh, half, mid, act_lo, act_hi)
        if comp is not None:
            fam = "linear_tanh" if use_tanh else "linear"
            candidates.append((fam, comp[0], comp[1], mse, nmse, r2))

    # Family B: sparse nonlinear STLSQ (sin, cos, abs_mul, relu, cross) + identity/tanh
    atoms_nl = _build_feature_bank(obs_tr, include_nonlinear=True)
    X_nl_tr = _design_matrix(obs_tr, atoms_nl)
    X_nl_va = _design_matrix(obs_va, atoms_nl)
    for use_tanh in (False, True):
        w, b, half, mid, pred = _fit_single_output_link(
            X_nl_tr, y_tr, X_nl_va, y_va, act_lo, act_hi, max_terms=10, use_tanh=use_tanh
        )
        mse = float(np.mean((pred - y_va) ** 2))
        nmse = mse / var_va
        r2 = 1.0 - nmse
        approx_flops += 6.0 * X_nl_tr.shape[0] * (X_nl_tr.shape[1] ** 2)
        comp = _compile_single_candidate(obs_dim, atoms_nl, w, b, use_tanh, half, mid, act_lo, act_hi)
        if comp is not None:
            fam = "nonlinear_tanh" if use_tanh else "nonlinear_stlsq"
            candidates.append((fam, comp[0], comp[1], mse, nmse, r2))

    # Family C: shallow 1-split piecewise IF_GT over top-2 variance raw features PLUS
    # top-2 nonlinear atoms (sin/cos/absmul/relu/cross) correlated with target/residual.
    stds = np.std(obs_tr, axis=0)
    split_atom_idxs: List[int] = [int(d) for d in np.argsort(-stds)[: min(obs_dim, 2)]]
    # Score nonlinear atoms by correlation with global linear residual magnitude/sign
    w_g, b_g = _fit_stlsq_ridge(X_nl_tr, y_tr, max_terms=6)
    res_g = y_tr - np.clip(X_nl_tr @ w_g + b_g, act_lo, act_hi)
    abs_res = np.abs(res_g)
    nl_scores: List[Tuple[float, int]] = []
    for k in range(obs_dim, len(atoms_nl)):
        col = X_nl_tr[:, k]
        cs = float(np.std(col))
        if cs < 1e-6:
            continue
        cn = (col - float(np.mean(col))) / cs
        sc_y = abs(float(np.mean(cn * (y_tr - float(np.mean(y_tr))))))
        sc_r = abs(float(np.mean(cn * (abs_res - float(np.mean(abs_res))))))
        nl_scores.append((max(sc_y, 2.0 * sc_r), k))
    nl_scores.sort(key=lambda t: -t[0])
    for _, k in nl_scores[:2]:
        if k not in split_atom_idxs:
            split_atom_idxs.append(k)

    best_tree = None
    for s_idx in split_atom_idxs:
        s_atom = atoms_nl[s_idx]
        s_tr = X_nl_tr[:, s_idx]
        s_va = X_nl_va[:, s_idx]
        for q in (0.25, 0.50, 0.75):
            thr = float(np.quantile(s_tr, q))
            m_hi_tr = s_tr > thr
            m_lo_tr = ~m_hi_tr
            if int(np.sum(m_hi_tr)) < 40 or int(np.sum(m_lo_tr)) < 40:
                continue
            m_hi_va = s_va > thr
            m_lo_va = ~m_hi_va
            # Use compact nonlinear+linear atoms (up to 7 terms per branch so total <= 128 ops)
            for use_tanh in (False, True):
                w_h, b_h, hh, mh, _ = _fit_single_output_link(
                    X_nl_tr[m_hi_tr], y_tr[m_hi_tr], X_nl_va, y_va, act_lo, act_hi, max_terms=7, use_tanh=use_tanh
                )
                w_l, b_l, hl, ml, _ = _fit_single_output_link(
                    X_nl_tr[m_lo_tr], y_tr[m_lo_tr], X_nl_va, y_va, act_lo, act_hi, max_terms=7, use_tanh=use_tanh
                )
                pred_h = mid_pred(X_nl_va, w_h, b_h, use_tanh, hh, mh, act_lo, act_hi)
                pred_l = mid_pred(X_nl_va, w_l, b_l, use_tanh, hl, ml, act_lo, act_hi)
                pred = np.where(m_hi_va, pred_h, pred_l)
                mse = float(np.mean((pred - y_va) ** 2))
                nmse = mse / var_va
                r2 = 1.0 - nmse
                approx_flops += 2.0 * X_nl_tr.shape[0] * (X_nl_tr.shape[1] ** 2)
                if best_tree is None or mse < best_tree[0]:
                    comp = _compile_ifgt_candidate(
                        obs_dim, s_atom, thr, atoms_nl,
                        w_h, b_h, use_tanh, hh, mh,
                        w_l, b_l, use_tanh, hl, ml,
                        act_lo, act_hi,
                    )
                    if comp is not None:
                        fam = "piecewise_ifgt_tanh" if use_tanh else "piecewise_ifgt"
                        best_tree = (mse, fam, comp[0], comp[1], nmse, r2)
    if best_tree is not None:
        candidates.append((best_tree[1], best_tree[2], best_tree[3], best_tree[0], best_tree[4], best_tree[5]))

    # Family D: compact 1-hidden-layer `tanh` MLP respecting MAX_CONSTS=32 & MAX_OPS=128.
    # Dynamic hidden width: H=7 on 2-D (31 consts, ~84 ops), H=4 on 4-D (27 consts, ~75 ops).
    mid_d = 0.5 * (act_lo + act_hi)
    half_d = max(0.5 * (act_hi - act_lo), 1e-4)
    need_half = abs(half_d - 1.0) > 1e-6 and abs(float(np.float32(half_d)) - float(np.float32(act_hi))) > 1e-7
    need_mid = abs(mid_d) > 1e-6
    const_overhead = 3 + (1 if need_half else 0) + (1 if need_mid else 0)
    h_mlp = min(7, max(2, (MAX_CONSTS - const_overhead) // (obs_dim + 2)))
    W1_f, b1_f, w2, b2, half_m, mid_m, pred_m = _fit_compact_tanh_mlp(
        obs_tr, y_tr, obs_va, y_va, act_lo, act_hi, hidden=h_mlp, seed=seed + 13
    )
    mse_m = float(np.mean((pred_m - y_va) ** 2))
    nmse_m = mse_m / var_va
    r2_m = 1.0 - nmse_m
    approx_flops += 3.0 * 380.0 * 6.0 * obs_tr.shape[0] * h_mlp * (obs_dim + 1)
    comp_m = _compile_compact_mlp_candidate(obs_dim, W1_f, b1_f, w2, b2, half_m, mid_m, act_lo, act_hi)
    if comp_m is not None:
        candidates.append(("compact_tanh_mlp", comp_m[0], comp_m[1], mse_m, nmse_m, r2_m))

    if not candidates:
        return DistillResult(ok=False, reason="no_candidate_compiled", distill_flops=approx_flops)

    # Tight relative Pareto selection: smallest-op candidate within max(1.25x, +0.005) of best val_nmse
    best_nmse = min(c[4] for c in candidates)
    eligible = [c for c in candidates if c[4] <= max_nmse]
    if not eligible:
        # Still try the very best if close? No: honest rejection when teacher isn't well-captured.
        b_cand = min(candidates, key=lambda c: c[4])
        return DistillResult(
            ok=False,
            reason=f"val_nmse_too_high={b_cand[4]:.4f}",
            family=b_cand[0],
            n_ops=len(b_cand[1]),
            val_mse=b_cand[3],
            val_nmse=b_cand[4],
            val_r2=b_cand[5],
            distill_flops=approx_flops,
        )

    tol_nmse = max(best_nmse * 1.25, best_nmse + 0.005)
    near_best = [c for c in eligible if c[4] <= tol_nmse]
    chosen = min(near_best if near_best else eligible, key=lambda c: (len(c[1]), c[4]))
    fam, prog, consts, mse, nmse, r2 = chosen

    # Offline parity + adversarial fuzz gate on disposable runtime handle
    ok_fz, max_err, ext_faults, nan_ok, fz_reason = _verify_and_fuzz_bytecode(
        obs_dim, act_dim, prog, consts, obs_va, act_lo, act_hi
    )
    if not ok_fz:
        return DistillResult(
            ok=False,
            reason=f"fuzz_failed:{fz_reason}",
            family=fam,
            n_ops=len(prog),
            val_mse=mse,
            val_nmse=nmse,
            val_r2=r2,
            parity_max_err=max_err,
            fuzz_extreme_faults=ext_faults,
            fuzz_nan_safe=nan_ok,
            distill_flops=approx_flops,
        )

    return DistillResult(
        ok=True,
        reason="ok",
        family=fam,
        prog=prog,
        consts=consts,
        n_ops=len(prog),
        val_mse=mse,
        val_nmse=nmse,
        val_r2=r2,
        parity_max_err=max_err,
        fuzz_extreme_faults=ext_faults,
        fuzz_nan_safe=nan_ok,
        distill_flops=approx_flops,
    )


def mid_pred(
    X: np.ndarray,
    w: np.ndarray,
    b: float,
    use_tanh: bool,
    half: float,
    mid: float,
    act_lo: float,
    act_hi: float,
) -> np.ndarray:
    z = X @ w + b
    if use_tanh:
        z = mid + half * np.tanh(z)
    return np.clip(z, act_lo, act_hi)
