//! Decoupled pure-kinematics 1-step dynamics monitor (v5e parity) + pre-allocated
//! GermlineArchive(8) storing BOTH monitor weights AND full PTGE bytecode programs.
//! Zero heap allocation in `cruise_tick()` / `monitor.step()`.

use crate::vm::{Instruction, PtgeVm, MAX_CONSTS, MAX_OPS};

pub const MAX_OBS: usize = 16;
pub const MAX_ACT: usize = 8;
pub const MON_IN: usize = MAX_OBS + MAX_ACT;
pub const MON_H: usize = 32;
pub const ARCHIVE_CAP: usize = 8;
pub const PROBE_WIN: usize = 16;
pub const BURST_WIN: usize = 8;

pub const MELT_BASE_FLOOR: f32 = 0.05;
pub const MELT_INIT_BASELINE: f32 = 0.16;
pub const MELT_RATIO_BURST: f32 = 3.0;
pub const MELT_RATIO_EMA: f32 = 2.4;
pub const CONFIRM_MIN_RATIO: f32 = 2.3;
pub const HUBER_DELTA: f32 = 1.0;
pub const RECALL_MIN_CUR_LIN: f32 = 0.12;
pub const RECALL_LIN_RATIO: f32 = 0.55;
pub const RECALL_SKILL_RATIO: f32 = 0.55;
pub const RECALL_LIN_ABS_THRESH: f32 = 0.35;
pub const OUTLIER_JUMP_STD: f32 = 3.5;

#[inline]
fn huber(ax: f32) -> f32 {
    if ax < HUBER_DELTA {
        0.5 * ax * ax
    } else {
        HUBER_DELTA * (ax - 0.5 * HUBER_DELTA)
    }
}

/// Pure xorshift64 PRNG (zero external crates).
struct XorShift64(u64);
impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E3779B97F4A7C15) | 1)
    }
    fn next_f32_normal_approx(&mut self) -> f32 {
        // Sum of 6 uniforms -> mean 0, std 1/sqrt(2) ≈ 0.707, scaled cleanly
        let mut s = 0.0f32;
        for _ in 0..6 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            s += (x as f64 / u64::MAX as f64) as f32;
        }
        (s - 3.0) * 1.4142135
    }
}

#[derive(Clone, Copy)]
pub struct MonitorWeights {
    pub w1: [f32; MON_IN * MON_H],
    pub b1: [f32; MON_H],
    pub w2: [f32; MON_H * MAX_OBS],
    pub b2: [f32; MAX_OBS],
}

impl MonitorWeights {
    pub fn init_seeded(seed: u64) -> Self {
        let mut rng = XorShift64::new(seed);
        let mut w1 = [0.0f32; MON_IN * MON_H];
        let mut w2 = [0.0f32; MON_H * MAX_OBS];
        for v in w1.iter_mut() {
            *v = rng.next_f32_normal_approx() * 0.25;
        }
        for v in w2.iter_mut() {
            *v = rng.next_f32_normal_approx() * 0.05;
        }
        Self { w1, b1: [0.0; MON_H], w2, b2: [0.0; MAX_OBS] }
    }

    #[inline]
    pub fn predict_raw(
        &self,
        obs_dim: usize,
        act_dim: usize,
        s_raw: &[f32],
        a: &[f32],
        mu: &[f32],
        std: &[f32],
        out: &mut [f32],
        hid_out: &mut [f32; MON_H],
    ) {
        let mut x = [0.0f32; MON_IN];
        for i in 0..obs_dim {
            x[i] = ((s_raw[i] - mu[i]) / std[i]).clamp(-8.0, 8.0);
        }
        for j in 0..act_dim {
            x[MAX_OBS + j] = a[j];
        }
        let in_used = obs_dim;
        for h in 0..MON_H {
            let mut acc = self.b1[h];
            for i in 0..in_used {
                acc += x[i] * self.w1[i * MON_H + h];
            }
            for j in 0..act_dim {
                acc += x[MAX_OBS + j] * self.w1[(MAX_OBS + j) * MON_H + h];
            }
            hid_out[h] = acc.tanh();
        }
        for i in 0..obs_dim {
            let mut acc = self.b2[i];
            for h in 0..MON_H {
                acc += hid_out[h] * self.w2[h * MAX_OBS + i];
            }
            out[i] = s_raw[i] + acc * std[i];
        }
    }

    #[inline]
    pub fn sgd_step(
        &mut self,
        obs_dim: usize,
        act_dim: usize,
        s_raw: &[f32],
        a: &[f32],
        sn_raw: &[f32],
        mu: &[f32],
        std: &[f32],
        lr: f32,
    ) {
        let mut x = [0.0f32; MON_IN];
        let mut ds_tgt = [0.0f32; MAX_OBS];
        for i in 0..obs_dim {
            x[i] = ((s_raw[i] - mu[i]) / std[i]).clamp(-8.0, 8.0);
            ds_tgt[i] = ((sn_raw[i] - s_raw[i]) / std[i]).clamp(-8.0, 8.0);
        }
        for j in 0..act_dim {
            x[MAX_OBS + j] = a[j];
        }
        let mut hid = [0.0f32; MON_H];
        for h in 0..MON_H {
            let mut acc = self.b1[h];
            for i in 0..obs_dim {
                acc += x[i] * self.w1[i * MON_H + h];
            }
            for j in 0..act_dim {
                acc += x[MAX_OBS + j] * self.w1[(MAX_OBS + j) * MON_H + h];
            }
            hid[h] = acc.tanh();
        }
        let inv_d = 1.0 / (obs_dim as f32);
        let mut err = [0.0f32; MAX_OBS];
        for i in 0..obs_dim {
            let mut pred = self.b2[i];
            for h in 0..MON_H {
                pred += hid[h] * self.w2[h * MAX_OBS + i];
            }
            err[i] = (pred - ds_tgt[i]).clamp(-2.0, 2.0) * inv_d;
        }
        let mut dh = [0.0f32; MON_H];
        for h in 0..MON_H {
            let mut acc = 0.0f32;
            for i in 0..obs_dim {
                acc += err[i] * self.w2[h * MAX_OBS + i];
            }
            dh[h] = acc * (1.0 - hid[h] * hid[h]);
        }
        for h in 0..MON_H {
            let g_h = lr * hid[h];
            for i in 0..obs_dim {
                self.w2[h * MAX_OBS + i] -= g_h * err[i];
            }
        }
        for i in 0..obs_dim {
            self.b2[i] -= lr * err[i];
        }
        for i in 0..obs_dim {
            let g_x = lr * x[i];
            for h in 0..MON_H {
                self.w1[i * MON_H + h] -= g_x * dh[h];
            }
        }
        for j in 0..act_dim {
            let g_x = lr * x[MAX_OBS + j];
            for h in 0..MON_H {
                self.w1[(MAX_OBS + j) * MON_H + h] -= g_x * dh[h];
            }
        }
        for h in 0..MON_H {
            self.b1[h] -= lr * dh[h];
        }
    }
}

/// Pre-allocated archive slot carrying monitor weights + full PTGE bytecode reflex program
/// so M6.1 zero-wake hot-swaps work without breaking the ABI.
#[derive(Clone, Copy)]
pub struct ArchiveSlot {
    pub active: bool,
    pub mon_w: MonitorWeights,
    pub obs_mu: [f32; MAX_OBS],
    pub obs_std: [f32; MAX_OBS],
    pub prog: [Instruction; MAX_OPS],
    pub prog_len: u8,
    pub consts: [f32; MAX_CONSTS],
    pub baseline_topk: f32,
    pub recent_ep_ret: f32,
    pub last_used: u64,
}

impl ArchiveSlot {
    pub fn empty() -> Self {
        Self {
            active: false,
            mon_w: MonitorWeights {
                w1: [0.0; MON_IN * MON_H],
                b1: [0.0; MON_H],
                w2: [0.0; MON_H * MAX_OBS],
                b2: [0.0; MAX_OBS],
            },
            obs_mu: [0.0; MAX_OBS],
            obs_std: [1.0; MAX_OBS],
            prog: [Instruction::default(); MAX_OPS],
            prog_len: 0,
            consts: [0.0; MAX_CONSTS],
            baseline_topk: 0.04,
            recent_ep_ret: 0.0,
            last_used: 0,
        }
    }
}

pub struct GermlineArchive {
    pub slots: [ArchiveSlot; ARCHIVE_CAP],
    pub len: usize,
}

impl Default for GermlineArchive {
    fn default() -> Self {
        Self::new()
    }
}

impl GermlineArchive {
    pub fn new() -> Self {
        Self { slots: [ArchiveSlot::empty(); ARCHIVE_CAP], len: 0 }
    }

    pub fn save_slot(&mut self, slot: ArchiveSlot) -> i32 {
        if self.len < ARCHIVE_CAP {
            let idx = self.len;
            self.slots[idx] = slot;
            self.slots[idx].active = true;
            self.len += 1;
            return idx as i32;
        }
        let mut victim = 0usize;
        let mut oldest = u64::MAX;
        for i in 0..ARCHIVE_CAP {
            if self.slots[i].last_used < oldest {
                oldest = self.slots[i].last_used;
                victim = i;
            }
        }
        self.slots[victim] = slot;
        self.slots[victim].active = true;
        victim as i32
    }
}

#[inline]
fn topk_mean(vals: &[f32], len: usize, k: usize) -> f32 {
    let mut tmp = [0.0f32; MAX_OBS];
    tmp[..len].copy_from_slice(&vals[..len]);
    // Simple insertion sort (len <= 16 -> ultra fast, zero alloc)
    for i in 1..len {
        let key = tmp[i];
        let mut j = i;
        while j > 0 && tmp[j - 1] < key {
            tmp[j] = tmp[j - 1];
            j -= 1;
        }
        tmp[j] = key;
    }
    let kk = k.min(len).max(1);
    let mut s = 0.0f32;
    for i in 0..kk {
        s += tmp[i];
    }
    s / (kk as f32)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CruiseTelemetry {
    pub status: u8,
    pub melt_triggered: u8,
    pub recalled: u8,
    pub cancelled_transient: u8,
    pub arch_idx: i32,
    pub ops_used: u32,
    pub fault_count: u32,
    pub confirm_ratio: f32,
    pub cur_lin_topk: f32,
    pub best_topk: f32,
    pub cur_topk: f32,
}

pub struct DynMonitor {
    pub obs_dim: usize,
    pub act_dim: usize,
    pub top_k: usize,
    pub w: MonitorWeights,
    pub obs_mu: [f32; MAX_OBS],
    pub obs_var: [f32; MAX_OBS],
    pub peak_obs_var: [f32; MAX_OBS],
    pub pre_melt_topk: f32,
    pub calm_h_ema: f32,
    pub burst_buf: [f32; BURST_WIN],
    pub burst_len: usize,
    pub burst_pos: usize,
    pub ema_ratio: f32,
    pub consec_high: usize,
    pub cooldown: u32,
    pub warmup: u64,
    pub step_count: u64,
    pub non_done_steps: u64,
    pub probing: bool,
    pub probe_s: [[f32; MAX_OBS]; PROBE_WIN],
    pub probe_a: [[f32; MAX_ACT]; PROBE_WIN],
    pub probe_sn: [[f32; MAX_OBS]; PROBE_WIN],
    pub probe_len: usize,
    pub last_pre_topk: f32,
    pub melt_count: u32,
    pub recall_hits: u32,
}

impl DynMonitor {
    pub fn new(obs_dim: usize, act_dim: usize, seed: u64) -> Self {
        let od = obs_dim.clamp(1, MAX_OBS);
        let ad = act_dim.clamp(1, MAX_ACT);
        // Pick top dynamic coordinates (obs_dim=2 -> 1, obs_dim=3 -> 2, obs_dim=4 -> 2, obs_dim=11 -> 4)
        // so low-dimensional plants don't average an unaffected kinematic dim into the flip signal.
        let top_k = ((0.35 * od as f32).ceil() as usize)
            .min(od.saturating_sub(1).max(1))
            .max(1);
        Self {
            obs_dim: od,
            act_dim: ad,
            top_k,
            w: MonitorWeights::init_seeded(seed),
            obs_mu: [0.0; MAX_OBS],
            obs_var: [1.0; MAX_OBS],
            peak_obs_var: [0.0; MAX_OBS],
            pre_melt_topk: MELT_INIT_BASELINE,
            calm_h_ema: 0.04,
            burst_buf: [0.0; BURST_WIN],
            burst_len: 0,
            burst_pos: 0,
            ema_ratio: 1.0,
            consec_high: 0,
            cooldown: 0,
            warmup: 900,
            step_count: 0,
            non_done_steps: 0,
            probing: false,
            probe_s: [[0.0; MAX_OBS]; PROBE_WIN],
            probe_a: [[0.0; MAX_ACT]; PROBE_WIN],
            probe_sn: [[0.0; MAX_OBS]; PROBE_WIN],
            probe_len: 0,
            last_pre_topk: MELT_INIT_BASELINE,
            melt_count: 0,
            recall_hits: 0,
        }
    }

    /// Shared effective std floor (`max(obs_var, 0.25 * peak_obs_var).sqrt().max(1e-2)`)
    /// so steady upright FULL_CRUISE cannot collapse the residual/recall denominator to 0.01.
    #[inline]
    pub fn obs_std(&self) -> [f32; MAX_OBS] {
        let mut s = [1.0f32; MAX_OBS];
        for i in 0..self.obs_dim {
            s[i] = self.obs_var[i].max(0.25 * self.peak_obs_var[i]).sqrt().max(1e-2);
        }
        s
    }

    fn reset_surprise(&mut self) {
        self.burst_len = 0;
        self.burst_pos = 0;
        self.ema_ratio = 1.0;
        self.consec_high = 0;
    }

    /// Execute one pure-kinematics monitor step (+ probe/archive scoring when triggered).
    /// Returns telemetry fields + optional recalled archive slot index for zero-wake hot-swap.
    pub fn step_transition(
        &mut self,
        s: &[f32],
        a: &[f32],
        sn: &[f32],
        archive: &mut GermlineArchive,
        tel: &mut CruiseTelemetry,
    ) -> Option<usize> {
        self.step_count += 1;
        if self.cooldown > 0 {
            self.cooldown -= 1;
        }

        // General single-tick discontinuity outlier skip (zero angle-wrap hardcoding):
        // drop extreme jumps |sn[i] - s[i]| > OUTLIER_JUMP_STD * std[i] from online SGD,
        // surprise counters, and baseline EMAs so discontinuities cannot poison mon_w.
        if self.step_count > 120 {
            let std_chk = self.obs_std();
            let mut is_jump = false;
            for i in 0..self.obs_dim {
                if (sn[i] - s[i]).abs() > OUTLIER_JUMP_STD * std_chk[i] {
                    is_jump = true;
                    break;
                }
            }
            if is_jump {
                return None;
            }
        }

        if self.probing {
            if self.probe_len < PROBE_WIN {
                self.probe_s[self.probe_len][..self.obs_dim].copy_from_slice(&s[..self.obs_dim]);
                self.probe_a[self.probe_len][..self.act_dim].copy_from_slice(&a[..self.act_dim]);
                self.probe_sn[self.probe_len][..self.obs_dim].copy_from_slice(&sn[..self.obs_dim]);
                self.probe_len += 1;
            }
            if self.probe_len >= PROBE_WIN {
                return self.resolve_probe(archive, tel);
            }
            return None;
        }

        // Running global obs_mu / obs_var EMA + ultra-slow decaying peak_obs_var (post-warmup)
        for i in 0..self.obs_dim {
            let od = s[i] - self.obs_mu[i];
            self.obs_mu[i] += 0.005 * od;
            self.obs_var[i] = 0.995 * (self.obs_var[i] + 0.005 * od * od);
            if self.step_count > self.warmup {
                self.peak_obs_var[i] = (self.peak_obs_var[i] * 0.99999).max(self.obs_var[i]);
            }
        }

        if self.step_count > 120 {
            self.non_done_steps += 1;
            let std = self.obs_std();
            let mut pred = [0.0f32; MAX_OBS];
            let mut hid = [0.0f32; MON_H];
            self.w.predict_raw(
                self.obs_dim, self.act_dim, s, a, &self.obs_mu, &std, &mut pred, &mut hid,
            );
            let mut en = [0.0f32; MAX_OBS];
            let mut hv = [0.0f32; MAX_OBS];
            for i in 0..self.obs_dim {
                let e = (pred[i] - sn[i]).abs() / std[i];
                en[i] = e;
                hv[i] = huber(e);
            }
            let lin_tk = topk_mean(&en, self.obs_dim, self.top_k);
            let h_tk = topk_mean(&hv, self.obs_dim, self.top_k);
            let rat = lin_tk / self.pre_melt_topk.max(MELT_BASE_FLOOR);
            tel.cur_lin_topk = lin_tk;

            if self.step_count == self.warmup + 1 {
                self.reset_surprise();
            }
            let w_ok = self.step_count > self.warmup && self.non_done_steps >= 600;
            if w_ok && self.cooldown == 0 {
                self.burst_buf[self.burst_pos] = rat;
                self.burst_pos = (self.burst_pos + 1) % BURST_WIN;
                if self.burst_len < BURST_WIN {
                    self.burst_len += 1;
                }
                self.ema_ratio = 0.85 * self.ema_ratio + 0.15 * rat.min(8.0);
                self.consec_high = if self.ema_ratio >= MELT_RATIO_EMA { self.consec_high + 1 } else { 0 };
            } else {
                self.ema_ratio = 0.85 * self.ema_ratio + 0.15 * rat.min(2.0);
                self.consec_high = 0;
            }

            let mut b_hits = 0usize;
            for i in 0..self.burst_len {
                if self.burst_buf[i] >= MELT_RATIO_BURST {
                    b_hits += 1;
                }
            }
            let b_hit = self.burst_len >= BURST_WIN && b_hits >= 6;
            let e_hit = self.consec_high >= 14;

            if w_ok && self.cooldown == 0 && (b_hit || e_hit) {
                self.last_pre_topk = self.pre_melt_topk;
                self.melt_count += 1;
                self.probing = true;
                self.probe_len = 1;
                self.probe_s[0][..self.obs_dim].copy_from_slice(&s[..self.obs_dim]);
                self.probe_a[0][..self.act_dim].copy_from_slice(&a[..self.act_dim]);
                self.probe_sn[0][..self.obs_dim].copy_from_slice(&sn[..self.obs_dim]);
                tel.melt_triggered = 1;
                return None;
            }

            if rat < 2.6 && self.consec_high < 4 {
                let floor_base = self.pre_melt_topk.max(MELT_BASE_FLOOR);
                self.pre_melt_topk =
                    (0.99 * self.pre_melt_topk + 0.01 * lin_tk.min(3.0 * floor_base))
                        .max(MELT_BASE_FLOOR);
                self.calm_h_ema =
                    (0.99 * self.calm_h_ema + 0.01 * h_tk.min(3.0 * self.calm_h_ema)).max(0.01);
            }
            // Dedicated pure-kinematics online SGD runs EVERY tick (zero skipping in FULL_CRUISE!)
            self.w.sgd_step(self.obs_dim, self.act_dim, s, a, sn, &self.obs_mu, &std, 0.025);
        }
        None
    }

    fn eval_probe_weights(
        &self,
        mw: &MonitorWeights,
        mu: &[f32; MAX_OBS],
        std_own: &[f32; MAX_OBS],
        g_std: &[f32; MAX_OBS],
    ) -> (f32, f32) {
        let mut l_ticks = [0.0f32; PROBE_WIN];
        let mut z_ticks = [0.0f32; PROBE_WIN];
        let mut pred = [0.0f32; MAX_OBS];
        let mut hid = [0.0f32; MON_H];
        let mut en = [0.0f32; MAX_OBS];
        let mut zn = [0.0f32; MAX_OBS];
        let mut n_valid = 0usize;
        for p in 0..PROBE_WIN {
            let mut is_jump = false;
            for i in 0..self.obs_dim {
                if (self.probe_sn[p][i] - self.probe_s[p][i]).abs() > OUTLIER_JUMP_STD * g_std[i] {
                    is_jump = true;
                    break;
                }
            }
            if is_jump {
                continue;
            }
            mw.predict_raw(
                self.obs_dim, self.act_dim, &self.probe_s[p], &self.probe_a[p], mu, std_own,
                &mut pred, &mut hid,
            );
            for i in 0..self.obs_dim {
                en[i] = (pred[i] - self.probe_sn[p][i]).abs() / g_std[i];
                zn[i] = (self.probe_s[p][i] - self.probe_sn[p][i]).abs() / g_std[i];
            }
            l_ticks[n_valid] = topk_mean(&en, self.obs_dim, self.top_k);
            z_ticks[n_valid] = topk_mean(&zn, self.obs_dim, self.top_k);
            n_valid += 1;
        }
        // Fallback if almost all probe ticks were extreme jumps
        if n_valid < 4 {
            n_valid = 0;
            for p in 0..PROBE_WIN {
                mw.predict_raw(
                    self.obs_dim, self.act_dim, &self.probe_s[p], &self.probe_a[p], mu, std_own,
                    &mut pred, &mut hid,
                );
                for i in 0..self.obs_dim {
                    en[i] = (pred[i] - self.probe_sn[p][i]).abs() / g_std[i];
                    zn[i] = (self.probe_s[p][i] - self.probe_sn[p][i]).abs() / g_std[i];
                }
                l_ticks[n_valid] = topk_mean(&en, self.obs_dim, self.top_k);
                z_ticks[n_valid] = topk_mean(&zn, self.obs_dim, self.top_k);
                n_valid += 1;
            }
        }
        // Upper-trimmed linear mean: drop the 2 highest-error ticks when enough clean ticks exist.
        for i in 1..n_valid {
            let kl = l_ticks[i];
            let mut j = i;
            while j > 0 && l_ticks[j - 1] > kl {
                l_ticks[j] = l_ticks[j - 1];
                j -= 1;
            }
            l_ticks[j] = kl;
            let kz = z_ticks[i];
            let mut m = i;
            while m > 0 && z_ticks[m - 1] > kz {
                z_ticks[m] = z_ticks[m - 1];
                m -= 1;
            }
            z_ticks[m] = kz;
        }
        let keep = if n_valid >= 8 { n_valid - 2 } else { n_valid.max(1) };
        let mut l_sum = 0.0f32;
        let mut z_sum = 0.0f32;
        for i in 0..keep {
            l_sum += l_ticks[i];
            z_sum += z_ticks[i];
        }
        (l_sum / keep as f32, z_sum / keep as f32)
    }

    fn resolve_probe(&mut self, archive: &mut GermlineArchive, tel: &mut CruiseTelemetry) -> Option<usize> {
        let g_std = self.obs_std();
        // Returns (trimmed_linear_err, trimmed_persistence_zero_delta_err)
        let (cur_lin, zero_lin) = self.eval_probe_weights(&self.w, &self.obs_mu, &g_std, &g_std);

        let mut best_idx: i32 = -1;
        let mut best_lin = f32::INFINITY;
        let mut best_base = 0.0f32;
        for i in 0..archive.len {
            let slot = &archive.slots[i];
            if !slot.active {
                continue;
            }
            let (e_lin, _) = self.eval_probe_weights(&slot.mon_w, &slot.obs_mu, &slot.obs_std, &g_std);
            if e_lin < best_lin {
                best_lin = e_lin;
                best_idx = i as i32;
                best_base = slot.baseline_topk;
            }
        }

        self.probing = false;
        self.probe_len = 0;
        self.reset_surprise();

        let confirm = cur_lin / self.last_pre_topk.max(MELT_BASE_FLOOR);
        let is_trans = confirm < CONFIRM_MIN_RATIO;
        let _ = best_base;
        // Persistence-relative skill check (best_lin < RECALL_SKILL_RATIO * zero_lin) mathematically
        // blocks blurry delta≈0 and opposite-polarity archive slots from ever beating a sharp model!
        let has_skill = zero_lin >= 0.05 && best_lin < RECALL_SKILL_RATIO * zero_lin;
        let recalled = !is_trans
            && best_idx >= 0
            && cur_lin >= RECALL_MIN_CUR_LIN
            && best_lin < RECALL_LIN_RATIO * cur_lin
            && best_lin < RECALL_LIN_ABS_THRESH
            && has_skill;

        tel.melt_triggered = 1;
        tel.arch_idx = best_idx;
        tel.confirm_ratio = confirm;
        tel.cur_lin_topk = cur_lin;
        tel.cur_topk = cur_lin;
        tel.best_topk = if best_idx >= 0 { best_lin } else { cur_lin };
        tel.cancelled_transient = is_trans as u8;
        tel.recalled = recalled as u8;

        if is_trans {
            self.melt_count = self.melt_count.saturating_sub(1);
            self.cooldown = 120;
            return None;
        }
        if recalled {
            let idx = best_idx as usize;
            let slot = &mut archive.slots[idx];
            self.w = slot.mon_w;
            self.obs_mu = slot.obs_mu;
            for i in 0..self.obs_dim {
                let s = slot.obs_std[i].max(1e-2);
                self.obs_var[i] = s * s;
                if self.obs_var[i] > self.peak_obs_var[i] {
                    self.peak_obs_var[i] = self.obs_var[i];
                }
            }
            self.pre_melt_topk = (2.0 * slot.baseline_topk.max(0.002)).sqrt().max(MELT_BASE_FLOOR);
            self.calm_h_ema = slot.baseline_topk.max(0.01);
            slot.last_used = self.step_count;
            self.recall_hits += 1;
            self.cooldown = 250;
            return Some(idx);
        }

        // Novel regime: reset monitor cleanly (start pre_melt_topk at settling baseline,
        // decaying smoothly toward MELT_BASE_FLOOR as online SGD converges).
        self.w = MonitorWeights::init_seeded(self.step_count.wrapping_add(7));
        self.pre_melt_topk = MELT_INIT_BASELINE;
        self.calm_h_ema = 0.04;
        self.cooldown = 250;
        None
    }
}

/// Unified stateful Stage 6 runtime holding VM + Monitor + GermlineArchive(8) + cached (last_obs, last_act).
pub struct Stage6Runtime {
    pub vm: PtgeVm,
    pub monitor: DynMonitor,
    pub archive: GermlineArchive,
    pub last_obs: [f32; MAX_OBS],
    pub last_act: [f32; MAX_ACT],
    pub has_prev: bool,
}

impl Stage6Runtime {
    pub fn new(obs_dim: usize, act_dim: usize, seed: u64) -> Self {
        Self {
            vm: PtgeVm::new(),
            monitor: DynMonitor::new(obs_dim, act_dim, seed),
            archive: GermlineArchive::new(),
            last_obs: [0.0; MAX_OBS],
            last_act: [0.0; MAX_ACT],
            has_prev: false,
        }
    }

    pub fn save_current_to_archive(&mut self, recent_ep_ret: f32) -> i32 {
        let slot = ArchiveSlot {
            active: true,
            mon_w: self.monitor.w,
            obs_mu: self.monitor.obs_mu,
            obs_std: self.monitor.obs_std(),
            prog: self.vm.prog,
            prog_len: self.vm.prog_len,
            consts: self.vm.consts,
            baseline_topk: self.monitor.calm_h_ema.max(0.01),
            recent_ep_ret,
            last_used: self.monitor.step_count,
        };
        self.archive.save_slot(slot)
    }

    /// Stateful single-crossing FULL_CRUISE tick:
    /// 1. If `!is_reset && has_prev`: run monitor.step(last_obs, last_act, obs_t) + archive hot-swap.
    /// 2. Evaluate `act_t = vm.eval(obs_t)` with active (or freshly recalled) bytecode program.
    /// 3. Cache `(obs_t, act_t)` with `has_prev = true`.
    #[inline]
    pub fn cruise_tick(&mut self, obs_t: &[f32], act_out: &mut [f32], is_reset: bool) -> CruiseTelemetry {
        let mut tel = CruiseTelemetry { arch_idx: -1, ..Default::default() };
        if !is_reset && self.has_prev {
            if let Some(recalled_idx) =
                self.monitor.step_transition(&self.last_obs, &self.last_act, obs_t, &mut self.archive, &mut tel)
            {
                // Zero-wake hot-swap of BOTH monitor weights AND PTGE bytecode program!
                let slot = &self.archive.slots[recalled_idx];
                self.vm.prog = slot.prog;
                self.vm.prog_len = slot.prog_len;
                self.vm.consts = slot.consts;
            }
        }
        let (vm_status, ops) = self.vm.eval(obs_t, act_out);
        tel.status = vm_status as u8;
        tel.ops_used = ops;
        tel.fault_count = self.vm.fault_count as u32;

        let od = self.monitor.obs_dim.min(obs_t.len());
        let ad = self.monitor.act_dim.min(act_out.len());
        self.last_obs[..od].copy_from_slice(&obs_t[..od]);
        self.last_act[..ad].copy_from_slice(&act_out[..ad]);
        self.has_prev = true;
        tel
    }
}
