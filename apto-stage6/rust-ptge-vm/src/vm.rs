//! Flat, acyclic, zero-allocation PTGE Bytecode VM with non-LQR ops & NaN/Inf guards.

pub const MAX_OPS: usize = 128;
pub const MAX_REGS: usize = 32;
pub const MAX_CONSTS: usize = 32;
pub const OUT_REG_BASE: usize = 28; // regs[28..32] hold action outputs

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpCode {
    Nop = 0,
    LoadConst = 1, // dst = consts[a]
    LoadObs = 2,   // dst = obs[a] (already mirrored in regs[a], explicit copy)
    Add = 3,       // dst = regs[a] + regs[b]
    Sub = 4,       // dst = regs[a] - regs[b]
    Mul = 5,       // dst = regs[a] * regs[b]
    DivSafe = 6,   // dst = if |regs[b]| < 1e-6 { 0.0 } else { regs[a] / regs[b] }
    Sin = 7,       // dst = sin(regs[a])
    Cos = 8,       // dst = cos(regs[a])
    Tanh = 9,      // dst = tanh(regs[a])
    Clip = 10,     // dst = clamp(regs[a], regs[b], regs[c])
    IfGt = 11,     // dst = if regs[a] > regs[b] { regs[c] } else { regs[d] }
    Relu = 12,     // dst = max(0.0, regs[a])
    AbsMul = 13,   // dst = regs[a] * |regs[a]|
    Halt = 14,     // stop execution cleanly
}

impl OpCode {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Nop),
            1 => Some(Self::LoadConst),
            2 => Some(Self::LoadObs),
            3 => Some(Self::Add),
            4 => Some(Self::Sub),
            5 => Some(Self::Mul),
            6 => Some(Self::DivSafe),
            7 => Some(Self::Sin),
            8 => Some(Self::Cos),
            9 => Some(Self::Tanh),
            10 => Some(Self::Clip),
            11 => Some(Self::IfGt),
            12 => Some(Self::Relu),
            13 => Some(Self::AbsMul),
            14 => Some(Self::Halt),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmStatus {
    Ok = 0,
    InvalidProgram = 1,
    NonFinite = 2,
    BudgetExceeded = 3,
}

/// Fixed 6-byte C-ABI instruction cleanly carrying (op, dst, a, b, c, d) for branchless IF_GT.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Instruction {
    pub op: u8,
    pub dst: u8,
    pub a: u8,
    pub b: u8,
    pub c: u8,
    pub d: u8,
}

impl Instruction {
    pub const fn new(op: OpCode, dst: u8, a: u8, b: u8, c: u8, d: u8) -> Self {
        Self { op: op as u8, dst, a, b, c, d }
    }
}

#[derive(Clone, Copy)]
pub struct PtgeVm {
    pub prog: [Instruction; MAX_OPS],
    pub prog_len: u8,
    pub consts: [f32; MAX_CONSTS],
    pub regs: [f32; MAX_REGS],
    pub fault_count: u64,
}

impl Default for PtgeVm {
    fn default() -> Self {
        Self::new()
    }
}

impl PtgeVm {
    pub fn new() -> Self {
        Self {
            prog: [Instruction::default(); MAX_OPS],
            prog_len: 0,
            consts: [0.0; MAX_CONSTS],
            regs: [0.0; MAX_REGS],
            fault_count: 0,
        }
    }

    pub fn load_program(&mut self, prog: &[Instruction], consts: &[f32]) -> VmStatus {
        if prog.len() > MAX_OPS || consts.len() > MAX_CONSTS {
            return VmStatus::InvalidProgram;
        }
        for &cv in consts {
            if !cv.is_finite() {
                return VmStatus::InvalidProgram;
            }
        }
        for ins in prog {
            let Some(op) = OpCode::from_u8(ins.op) else {
                return VmStatus::InvalidProgram;
            };
            if (ins.dst as usize) >= MAX_REGS {
                return VmStatus::InvalidProgram;
            }
            match op {
                OpCode::LoadConst => {
                    if (ins.a as usize) >= MAX_CONSTS {
                        return VmStatus::InvalidProgram;
                    }
                }
                OpCode::Nop | OpCode::Halt => {}
                OpCode::LoadObs | OpCode::Sin | OpCode::Cos | OpCode::Tanh | OpCode::Relu | OpCode::AbsMul => {
                    if (ins.a as usize) >= MAX_REGS {
                        return VmStatus::InvalidProgram;
                    }
                }
                OpCode::Add | OpCode::Sub | OpCode::Mul | OpCode::DivSafe => {
                    if (ins.a as usize) >= MAX_REGS || (ins.b as usize) >= MAX_REGS {
                        return VmStatus::InvalidProgram;
                    }
                }
                OpCode::Clip => {
                    if (ins.a as usize) >= MAX_REGS
                        || (ins.b as usize) >= MAX_REGS
                        || (ins.c as usize) >= MAX_REGS
                    {
                        return VmStatus::InvalidProgram;
                    }
                }
                OpCode::IfGt => {
                    if (ins.a as usize) >= MAX_REGS
                        || (ins.b as usize) >= MAX_REGS
                        || (ins.c as usize) >= MAX_REGS
                        || (ins.d as usize) >= MAX_REGS
                    {
                        return VmStatus::InvalidProgram;
                    }
                }
            }
        }

        self.prog = [Instruction::default(); MAX_OPS];
        self.consts = [0.0; MAX_CONSTS];
        self.prog[..prog.len()].copy_from_slice(prog);
        self.prog_len = prog.len() as u8;
        self.consts[..consts.len()].copy_from_slice(consts);
        VmStatus::Ok
    }

    /// Evaluate the flat acyclic bytecode program in O(prog_len) <= 128 ops with zero allocation.
    #[inline]
    pub fn eval(&mut self, obs: &[f32], act_out: &mut [f32]) -> (VmStatus, u32) {
        self.regs = [0.0; MAX_REGS];
        let obs_copy = obs.len().min(OUT_REG_BASE);
        for i in 0..obs_copy {
            let v = obs[i];
            if !v.is_finite() {
                self.fault_count += 1;
                for o in act_out.iter_mut() {
                    *o = 0.0;
                }
                return (VmStatus::NonFinite, 0);
            }
            self.regs[i] = v;
        }

        let len = self.prog_len as usize;
        if len > MAX_OPS {
            self.fault_count += 1;
            for o in act_out.iter_mut() {
                *o = 0.0;
            }
            return (VmStatus::BudgetExceeded, 0);
        }

        let mut ops_used: u32 = 0;
        for pc in 0..len {
            let ins = self.prog[pc];
            ops_used += 1;
            let dst = ins.dst as usize;
            let a = ins.a as usize;
            let b = ins.b as usize;
            let c = ins.c as usize;
            let d = ins.d as usize;

            let res: f32 = match OpCode::from_u8(ins.op) {
                Some(OpCode::Nop) => continue,
                Some(OpCode::Halt) => break,
                Some(OpCode::LoadConst) => self.consts[a],
                Some(OpCode::LoadObs) => self.regs[a],
                Some(OpCode::Add) => self.regs[a] + self.regs[b],
                Some(OpCode::Sub) => self.regs[a] - self.regs[b],
                Some(OpCode::Mul) => self.regs[a] * self.regs[b],
                Some(OpCode::DivSafe) => {
                    let den = self.regs[b];
                    if den.abs() < 1e-6 {
                        0.0
                    } else {
                        self.regs[a] / den
                    }
                }
                Some(OpCode::Sin) => self.regs[a].sin(),
                Some(OpCode::Cos) => self.regs[a].cos(),
                Some(OpCode::Tanh) => self.regs[a].tanh(),
                Some(OpCode::Clip) => {
                    let lo = self.regs[b];
                    let hi = self.regs[c];
                    self.regs[a].clamp(lo.min(hi), lo.max(hi))
                }
                Some(OpCode::IfGt) => {
                    if self.regs[a] > self.regs[b] {
                        self.regs[c]
                    } else {
                        self.regs[d]
                    }
                }
                Some(OpCode::Relu) => self.regs[a].max(0.0),
                Some(OpCode::AbsMul) => {
                    let x = self.regs[a];
                    x * x.abs()
                }
                None => {
                    self.fault_count += 1;
                    for o in act_out.iter_mut() {
                        *o = 0.0;
                    }
                    return (VmStatus::InvalidProgram, ops_used);
                }
            };

            if !res.is_finite() {
                self.fault_count += 1;
                for o in act_out.iter_mut() {
                    *o = 0.0;
                }
                return (VmStatus::NonFinite, ops_used);
            }
            self.regs[dst] = res;
        }

        let n_act = act_out.len().min(MAX_REGS - OUT_REG_BASE);
        for i in 0..n_act {
            let v = self.regs[OUT_REG_BASE + i];
            if !v.is_finite() {
                self.fault_count += 1;
                for o in act_out.iter_mut() {
                    *o = 0.0;
                }
                return (VmStatus::NonFinite, ops_used);
            }
            act_out[i] = v;
        }
        (VmStatus::Ok, ops_used)
    }
}

/// Realistic 48-instruction non-LQR control program exercising SIN, COS, TANH,
/// ABS_MUL, RELU, DIV_SAFE, IF_GT (deadzone + switching), CLIP, and HALT.
pub fn build_non_lqr_benchmark_program() -> (Vec<Instruction>, Vec<f32>) {
    let consts = vec![
        0.0,   // c0: zero
        1.0,   // c1: one
        -1.0,  // c2: neg one
        3.0,   // c3: act hi
        -3.0,  // c4: act lo
        0.015, // c5: deadzone threshold
        8.5,   // c6: k_theta
        1.8,   // c7: k_thetadot
        0.65,  // c8: k_x
        0.35,  // c9: k_xdot
        0.45,  // c10: nonlinear sin gain
        0.22,  // c11: quadratic drag gain
        0.15,  // c12: cos energy gain
        0.5,   // c13: half
        2.0,   // c14: two
        0.05,  // c15: denom eps bias
        0.75,  // c16: switch gain hi
        0.40,  // c17: switch gain lo
    ];

    use OpCode::*;
    let prog = vec![
        // Load constants into scratch registers r4..r19
        Instruction::new(LoadConst, 4, 0, 0, 0, 0),   // 0
        Instruction::new(LoadConst, 5, 5, 0, 0, 0),   // 1: deadzone
        Instruction::new(LoadConst, 6, 6, 0, 0, 0),   // 2: k_theta
        Instruction::new(LoadConst, 7, 7, 0, 0, 0),   // 3: k_thetadot
        Instruction::new(LoadConst, 8, 8, 0, 0, 0),   // 4: k_x
        Instruction::new(LoadConst, 9, 9, 0, 0, 0),   // 5: k_xdot
        Instruction::new(LoadConst, 10, 10, 0, 0, 0), // 6: sin gain
        Instruction::new(LoadConst, 11, 11, 0, 0, 0), // 7: drag gain
        Instruction::new(LoadConst, 12, 12, 0, 0, 0), // 8: cos gain
        Instruction::new(LoadConst, 13, 13, 0, 0, 0), // 9: 0.5
        Instruction::new(LoadConst, 14, 14, 0, 0, 0), // 10: 2.0
        Instruction::new(LoadConst, 15, 15, 0, 0, 0), // 11: 0.05
        Instruction::new(LoadConst, 16, 16, 0, 0, 0), // 12: 0.75
        Instruction::new(LoadConst, 17, 17, 0, 0, 0), // 13: 0.40
        Instruction::new(LoadConst, 18, 4, 0, 0, 0),  // 14: -3.0
        Instruction::new(LoadConst, 19, 3, 0, 0, 0),  // 15: +3.0
        // Linear PD core
        Instruction::new(Mul, 20, 1, 6, 0, 0),        // 16: theta * k_theta
        Instruction::new(Mul, 21, 3, 7, 0, 0),        // 17: thetadot * k_thetadot
        Instruction::new(Add, 22, 20, 21, 0, 0),      // 18: u_pd
        Instruction::new(Mul, 20, 0, 8, 0, 0),        // 19: x * k_x
        Instruction::new(Mul, 21, 2, 9, 0, 0),        // 20: xdot * k_xdot
        Instruction::new(Add, 20, 20, 21, 0, 0),      // 21: u_cart
        Instruction::new(Add, 22, 22, 20, 0, 0),      // 22: u_lin
        // Nonlinear trig & energy shaping
        Instruction::new(Sin, 20, 1, 0, 0, 0),        // 23: sin(theta)
        Instruction::new(Cos, 21, 1, 0, 0, 0),        // 24: cos(theta)
        Instruction::new(Mul, 23, 20, 10, 0, 0),      // 25: sin_gain * sin(theta)
        Instruction::new(Add, 22, 22, 23, 0, 0),      // 26
        Instruction::new(Sub, 23, 14, 21, 0, 0),      // 27: 2 - cos(theta)
        Instruction::new(DivSafe, 24, 20, 23, 0, 0),  // 28: sin(theta) / (2 - cos(theta))
        Instruction::new(Mul, 24, 24, 12, 0, 0),      // 29
        Instruction::new(Add, 22, 22, 24, 0, 0),      // 30
        // Quadratic drag / piecewise damping
        Instruction::new(AbsMul, 23, 3, 0, 0, 0),     // 31: thetadot * |thetadot|
        Instruction::new(Mul, 23, 23, 11, 0, 0),      // 32
        Instruction::new(Add, 22, 22, 23, 0, 0),      // 33
        Instruction::new(AbsMul, 23, 2, 0, 0, 0),     // 34: xdot * |xdot|
        Instruction::new(Mul, 23, 23, 15, 0, 0),      // 35
        Instruction::new(Add, 22, 22, 23, 0, 0),      // 36
        // Smooth tanh saturation + piecewise energy switch (IF_GT)
        Instruction::new(Mul, 24, 22, 13, 0, 0),      // 37: 0.5 * u
        Instruction::new(Tanh, 24, 24, 0, 0, 0),      // 38: tanh(0.5 * u)
        Instruction::new(Mul, 25, 24, 19, 0, 0),      // 39: 3 * tanh(0.5 * u)
        Instruction::new(Relu, 26, 21, 0, 0, 0),      // 40: relu(cos(theta))
        Instruction::new(IfGt, 26, 26, 13, 16, 17),   // 41: gain = (relu(cos) > 0.5) ? 0.75 : 0.40
        Instruction::new(Mul, 25, 25, 26, 0, 0),      // 42
        // Piecewise deadzone on small |theta|
        Instruction::new(AbsMul, 27, 1, 0, 0, 0),     // 43: theta * |theta|
        Instruction::new(IfGt, 27, 27, 5, 25, 22),    // 44: switch between smooth & direct PD
        // Final saturation into output register r28
        Instruction::new(Tanh, 24, 27, 0, 0, 0),      // 45
        Instruction::new(Mul, 24, 24, 19, 0, 0),      // 46
        Instruction::new(Clip, 28, 24, 18, 19, 0),    // 47: act[0] = clamp(u, -3, 3)
        Instruction::new(Halt, 0, 0, 0, 0, 0),        // 48
    ];
    (prog, consts)
}
