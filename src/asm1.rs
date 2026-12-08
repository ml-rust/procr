//! IWA Activated Sludge Model No. 1 (ASM1).
//!
//! Implements the 13-state, 8-process Petersen stoichiometric matrix and Monod kinetic
//! rate laws defined by Henze et al. (1987, 2000) and the IWA Benchmark Simulation Model
//! No. 1 (BSM1).
//!
//! # Units
//!
//! - Organic state variables (`S_I`, `S_S`, `X_I`, `X_S`, `X_BH`, `X_BA`, `X_P`): `g COD / m^3`
//! - Dissolved oxygen (`S_O`): `g (-COD) / m^3` (equivalent to `g O2 / m^3`)
//! - Nitrogen state variables (`S_NO`, `S_NH`, `S_ND`, `X_ND`): `g N / m^3`
//! - Alkalinity (`S_ALK`): `mol HCO3- / m^3`
//! - Time: days (`d`)

use numr::dtype::DType;
use numr::prelude::{CpuDevice, CpuRuntime, MatmulOps, Runtime, RuntimeClient, Tensor};
use serde::{Deserialize, Serialize};

use crate::error::{ProcessError, Result};

/// Number of state variables in IWA ASM1.
pub const ASM1_STATE_COUNT: usize = 13;

/// Number of kinetic processes in IWA ASM1.
pub const ASM1_PROCESS_COUNT: usize = 8;

/// Oxygen equivalence of nitrate reduced to dinitrogen gas (`g O2 / g N`).
///
/// Matches the IWA ASM1 constant `2.86` (from `(5 * 8) / 14 = 2.857...`).
pub const O2_PER_NO3_TO_N2: f64 = 2.86;

/// Oxygen equivalence of ammonium oxidized to nitrate (`g O2 / g N`).
///
/// Matches the IWA ASM1 constant `4.57` (from `(8 * 8) / 14 = 4.571...`).
pub const O2_PER_NH4_TO_NO3: f64 = 4.57;

/// Electron-equivalent COD of reduced nitrogen (`NH4+` / organic N) relative to `N2` (`g COD / g N`).
///
/// Satisfies `O2_PER_NH4_TO_NO3 - O2_PER_NO3_TO_N2 = 1.71`.
pub const COD_REDUCED_N_REL_N2: f64 = O2_PER_NH4_TO_NO3 - O2_PER_NO3_TO_N2;

/// Molar mass of nitrogen (`g / mol`).
const MOLAR_MASS_N: f64 = 14.0;

/// 13-component state vector (or reaction-rate vector) for IWA ASM1.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Asm1State {
    /// Soluble inert organic matter `S_I` (`g COD / m^3`).
    pub s_i: f64,
    /// Readily biodegradable substrate `S_S` (`g COD / m^3`).
    pub s_s: f64,
    /// Particulate inert organic matter `X_I` (`g COD / m^3`).
    pub x_i: f64,
    /// Slowly biodegradable substrate `X_S` (`g COD / m^3`).
    pub x_s: f64,
    /// Active heterotrophic biomass `X_B,H` (`g COD / m^3`).
    pub x_bh: f64,
    /// Active autotrophic biomass `X_B,A` (`g COD / m^3`).
    pub x_ba: f64,
    /// Particulate products arising from biomass decay `X_P` (`g COD / m^3`).
    pub x_p: f64,
    /// Dissolved oxygen `S_O` (`g O2 / m^3`, negative COD).
    pub s_o: f64,
    /// Nitrate and nitrite nitrogen `S_NO` (`g N / m^3`).
    pub s_no: f64,
    /// Ammonium plus ammonia nitrogen `S_NH` (`g N / m^3`).
    pub s_nh: f64,
    /// Soluble biodegradable organic nitrogen `S_ND` (`g N / m^3`).
    pub s_nd: f64,
    /// Particulate biodegradable organic nitrogen `X_ND` (`g N / m^3`).
    pub x_nd: f64,
    /// Alkalinity `S_ALK` (`mol HCO3- / m^3`).
    pub s_alk: f64,
}

impl Asm1State {
    /// Converts the 13 ASM1 components into a fixed-size array in canonical IWA order.
    #[must_use]
    pub const fn to_array(&self) -> [f64; ASM1_STATE_COUNT] {
        [
            self.s_i, self.s_s, self.x_i, self.x_s, self.x_bh, self.x_ba, self.x_p, self.s_o,
            self.s_no, self.s_nh, self.s_nd, self.x_nd, self.s_alk,
        ]
    }

    /// Constructs an [`Asm1State`] from a 13-element array in canonical IWA order.
    #[must_use]
    pub const fn from_array(v: [f64; ASM1_STATE_COUNT]) -> Self {
        Self {
            s_i: v[0],
            s_s: v[1],
            x_i: v[2],
            x_s: v[3],
            x_bh: v[4],
            x_ba: v[5],
            x_p: v[6],
            s_o: v[7],
            s_no: v[8],
            s_nh: v[9],
            s_nd: v[10],
            x_nd: v[11],
            s_alk: v[12],
        }
    }

    /// Checks that all state concentrations are finite and non-negative.
    pub fn validate(&self) -> Result<()> {
        let values = self.to_array();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(ProcessError::InvalidState(
                "ASM1 state contains non-finite value",
            ));
        }
        if values.iter().any(|&v| v < 0.0) {
            return Err(ProcessError::InvalidState(
                "ASM1 state concentrations must be >= 0",
            ));
        }
        Ok(())
    }
}

/// Stoichiometric and kinetic parameters for IWA ASM1.
///
/// [`Default`] provides the standard IWA ASM1 / BSM1 parameter set at 20 °C.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Asm1Parameters {
    // --- Stoichiometric parameters ---
    /// Autotrophic yield `Y_A` (`g cell COD formed / g N oxidized`).
    pub y_a: f64,
    /// Heterotrophic yield `Y_H` (`g cell COD formed / g COD oxidized`).
    pub y_h: f64,
    /// Fraction of biomass yielding particulate products `f_P` (dimensionless).
    pub f_p: f64,
    /// Mass of N per mass of COD in biomass `i_XB` (`g N / g COD`).
    pub i_xb: f64,
    /// Mass of N per mass of COD in particulate products `i_XP` (`g N / g COD`).
    pub i_xp: f64,

    // --- Kinetic parameters ---
    /// Maximum specific growth rate for heterotrophs `mu_H` (`d^-1`).
    pub mu_h: f64,
    /// Half-saturation coefficient for heterotrophs `K_S` (`g COD / m^3`).
    pub k_s: f64,
    /// Oxygen half-saturation coefficient for heterotrophs `K_O,H` (`g O2 / m^3`).
    pub k_oh: f64,
    /// Nitrate half-saturation coefficient for denitrifying heterotrophs `K_NO` (`g NO3-N / m^3`).
    pub k_no: f64,
    /// Decay coefficient for heterotrophs `b_H` (`d^-1`).
    pub b_h: f64,
    /// Correction factor for anoxic heterotrophic growth `eta_g` (dimensionless).
    pub eta_g: f64,
    /// Correction factor for anoxic hydrolysis `eta_h` (dimensionless).
    pub eta_h: f64,
    /// Maximum specific hydrolysis rate `k_h` (`g slowly biodegradable COD / (g cell COD * d)`).
    pub k_h: f64,
    /// Half-saturation coefficient for hydrolysis `K_X` (`g slowly biodegradable COD / g cell COD`).
    pub k_x: f64,
    /// Maximum specific growth rate for autotrophs `mu_A` (`d^-1`).
    pub mu_a: f64,
    /// Ammonia half-saturation coefficient for autotrophs `K_NH` (`g NH3-N / m^3`).
    pub k_nh: f64,
    /// Oxygen half-saturation coefficient for autotrophs `K_O,A` (`g O2 / m^3`).
    pub k_oa: f64,
    /// Decay coefficient for autotrophs `b_A` (`d^-1`).
    pub b_a: f64,
    /// Ammonification rate `k_a` (`m^3 / (g COD * d)`).
    pub k_a: f64,
}

impl Default for Asm1Parameters {
    fn default() -> Self {
        Self::default_20c()
    }
}

impl Asm1Parameters {
    /// Returns the standard IWA ASM1 parameter set at 20 °C.
    #[must_use]
    pub const fn default_20c() -> Self {
        Self {
            y_a: 0.24,
            y_h: 0.67,
            f_p: 0.08,
            i_xb: 0.08,
            i_xp: 0.06,
            mu_h: 6.0,
            k_s: 20.0,
            k_oh: 0.20,
            k_no: 0.50,
            b_h: 0.62,
            eta_g: 0.80,
            eta_h: 0.40,
            k_h: 3.0,
            k_x: 0.03,
            mu_a: 0.80,
            k_nh: 1.0,
            k_oa: 0.40,
            b_a: 0.15,
            k_a: 0.08,
        }
    }

    /// Checks that all stoichiometric and kinetic parameters lie within physical bounds.
    pub fn validate(&self) -> Result<()> {
        let all = [
            self.y_a, self.y_h, self.f_p, self.i_xb, self.i_xp, self.mu_h, self.k_s, self.k_oh,
            self.k_no, self.b_h, self.eta_g, self.eta_h, self.k_h, self.k_x, self.mu_a, self.k_nh,
            self.k_oa, self.b_a, self.k_a,
        ];
        if all.iter().any(|v| !v.is_finite()) {
            return Err(ProcessError::InvalidParameter(
                "ASM1 parameter contains non-finite value",
            ));
        }
        if self.y_a <= 0.0 || self.y_a >= O2_PER_NH4_TO_NO3 {
            return Err(ProcessError::InvalidParameter(
                "autotrophic yield y_a must be in (0, 4.57)",
            ));
        }
        if self.y_h <= 0.0 || self.y_h >= 1.0 {
            return Err(ProcessError::InvalidParameter(
                "heterotrophic yield y_h must be in (0, 1)",
            ));
        }
        if !(0.0..=1.0).contains(&self.f_p) {
            return Err(ProcessError::InvalidParameter("f_p must be in [0, 1]"));
        }
        if self.i_xb < 0.0 || self.i_xp < 0.0 {
            return Err(ProcessError::InvalidParameter(
                "nitrogen content fractions i_xb and i_xp must be >= 0",
            ));
        }
        if self.f_p * self.i_xp > self.i_xb {
            return Err(ProcessError::InvalidParameter(
                "f_p * i_xp must not exceed i_xb",
            ));
        }
        if self.k_s <= 0.0
            || self.k_oh <= 0.0
            || self.k_no <= 0.0
            || self.k_x <= 0.0
            || self.k_nh <= 0.0
            || self.k_oa <= 0.0
        {
            return Err(ProcessError::InvalidParameter(
                "half-saturation coefficients must be > 0",
            ));
        }
        if self.mu_h < 0.0
            || self.b_h < 0.0
            || self.eta_g < 0.0
            || self.eta_h < 0.0
            || self.k_h < 0.0
            || self.mu_a < 0.0
            || self.b_a < 0.0
            || self.k_a < 0.0
        {
            return Err(ProcessError::InvalidParameter(
                "kinetic rates and correction factors must be >= 0",
            ));
        }
        Ok(())
    }
}

/// The 8 kinetic process rates `rho_1..rho_8` for IWA ASM1.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Asm1ProcessRates {
    /// Process 1: Aerobic growth of heterotrophs (`g COD / (m^3 * d)`).
    pub aerobic_het_growth: f64,
    /// Process 2: Anoxic growth of heterotrophs (`g COD / (m^3 * d)`).
    pub anoxic_het_growth: f64,
    /// Process 3: Aerobic growth of autotrophs (`g COD / (m^3 * d)`).
    pub aerobic_auto_growth: f64,
    /// Process 4: Decay of heterotrophs (`g COD / (m^3 * d)`).
    pub het_decay: f64,
    /// Process 5: Decay of autotrophs (`g COD / (m^3 * d)`).
    pub auto_decay: f64,
    /// Process 6: Ammonification of soluble organic nitrogen (`g N / (m^3 * d)`).
    pub ammonification: f64,
    /// Process 7: Hydrolysis of entrapped organics (`g COD / (m^3 * d)`).
    pub organic_hydrolysis: f64,
    /// Process 8: Hydrolysis of entrapped organic nitrogen (`g N / (m^3 * d)`).
    pub nitrogen_hydrolysis: f64,
}

impl Asm1ProcessRates {
    /// Converts the 8 process rates into a fixed-size array in canonical IWA order.
    #[must_use]
    pub const fn to_array(&self) -> [f64; ASM1_PROCESS_COUNT] {
        [
            self.aerobic_het_growth,
            self.anoxic_het_growth,
            self.aerobic_auto_growth,
            self.het_decay,
            self.auto_decay,
            self.ammonification,
            self.organic_hydrolysis,
            self.nitrogen_hydrolysis,
        ]
    }
}

/// Conservation residuals evaluated on a component reaction-rate vector.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConservationSummary {
    /// Net total COD (electron-equivalent relative to `N2`) rate residual (`g COD / (m^3 * d)`).
    pub cod_rate_residual: f64,
    /// Net total nitrogen rate residual including `N2` denitrification gas sink (`g N / (m^3 * d)`).
    pub nitrogen_rate_residual: f64,
    /// Rate of dinitrogen gas (`N2`) production by anoxic heterotrophic growth (`g N / (m^3 * d)`).
    pub denitrification_n2_rate: f64,
}

/// Builds the `13 x 8` Petersen stoichiometric matrix `nu` where entry `nu[i][j]` is the
/// stoichiometric coefficient of component `i` in process `j`.
pub fn petersen_matrix(
    params: &Asm1Parameters,
) -> Result<[[f64; ASM1_PROCESS_COUNT]; ASM1_STATE_COUNT]> {
    params.validate()?;

    let mut nu = [[0.0_f64; ASM1_PROCESS_COUNT]; ASM1_STATE_COUNT];

    let inv_yh = 1.0 / params.y_h;
    let inv_ya = 1.0 / params.y_a;
    let het_o2 = -(1.0 - params.y_h) * inv_yh;
    let het_no3 = -(1.0 - params.y_h) / (O2_PER_NO3_TO_N2 * params.y_h);
    let auto_o2 = -(O2_PER_NH4_TO_NO3 - params.y_a) * inv_ya;
    let decay_xs = 1.0 - params.f_p;
    let decay_xnd = params.i_xb - params.f_p * params.i_xp;

    // Row 0: S_I (inert soluble) -> all zero
    // Row 1: S_S (readily biodegradable substrate)
    nu[1][0] = -inv_yh;
    nu[1][1] = -inv_yh;
    nu[1][6] = 1.0;

    // Row 2: X_I (inert particulate) -> all zero
    // Row 3: X_S (slowly biodegradable substrate)
    nu[3][3] = decay_xs;
    nu[3][4] = decay_xs;
    nu[3][6] = -1.0;

    // Row 4: X_BH (heterotrophic biomass)
    nu[4][0] = 1.0;
    nu[4][1] = 1.0;
    nu[4][3] = -1.0;

    // Row 5: X_BA (autotrophic biomass)
    nu[5][2] = 1.0;
    nu[5][4] = -1.0;

    // Row 6: X_P (particulate products from decay)
    nu[6][3] = params.f_p;
    nu[6][4] = params.f_p;

    // Row 7: S_O (dissolved oxygen)
    nu[7][0] = het_o2;
    nu[7][2] = auto_o2;

    // Row 8: S_NO (nitrate + nitrite nitrogen)
    nu[8][1] = het_no3;
    nu[8][2] = inv_ya;

    // Row 9: S_NH (ammonium + ammonia nitrogen)
    nu[9][0] = -params.i_xb;
    nu[9][1] = -params.i_xb;
    nu[9][2] = -params.i_xb - inv_ya;
    nu[9][5] = 1.0;

    // Row 10: S_ND (soluble biodegradable organic nitrogen)
    nu[10][5] = -1.0;
    nu[10][7] = 1.0;

    // Row 11: X_ND (particulate biodegradable organic nitrogen)
    nu[11][3] = decay_xnd;
    nu[11][4] = decay_xnd;
    nu[11][7] = -1.0;

    // Row 12: S_ALK (alkalinity, mol HCO3- / m^3)
    nu[12][0] = -params.i_xb / MOLAR_MASS_N;
    nu[12][1] = (1.0 - params.y_h) / (MOLAR_MASS_N * O2_PER_NO3_TO_N2 * params.y_h)
        - params.i_xb / MOLAR_MASS_N;
    nu[12][2] = -params.i_xb / MOLAR_MASS_N - inv_ya / (0.5 * MOLAR_MASS_N);
    nu[12][5] = 1.0 / MOLAR_MASS_N;

    Ok(nu)
}

/// Evaluates the 8 IWA ASM1 kinetic process rates `rho_1..rho_8` at the given state.
pub fn process_rates(state: &Asm1State, params: &Asm1Parameters) -> Result<Asm1ProcessRates> {
    state.validate()?;
    params.validate()?;

    let monod_ss = state.s_s / (params.k_s + state.s_s);
    let monod_oh = state.s_o / (params.k_oh + state.s_o);
    let inhib_oh = params.k_oh / (params.k_oh + state.s_o);
    let monod_no = state.s_no / (params.k_no + state.s_no);
    let monod_nh = state.s_nh / (params.k_nh + state.s_nh);
    let monod_oa = state.s_o / (params.k_oa + state.s_o);

    let aerobic_het_growth = params.mu_h * monod_ss * monod_oh * state.x_bh;
    let anoxic_het_growth =
        params.mu_h * monod_ss * inhib_oh * monod_no * params.eta_g * state.x_bh;
    let aerobic_auto_growth = params.mu_a * monod_nh * monod_oa * state.x_ba;
    let het_decay = params.b_h * state.x_bh;
    let auto_decay = params.b_a * state.x_ba;
    let ammonification = params.k_a * state.s_nd * state.x_bh;

    let hydro_switch = monod_oh + params.eta_h * inhib_oh * monod_no;
    let (organic_hydrolysis, nitrogen_hydrolysis) = if state.x_bh > 0.0 && state.x_s > 0.0 {
        let denom = params.k_x * state.x_bh + state.x_s;
        let factor = params.k_h * state.x_bh * hydro_switch / denom;
        (factor * state.x_s, factor * state.x_nd)
    } else {
        (0.0, 0.0)
    };

    Ok(Asm1ProcessRates {
        aerobic_het_growth,
        anoxic_het_growth,
        aerobic_auto_growth,
        het_decay,
        auto_decay,
        ammonification,
        organic_hydrolysis,
        nitrogen_hydrolysis,
    })
}

/// Builds the `13 x 8` Petersen stoichiometric matrix as a runtime- and dtype-agnostic
/// `numr` [`Tensor`] on `device`.
///
/// Supports [`DType::F64`] and [`DType::F32`]; returns [`ProcessError::UnsupportedDType`]
/// for any other dtype.
pub fn petersen_matrix_tensor<R>(
    params: &Asm1Parameters,
    dtype: DType,
    device: &R::Device,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
{
    let nu = petersen_matrix(params)?;
    let mut nu_flat = [0.0_f64; ASM1_STATE_COUNT * ASM1_PROCESS_COUNT];
    for (row_idx, row) in nu.iter().enumerate() {
        for (col_idx, &val) in row.iter().enumerate() {
            nu_flat[row_idx * ASM1_PROCESS_COUNT + col_idx] = val;
        }
    }

    let shape = [ASM1_STATE_COUNT, ASM1_PROCESS_COUNT];
    match dtype {
        DType::F64 => Tensor::<R>::from_slice(&nu_flat, &shape, device)
            .map_err(|err| ProcessError::TensorOp(err.to_string())),
        DType::F32 => {
            let nu_f32: [f32; ASM1_STATE_COUNT * ASM1_PROCESS_COUNT] = nu_flat.map(|v| v as f32);
            Tensor::<R>::from_slice(&nu_f32, &shape, device)
                .map_err(|err| ProcessError::TensorOp(err.to_string()))
        }
        other => Err(ProcessError::UnsupportedDType(other)),
    }
}

/// Evaluates component net reaction rates `R = nu @ rho` on any `numr` runtime (`CPU`, `CUDA`,
/// `WGPU`) in `F64` or `F32`.
///
/// - `nu`: Petersen stoichiometric matrix tensor of shape `[13, 8]`
/// - `rho`: Process rate tensor of shape `[8, 1]` (single reactor) or `[8, N]` (batch of `N`
///   reactors/cells)
///
/// Returns a `[13, N]` tensor on the same runtime and dtype as `nu` and `rho`.
pub fn reaction_rates_tensor<R, C>(client: &C, nu: &Tensor<R>, rho: &Tensor<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R> + MatmulOps<R>,
{
    let nu_dtype = nu.dtype();
    if !matches!(nu_dtype, DType::F64 | DType::F32) {
        return Err(ProcessError::UnsupportedDType(nu_dtype));
    }
    if rho.dtype() != nu_dtype {
        return Err(ProcessError::ShapeMismatch(
            "nu and rho tensors must have matching DType",
        ));
    }
    if nu.shape() != [ASM1_STATE_COUNT, ASM1_PROCESS_COUNT] {
        return Err(ProcessError::ShapeMismatch(
            "Petersen matrix tensor nu must have shape [13, 8]",
        ));
    }
    let rho_shape = rho.shape();
    if rho_shape.len() != 2 || rho_shape[0] != ASM1_PROCESS_COUNT || rho_shape[1] == 0 {
        return Err(ProcessError::ShapeMismatch(
            "process rate tensor rho must have shape [8, N] with N >= 1",
        ));
    }

    client
        .matmul(nu, rho)
        .map_err(|err| ProcessError::TensorOp(err.to_string()))
}

/// Evaluates the 13 component net reaction rates as a `[13, 1]` tensor on any `numr` runtime
/// (`CPU`, `CUDA`, `WGPU`) in `F64` or `F32`.
pub fn component_reaction_rates<R, C>(
    client: &C,
    state: &Asm1State,
    params: &Asm1Parameters,
    dtype: DType,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R> + MatmulOps<R>,
{
    let device = client.device();
    let nu_tensor = petersen_matrix_tensor::<R>(params, dtype, device)?;
    let rho_arr = process_rates(state, params)?.to_array();

    let rho_tensor = match dtype {
        DType::F64 => Tensor::<R>::from_slice(&rho_arr, &[ASM1_PROCESS_COUNT, 1], device)
            .map_err(|err| ProcessError::TensorOp(err.to_string()))?,
        DType::F32 => {
            let rho_f32: [f32; ASM1_PROCESS_COUNT] = rho_arr.map(|v| v as f32);
            Tensor::<R>::from_slice(&rho_f32, &[ASM1_PROCESS_COUNT, 1], device)
                .map_err(|err| ProcessError::TensorOp(err.to_string()))?
        }
        other => return Err(ProcessError::UnsupportedDType(other)),
    };

    reaction_rates_tensor(client, &nu_tensor, &rho_tensor)
}

/// Convenience CPU `F64` wrapper evaluating the 13 component net reaction rates `r = nu * rho`
/// by delegating to [`component_reaction_rates`].
pub fn reaction_rates(state: &Asm1State, params: &Asm1Parameters) -> Result<Asm1State> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let r_tensor = component_reaction_rates(&client, state, params, DType::F64)?;

    let r_vec = r_tensor.to_vec::<f64>();
    if r_vec.len() != ASM1_STATE_COUNT || r_vec.iter().any(|v| !v.is_finite()) {
        return Err(ProcessError::Numeric(
            "ASM1 stoichiometric matmul produced invalid output",
        ));
    }

    let mut out = [0.0_f64; ASM1_STATE_COUNT];
    out.copy_from_slice(&r_vec);
    Ok(Asm1State::from_array(out))
}

/// Returns the total-COD (electron-equivalent relative to `N2`) conversion vector `c_COD`
/// for the 13 ASM1 state variables.
#[must_use]
pub fn cod_conversion_vector(params: &Asm1Parameters) -> [f64; ASM1_STATE_COUNT] {
    [
        1.0,                                      // S_I
        1.0,                                      // S_S
        1.0,                                      // X_I
        1.0,                                      // X_S
        1.0 + COD_REDUCED_N_REL_N2 * params.i_xb, // X_BH
        1.0 + COD_REDUCED_N_REL_N2 * params.i_xb, // X_BA
        1.0 + COD_REDUCED_N_REL_N2 * params.i_xp, // X_P
        -1.0,                                     // S_O
        -O2_PER_NO3_TO_N2,                        // S_NO
        COD_REDUCED_N_REL_N2,                     // S_NH
        COD_REDUCED_N_REL_N2,                     // S_ND
        COD_REDUCED_N_REL_N2,                     // X_ND
        0.0,                                      // S_ALK
    ]
}

/// Returns the nitrogen conversion vector `c_N` (`g N / unit state`) for the 13 ASM1 state variables.
#[must_use]
pub fn nitrogen_conversion_vector(params: &Asm1Parameters) -> [f64; ASM1_STATE_COUNT] {
    [
        0.0,         // S_I
        0.0,         // S_S
        0.0,         // X_I
        0.0,         // X_S
        params.i_xb, // X_BH
        params.i_xb, // X_BA
        params.i_xp, // X_P
        0.0,         // S_O
        1.0,         // S_NO
        1.0,         // S_NH
        1.0,         // S_ND
        1.0,         // X_ND
        0.0,         // S_ALK
    ]
}

/// Computes analytical COD continuity residuals `sum_i c_COD[i] * nu[i][j]` for all 8 processes.
///
/// Every entry is identically zero in exact arithmetic.
pub fn cod_continuity_residuals(params: &Asm1Parameters) -> Result<[f64; ASM1_PROCESS_COUNT]> {
    let nu = petersen_matrix(params)?;
    let c_cod = cod_conversion_vector(params);
    let mut residuals = [0.0_f64; ASM1_PROCESS_COUNT];
    for (j, residual) in residuals.iter_mut().enumerate() {
        let mut sum = 0.0;
        for i in 0..ASM1_STATE_COUNT {
            sum += c_cod[i] * nu[i][j];
        }
        *residual = sum;
    }
    Ok(residuals)
}

/// Computes analytical nitrogen continuity residuals for all 8 processes, including the `N2`
/// denitrification gas sink `+(1 - Y_H) / (2.86 * Y_H)` in process 2.
///
/// Every entry is identically zero in exact arithmetic.
pub fn nitrogen_continuity_residuals(params: &Asm1Parameters) -> Result<[f64; ASM1_PROCESS_COUNT]> {
    let nu = petersen_matrix(params)?;
    let c_n = nitrogen_conversion_vector(params);
    let n2_stoich_process2 = (1.0 - params.y_h) / (O2_PER_NO3_TO_N2 * params.y_h);
    let mut residuals = [0.0_f64; ASM1_PROCESS_COUNT];
    for (j, residual) in residuals.iter_mut().enumerate() {
        let mut sum = 0.0;
        for i in 0..ASM1_STATE_COUNT {
            sum += c_n[i] * nu[i][j];
        }
        if j == 1 {
            sum += n2_stoich_process2;
        }
        *residual = sum;
    }
    Ok(residuals)
}

/// Evaluates COD and nitrogen conservation residuals on a computed component reaction-rate vector.
pub fn check_rate_conservation(
    rates: &Asm1State,
    proc_rates: &Asm1ProcessRates,
    params: &Asm1Parameters,
) -> Result<ConservationSummary> {
    params.validate()?;
    let r = rates.to_array();
    if r.iter().any(|v| !v.is_finite()) {
        return Err(ProcessError::Numeric(
            "reaction rate vector contains non-finite value",
        ));
    }

    let c_cod = cod_conversion_vector(params);
    let c_n = nitrogen_conversion_vector(params);

    let mut cod_rate_residual = 0.0;
    let mut nitrogen_liquid_rate = 0.0;
    for i in 0..ASM1_STATE_COUNT {
        cod_rate_residual += c_cod[i] * r[i];
        nitrogen_liquid_rate += c_n[i] * r[i];
    }

    let n2_stoich = (1.0 - params.y_h) / (O2_PER_NO3_TO_N2 * params.y_h);
    let denitrification_n2_rate = n2_stoich * proc_rates.anoxic_het_growth;
    let nitrogen_rate_residual = nitrogen_liquid_rate + denitrification_n2_rate;

    Ok(ConservationSummary {
        cod_rate_residual,
        nitrogen_rate_residual,
        denitrification_n2_rate,
    })
}
