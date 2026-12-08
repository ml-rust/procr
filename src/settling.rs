//! Takacs 1D double-exponential settling velocity model.
//!
//! Implements the clarification-thickening settling velocity law of Takacs, Patry,
//! and Nolasco (1991), *Water Research* 25(10): 1263-1271:
//!
//! `v_s(X) = max(0, min(v0_max, v0 * (exp(-r_h * (X - X_min)) - exp(-r_p * (X - X_min)))))`
//!
//! where `X_min = f_ns * X_in` is the non-settleable suspended solids concentration.

use serde::{Deserialize, Serialize};

use crate::error::{ProcessError, Result};

/// Parameters for the Takacs double-exponential settling velocity model.
///
/// [`Default`] provides the IWA BSM1 secondary clarifier parameter set.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TakacsParams {
    /// Maximum Vesilind settling velocity `v_0` (`m / d`).
    pub v0: f64,
    /// Maximum practical settling velocity `v'_0` (`m / d`).
    pub v0_max: f64,
    /// Hindered zone settling parameter `r_h` (`m^3 / g SS`).
    pub r_h: f64,
    /// Flocculant zone settling parameter `r_p` (`m^3 / g SS`).
    pub r_p: f64,
    /// Non-settleable fraction `f_ns` (dimensionless, in `[0, 1)`).
    pub f_ns: f64,
}

impl Default for TakacsParams {
    fn default() -> Self {
        Self::bsm1()
    }
}

impl TakacsParams {
    /// Returns the standard IWA BSM1 Takacs settling parameter set.
    #[must_use]
    pub const fn bsm1() -> Self {
        Self {
            v0: 474.0,
            v0_max: 250.0,
            r_h: 0.000_576,
            r_p: 0.002_86,
            f_ns: 0.002_28,
        }
    }

    /// Checks that all Takacs settling parameters lie within physical bounds.
    pub fn validate(&self) -> Result<()> {
        let all = [self.v0, self.v0_max, self.r_h, self.r_p, self.f_ns];
        if all.iter().any(|v| !v.is_finite()) {
            return Err(ProcessError::InvalidParameter(
                "Takacs parameter contains non-finite value",
            ));
        }
        if self.v0 <= 0.0 || self.v0_max <= 0.0 {
            return Err(ProcessError::InvalidParameter(
                "settling velocities v0 and v0_max must be > 0",
            ));
        }
        if self.r_h <= 0.0 || self.r_p <= 0.0 {
            return Err(ProcessError::InvalidParameter(
                "settling decay parameters r_h and r_p must be > 0",
            ));
        }
        if self.r_p <= self.r_h {
            return Err(ProcessError::InvalidParameter(
                "flocculant parameter r_p must be greater than hindered parameter r_h",
            ));
        }
        if !(0.0..1.0).contains(&self.f_ns) {
            return Err(ProcessError::InvalidParameter(
                "non-settleable fraction f_ns must be in [0, 1)",
            ));
        }
        Ok(())
    }
}

/// Evaluates the Takacs double-exponential settling velocity `v_s(X)` (`m / d`).
///
/// - `solids`: suspended solids concentration `X` (`g SS / m^3`)
/// - `influent_solids`: clarifier feed solids concentration `X_in` (`g SS / m^3`), used for `X_min = f_ns * X_in`
pub fn settling_velocity(solids: f64, influent_solids: f64, params: &TakacsParams) -> Result<f64> {
    params.validate()?;
    if !solids.is_finite() || solids < 0.0 {
        return Err(ProcessError::InvalidState(
            "solids concentration must be finite and >= 0",
        ));
    }
    if !influent_solids.is_finite() || influent_solids < 0.0 {
        return Err(ProcessError::InvalidState(
            "influent solids concentration must be finite and >= 0",
        ));
    }

    let x_min = params.f_ns * influent_solids;
    let x_star = (solids - x_min).max(0.0);
    let raw = params.v0 * ((-params.r_h * x_star).exp() - (-params.r_p * x_star).exp());
    Ok(raw.clamp(0.0, params.v0_max))
}

/// Evaluates the gravity solids flux `J_s(X) = X * v_s(X)` (`g SS / (m^2 * d)`).
pub fn solids_flux(solids: f64, influent_solids: f64, params: &TakacsParams) -> Result<f64> {
    let vs = settling_velocity(solids, influent_solids, params)?;
    Ok(solids * vs)
}

/// Evaluates the Takacs settling velocity across a 1D column of suspended solids concentrations.
pub fn settling_velocity_profile(
    solids: &[f64],
    influent_solids: f64,
    params: &TakacsParams,
) -> Result<Vec<f64>> {
    params.validate()?;
    let mut profile = Vec::with_capacity(solids.len());
    for &x in solids {
        profile.push(settling_velocity(x, influent_solids, params)?);
    }
    Ok(profile)
}
