//! Oxygen transfer (`kLa`, alpha-factor, SOTE/AOTE) and adiabatic blower shaft power.
//!
//! Implements standard ASCE / Metcalf & Eddy clean-to-field oxygen transfer relations
//! and adiabatic air compression power estimation.

use serde::{Deserialize, Serialize};

use crate::error::{ProcessError, Result};

/// Standard atmospheric pressure (`Pa`).
pub const STANDARD_ATMOSPHERE_PA: f64 = 101_325.0;

/// Specific gas constant for dry air (`J / (kg * K)`).
pub const DRY_AIR_GAS_CONSTANT: f64 = 287.058;

/// Reference clean-water temperature (`°C`).
const REFERENCE_TEMP_C: f64 = 20.0;

/// Field oxygen transfer correction parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AerationParams {
    /// Wastewater-to-clean-water `kLa` ratio `alpha` (dimensionless, typically `0.4..0.8`).
    pub alpha: f64,
    /// Wastewater-to-clean-water DO saturation ratio `beta` (dimensionless, typically `0.90..0.98`).
    pub beta: f64,
    /// Arrhenius temperature correction factor `theta` (dimensionless, typically `1.024`).
    pub theta: f64,
    /// Diffuser fouling factor `F` (dimensionless, in `(0, 1]`).
    pub fouling_factor: f64,
}

impl Default for AerationParams {
    fn default() -> Self {
        Self {
            alpha: 0.65,
            beta: 0.95,
            theta: 1.024,
            fouling_factor: 0.90,
        }
    }
}

impl AerationParams {
    /// Checks that all aeration transfer parameters lie within physical bounds.
    pub fn validate(&self) -> Result<()> {
        let all = [self.alpha, self.beta, self.theta, self.fouling_factor];
        if all.iter().any(|v| !v.is_finite()) {
            return Err(ProcessError::InvalidParameter(
                "aeration parameter contains non-finite value",
            ));
        }
        if self.alpha <= 0.0 || self.alpha > 1.5 {
            return Err(ProcessError::InvalidParameter(
                "alpha factor must be in (0, 1.5]",
            ));
        }
        if self.beta <= 0.0 || self.beta > 1.2 {
            return Err(ProcessError::InvalidParameter(
                "beta factor must be in (0, 1.2]",
            ));
        }
        if self.theta < 1.0 || self.theta > 1.1 {
            return Err(ProcessError::InvalidParameter(
                "theta factor must be in [1.0, 1.1]",
            ));
        }
        if self.fouling_factor <= 0.0 || self.fouling_factor > 1.0 {
            return Err(ProcessError::InvalidParameter(
                "fouling factor must be in (0, 1]",
            ));
        }
        Ok(())
    }
}

/// Parameters for adiabatic blower shaft power calculation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlowerParams {
    /// Absolute inlet pressure `P_1` (`Pa`).
    pub inlet_pressure_pa: f64,
    /// Absolute discharge pressure `P_2` (`Pa`).
    pub discharge_pressure_pa: f64,
    /// Inlet air temperature `T_1` (`K`).
    pub inlet_temp_k: f64,
    /// Adiabatic blower efficiency `e` (dimensionless, in `(0, 1]`).
    pub adiabatic_efficiency: f64,
    /// Heat capacity ratio `gamma = c_p / c_v` for air (dimensionless, default `1.4`).
    pub gamma: f64,
}

impl Default for BlowerParams {
    fn default() -> Self {
        Self {
            inlet_pressure_pa: STANDARD_ATMOSPHERE_PA,
            discharge_pressure_pa: 155_000.0,
            inlet_temp_k: 293.15,
            adiabatic_efficiency: 0.72,
            gamma: 1.4,
        }
    }
}

impl BlowerParams {
    /// Checks that all blower operating parameters lie within physical bounds.
    pub fn validate(&self) -> Result<()> {
        let all = [
            self.inlet_pressure_pa,
            self.discharge_pressure_pa,
            self.inlet_temp_k,
            self.adiabatic_efficiency,
            self.gamma,
        ];
        if all.iter().any(|v| !v.is_finite()) {
            return Err(ProcessError::InvalidParameter(
                "blower parameter contains non-finite value",
            ));
        }
        if self.inlet_pressure_pa <= 0.0 {
            return Err(ProcessError::InvalidParameter("inlet pressure must be > 0"));
        }
        if self.discharge_pressure_pa < self.inlet_pressure_pa {
            return Err(ProcessError::InvalidParameter(
                "discharge pressure must be >= inlet pressure",
            ));
        }
        if self.inlet_temp_k <= 0.0 {
            return Err(ProcessError::InvalidParameter(
                "inlet temperature must be > 0 K",
            ));
        }
        if self.adiabatic_efficiency <= 0.0 || self.adiabatic_efficiency > 1.0 {
            return Err(ProcessError::InvalidParameter(
                "adiabatic efficiency must be in (0, 1]",
            ));
        }
        if self.gamma <= 1.0 {
            return Err(ProcessError::InvalidParameter("gamma must be > 1.0"));
        }
        Ok(())
    }
}

/// Computes clean-water dissolved oxygen saturation concentration `C*_s(T, P)` (`g O2 / m^3`).
///
/// Uses the APHA / Benson-Krause freshwater saturation correlation at 1 atm, scaled linearly
/// by local barometric pressure `pressure_pa / STANDARD_ATMOSPHERE_PA`.
/// Valid for `temp_c` in `[0, 40]` °C.
pub fn do_saturation_clean_water(temp_c: f64, pressure_pa: f64) -> Result<f64> {
    if !temp_c.is_finite() || !(0.0..=40.0).contains(&temp_c) {
        return Err(ProcessError::InvalidState(
            "water temperature must be finite and in [0, 40] C",
        ));
    }
    if !pressure_pa.is_finite() || pressure_pa <= 0.0 {
        return Err(ProcessError::InvalidState(
            "barometric pressure must be finite and > 0 Pa",
        ));
    }

    let t_k = temp_c + 273.15;
    let ln_c_1atm = -139.344_11 + (1.575_701e5 / t_k) - (6.642_308e7 / (t_k * t_k))
        + (1.243_800e10 / (t_k * t_k * t_k))
        - (8.621_949e11 / (t_k * t_k * t_k * t_k));
    let c_1atm = ln_c_1atm.exp();
    Ok(c_1atm * (pressure_pa / STANDARD_ATMOSPHERE_PA))
}

/// Computes the field oxygen mass transfer coefficient `kLa_field(T)` (`d^-1`).
///
/// `kLa_field = alpha * F * kLa_20 * theta^(T - 20)`
pub fn field_kla(kla_20: f64, temp_c: f64, params: &AerationParams) -> Result<f64> {
    params.validate()?;
    if !kla_20.is_finite() || kla_20 < 0.0 {
        return Err(ProcessError::InvalidParameter(
            "clean-water kLa_20 must be finite and >= 0",
        ));
    }
    if !temp_c.is_finite() || !(0.0..=40.0).contains(&temp_c) {
        return Err(ProcessError::InvalidState(
            "water temperature must be finite and in [0, 40] C",
        ));
    }

    let temp_factor = params.theta.powf(temp_c - REFERENCE_TEMP_C);
    Ok(params.alpha * params.fouling_factor * kla_20 * temp_factor)
}

/// Computes the field oxygen transfer rate `OTR` (`g O2 / d`) in a reactor of volume `volume_m3`.
///
/// `OTR = kLa_field(T) * (beta * C*_s(T, P) - C) * V`
pub fn oxygen_transfer_rate(
    kla_20: f64,
    temp_c: f64,
    pressure_pa: f64,
    dissolved_oxygen: f64,
    volume_m3: f64,
    params: &AerationParams,
) -> Result<f64> {
    if !dissolved_oxygen.is_finite() || dissolved_oxygen < 0.0 {
        return Err(ProcessError::InvalidState(
            "dissolved oxygen concentration must be finite and >= 0",
        ));
    }
    if !volume_m3.is_finite() || volume_m3 <= 0.0 {
        return Err(ProcessError::InvalidParameter(
            "reactor volume must be finite and > 0 m^3",
        ));
    }

    let kla_f = field_kla(kla_20, temp_c, params)?;
    let c_sat = do_saturation_clean_water(temp_c, pressure_pa)?;
    let driving_force = params.beta * c_sat - dissolved_oxygen;
    Ok(kla_f * driving_force * volume_m3)
}

/// Converts Standard Oxygen Transfer Efficiency (`SOTE`, fraction in `[0, 1]`) to
/// Actual Oxygen Transfer Efficiency (`AOTE`, fraction).
///
/// `AOTE = SOTE * alpha * F * theta^(T - 20) * (beta * C*_s(T, P) - C) / C*_s(20, 1 atm)`
pub fn actual_oxygen_transfer_efficiency(
    sote: f64,
    temp_c: f64,
    pressure_pa: f64,
    dissolved_oxygen: f64,
    params: &AerationParams,
) -> Result<f64> {
    params.validate()?;
    if !sote.is_finite() || !(0.0..=1.0).contains(&sote) {
        return Err(ProcessError::InvalidParameter(
            "SOTE must be finite and in [0, 1]",
        ));
    }
    if !dissolved_oxygen.is_finite() || dissolved_oxygen < 0.0 {
        return Err(ProcessError::InvalidState(
            "dissolved oxygen concentration must be finite and >= 0",
        ));
    }

    let c_sat_20 = do_saturation_clean_water(REFERENCE_TEMP_C, STANDARD_ATMOSPHERE_PA)?;
    let c_sat_field = do_saturation_clean_water(temp_c, pressure_pa)?;
    let temp_factor = params.theta.powf(temp_c - REFERENCE_TEMP_C);
    let driving_ratio = (params.beta * c_sat_field - dissolved_oxygen) / c_sat_20;

    Ok(sote * params.alpha * params.fouling_factor * temp_factor * driving_ratio)
}

/// Computes adiabatic blower shaft power (`W`) for a given air mass flow rate (`kg / s`).
///
/// `P_w = (w * R * T_1 / (e * n)) * ((P_2 / P_1)^n - 1)` where `n = (gamma - 1) / gamma`.
pub fn blower_shaft_power_watts(air_mass_flow_kg_s: f64, params: &BlowerParams) -> Result<f64> {
    params.validate()?;
    if !air_mass_flow_kg_s.is_finite() || air_mass_flow_kg_s < 0.0 {
        return Err(ProcessError::InvalidState(
            "air mass flow rate must be finite and >= 0 kg/s",
        ));
    }

    let exponent = (params.gamma - 1.0) / params.gamma;
    let pressure_ratio = params.discharge_pressure_pa / params.inlet_pressure_pa;
    let power = (air_mass_flow_kg_s * DRY_AIR_GAS_CONSTANT * params.inlet_temp_k
        / (params.adiabatic_efficiency * exponent))
        * (pressure_ratio.powf(exponent) - 1.0);
    Ok(power)
}
