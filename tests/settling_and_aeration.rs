//! Unit and physical-contract tests for Takacs 1D settling and aeration oxygen transfer.

use procr::{
    AerationParams, BlowerParams, Result, STANDARD_ATMOSPHERE_PA, TakacsParams,
    actual_oxygen_transfer_efficiency, blower_shaft_power_watts, do_saturation_clean_water,
    field_kla, oxygen_transfer_rate, settling_velocity, settling_velocity_profile, solids_flux,
};

#[test]
fn takacs_settling_velocity_regimes() -> Result<()> {
    let params = TakacsParams::default();
    let x_in = 3000.0;
    let x_min = params.f_ns * x_in;

    // Below or at X_min, settling velocity is identically zero.
    assert_eq!(settling_velocity(0.0, x_in, &params)?, 0.0);
    assert_eq!(settling_velocity(x_min, x_in, &params)?, 0.0);

    // Flocculant zone rises toward v0_max, then hindered zone decays monotonically.
    let v_500 = settling_velocity(500.0, x_in, &params)?;
    let v_2000 = settling_velocity(2000.0, x_in, &params)?;
    let v_5000 = settling_velocity(5000.0, x_in, &params)?;
    let v_10000 = settling_velocity(10_000.0, x_in, &params)?;

    assert!(v_500 <= params.v0_max);
    assert!(v_500 > v_2000);
    assert!(v_2000 > v_5000);
    assert!(v_5000 > v_10000);
    assert!(v_10000 > 0.0);

    // Solids flux J_s = X * v_s.
    let flux = solids_flux(3000.0, x_in, &params)?;
    let v_3000 = settling_velocity(3000.0, x_in, &params)?;
    assert!((flux - 3000.0 * v_3000).abs() < 1e-9);

    // Profile evaluation matches pointwise calls.
    let layers = [10.0, 500.0, 2000.0, 5000.0];
    let profile = settling_velocity_profile(&layers, x_in, &params)?;
    assert_eq!(profile.len(), layers.len());
    assert!((profile[1] - v_500).abs() < 1e-12);
    assert!((profile[3] - v_5000).abs() < 1e-12);
    Ok(())
}

#[test]
fn takacs_rejects_invalid_inputs() {
    let bad_params = TakacsParams {
        r_p: 0.0001,
        r_h: 0.001,
        ..TakacsParams::default()
    };
    assert!(settling_velocity(1000.0, 2000.0, &bad_params).is_err());
    assert!(settling_velocity(-1.0, 2000.0, &TakacsParams::default()).is_err());
}

#[test]
fn do_saturation_matches_apha_reference_points() -> Result<()> {
    let c0 = do_saturation_clean_water(0.0, STANDARD_ATMOSPHERE_PA)?;
    let c20 = do_saturation_clean_water(20.0, STANDARD_ATMOSPHERE_PA)?;
    let c30 = do_saturation_clean_water(30.0, STANDARD_ATMOSPHERE_PA)?;

    // APHA Standard Methods reference values at 1 atm: 14.62, 9.09, 7.56 mg/L.
    assert!((c0 - 14.62).abs() < 0.05, "C*(0 C) = {c0}");
    assert!((c20 - 9.09).abs() < 0.05, "C*(20 C) = {c20}");
    assert!((c30 - 7.56).abs() < 0.05, "C*(30 C) = {c30}");

    // Linear barometric pressure scaling.
    let half_atm = do_saturation_clean_water(20.0, 0.5 * STANDARD_ATMOSPHERE_PA)?;
    assert!((half_atm - 0.5 * c20).abs() < 1e-12);
    Ok(())
}

#[test]
fn aeration_transfer_and_sote_to_aote() -> Result<()> {
    let clean = AerationParams {
        alpha: 1.0,
        beta: 1.0,
        theta: 1.024,
        fouling_factor: 1.0,
    };

    // Under clean-water standard conditions (20 C, 1 atm, C = 0), AOTE == SOTE and kLa_field == kLa_20.
    let sote = 0.32;
    let aote_std =
        actual_oxygen_transfer_efficiency(sote, 20.0, STANDARD_ATMOSPHERE_PA, 0.0, &clean)?;
    assert!((aote_std - sote).abs() < 1e-12);
    assert!((field_kla(200.0, 20.0, &clean)? - 200.0).abs() < 1e-12);

    // Under field conditions with DO = 2.0 mg/L, AOTE is strictly lower than SOTE.
    let field = AerationParams::default();
    let aote_field =
        actual_oxygen_transfer_efficiency(sote, 20.0, STANDARD_ATMOSPHERE_PA, 2.0, &field)?;
    assert!(aote_field > 0.0 && aote_field < sote);

    // Positive oxygen transfer rate when C < beta * C*_s.
    let otr = oxygen_transfer_rate(240.0, 20.0, STANDARD_ATMOSPHERE_PA, 2.0, 1000.0, &field)?;
    assert!(otr > 0.0);
    Ok(())
}

#[test]
fn blower_shaft_power_physical_behavior() -> Result<()> {
    let params = BlowerParams::default();

    // Zero flow -> zero power.
    assert_eq!(blower_shaft_power_watts(0.0, &params)?, 0.0);

    // Zero pressure rise -> zero power.
    let no_rise = BlowerParams {
        discharge_pressure_pa: params.inlet_pressure_pa,
        ..params
    };
    assert_eq!(blower_shaft_power_watts(2.0, &no_rise)?, 0.0);

    // Typical aeration blower operating point (1 kg/s, 101.325 -> 155 kPa, 293.15 K, e = 0.72).
    let power_w = blower_shaft_power_watts(1.0, &params)?;
    // Analytical: (1 * 287.058 * 293.15 / (0.72 * (0.4/1.4))) * ((155000/101325)^(0.4/1.4) - 1)
    // ~= 409058 * 0.12904 ~= 52.78 kW.
    assert!(
        (power_w - 52_785.0).abs() < 100.0,
        "unexpected blower power: {power_w} W"
    );
    Ok(())
}
