//! Analytical conservation and kinetic behavior tests for IWA ASM1.

use numr::dtype::DType;
use numr::prelude::{CpuDevice, CpuRuntime, Runtime, Tensor};
use procr::{
    ASM1_PROCESS_COUNT, ASM1_STATE_COUNT, Asm1Parameters, Asm1State, ProcessError, Result,
    check_rate_conservation, cod_continuity_residuals, component_reaction_rates,
    nitrogen_continuity_residuals, petersen_matrix_tensor, process_rates, reaction_rates,
    reaction_rates_tensor,
};

fn realistic_mixed_state() -> Asm1State {
    Asm1State {
        s_i: 30.0,
        s_s: 25.0,
        x_i: 1100.0,
        x_s: 120.0,
        x_bh: 2500.0,
        x_ba: 150.0,
        x_p: 450.0,
        s_o: 1.5,
        s_no: 8.0,
        s_nh: 12.0,
        s_nd: 2.5,
        x_nd: 6.0,
        s_alk: 4.5,
    }
}

#[test]
fn analytical_cod_and_nitrogen_continuity_default_params() -> Result<()> {
    let params = Asm1Parameters::default();
    let cod_res = cod_continuity_residuals(&params)?;
    let n_res = nitrogen_continuity_residuals(&params)?;

    assert_eq!(cod_res.len(), ASM1_PROCESS_COUNT);
    assert_eq!(n_res.len(), ASM1_PROCESS_COUNT);

    for (j, (&c, &n)) in cod_res.iter().zip(n_res.iter()).enumerate() {
        assert!(
            c.abs() < 1e-13,
            "process {} COD continuity residual too large: {c:e}",
            j + 1
        );
        assert!(
            n.abs() < 1e-13,
            "process {} N continuity residual too large: {n:e}",
            j + 1
        );
    }
    Ok(())
}

#[test]
fn analytical_continuity_holds_for_perturbed_stoichiometry() -> Result<()> {
    let params = Asm1Parameters {
        y_a: 0.19,
        y_h: 0.58,
        f_p: 0.12,
        i_xb: 0.086,
        i_xp: 0.055,
        ..Asm1Parameters::default()
    };

    for (j, &c) in cod_continuity_residuals(&params)?.iter().enumerate() {
        assert!(
            c.abs() < 1e-13,
            "custom process {} COD residual: {c:e}",
            j + 1
        );
    }
    for (j, &n) in nitrogen_continuity_residuals(&params)?.iter().enumerate() {
        assert!(
            c_within(n, 1e-13),
            "custom process {} N residual: {n:e}",
            j + 1
        );
    }
    Ok(())
}

fn c_within(value: f64, tol: f64) -> bool {
    value.abs() < tol
}

#[test]
fn reaction_rates_conserve_cod_and_nitrogen() -> Result<()> {
    let params = Asm1Parameters::default();
    let state = realistic_mixed_state();

    let proc_rates = process_rates(&state, &params)?;
    let comp_rates = reaction_rates(&state, &params)?;
    let summary = check_rate_conservation(&comp_rates, &proc_rates, &params)?;

    assert!(
        summary.cod_rate_residual.abs() < 1e-9,
        "COD rate residual: {:e}",
        summary.cod_rate_residual
    );
    assert!(
        summary.nitrogen_rate_residual.abs() < 1e-11,
        "N rate residual: {:e}",
        summary.nitrogen_rate_residual
    );
    assert!(summary.denitrification_n2_rate > 0.0);
    // Inerts S_I and X_I never react.
    assert_eq!(comp_rates.s_i, 0.0);
    assert_eq!(comp_rates.x_i, 0.0);
    Ok(())
}

#[test]
fn anoxic_regime_suppresses_aerobic_growth_and_drives_denitrification() -> Result<()> {
    let params = Asm1Parameters::default();
    let mut state = realistic_mixed_state();
    state.s_o = 0.0;

    let proc_rates = process_rates(&state, &params)?;
    let comp_rates = reaction_rates(&state, &params)?;

    assert_eq!(proc_rates.aerobic_het_growth, 0.0);
    assert_eq!(proc_rates.aerobic_auto_growth, 0.0);
    assert!(proc_rates.anoxic_het_growth > 0.0);
    assert!(comp_rates.s_no < 0.0);
    assert_eq!(comp_rates.s_o, 0.0);
    Ok(())
}

#[test]
fn zero_biomass_and_zero_substrate_avoid_nan() -> Result<()> {
    let params = Asm1Parameters::default();
    let state = Asm1State {
        s_i: 0.0,
        s_s: 0.0,
        x_i: 0.0,
        x_s: 0.0,
        x_bh: 0.0,
        x_ba: 0.0,
        x_p: 0.0,
        s_o: 2.0,
        s_no: 5.0,
        s_nh: 5.0,
        s_nd: 0.0,
        x_nd: 0.0,
        s_alk: 3.0,
    };

    let comp_rates = reaction_rates(&state, &params)?;
    assert!(comp_rates.to_array().iter().all(|&v| v == 0.0));
    Ok(())
}

#[test]
fn invalid_state_and_parameters_are_rejected() {
    let params = Asm1Parameters::default();
    let mut bad_state = realistic_mixed_state();
    bad_state.s_o = -0.1;
    assert!(process_rates(&bad_state, &params).is_err());

    let bad_params = Asm1Parameters {
        y_h: 1.0,
        ..Asm1Parameters::default()
    };
    assert!(cod_continuity_residuals(&bad_params).is_err());
}

#[test]
fn tensor_api_supports_f64_and_f32_single_reactor() -> Result<()> {
    let params = Asm1Parameters::default();
    let state = realistic_mixed_state();
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    let r_f64 = component_reaction_rates(&client, &state, &params, DType::F64)?;
    let r_f32 = component_reaction_rates(&client, &state, &params, DType::F32)?;

    assert_eq!(r_f64.dtype(), DType::F64);
    assert_eq!(r_f32.dtype(), DType::F32);
    assert_eq!(r_f64.shape(), [ASM1_STATE_COUNT, 1]);
    assert_eq!(r_f32.shape(), [ASM1_STATE_COUNT, 1]);

    let vals_f64 = r_f64.to_vec::<f64>();
    let vals_f32 = r_f32.to_vec::<f32>();
    let reference = reaction_rates(&state, &params)?.to_array();

    for i in 0..ASM1_STATE_COUNT {
        assert!((vals_f64[i] - reference[i]).abs() < 1e-12);
        let scale = reference[i].abs().max(1.0);
        assert!(
            (f64::from(vals_f32[i]) - reference[i]).abs() < 1e-4 * scale,
            "F32 mismatch at component {i}: {} vs {}",
            vals_f32[i],
            reference[i]
        );
    }
    Ok(())
}

#[test]
fn tensor_api_supports_batched_f64_and_f32_reactors() -> Result<()> {
    let params = Asm1Parameters::default();
    let state_aerobic = realistic_mixed_state();
    let mut state_anoxic = realistic_mixed_state();
    state_anoxic.s_o = 0.0;
    let mut state_high_do = realistic_mixed_state();
    state_high_do.s_o = 6.0;
    state_high_do.s_nh = 25.0;

    let states = [state_aerobic, state_anoxic, state_high_do];
    let batch = states.len();

    let mut rho_f64 = vec![0.0_f64; ASM1_PROCESS_COUNT * batch];
    let mut expected = Vec::with_capacity(batch);
    for (col, st) in states.iter().enumerate() {
        let p = process_rates(st, &params)?.to_array();
        for row in 0..ASM1_PROCESS_COUNT {
            rho_f64[row * batch + col] = p[row];
        }
        expected.push(reaction_rates(st, &params)?.to_array());
    }
    let rho_f32: Vec<f32> = rho_f64.iter().map(|&v| v as f32).collect();

    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    // F64 batched [13, 8] @ [8, 3] -> [13, 3]
    let nu_f64 = petersen_matrix_tensor::<CpuRuntime>(&params, DType::F64, &device)?;
    let rho_t64 = Tensor::<CpuRuntime>::from_slice(&rho_f64, &[ASM1_PROCESS_COUNT, batch], &device)
        .map_err(|err| ProcessError::TensorOp(err.to_string()))?;
    let out_f64 = reaction_rates_tensor(&client, &nu_f64, &rho_t64)?;
    assert_eq!(out_f64.shape(), [ASM1_STATE_COUNT, batch]);
    assert_eq!(out_f64.dtype(), DType::F64);
    let out_v64 = out_f64.to_vec::<f64>();

    // F32 batched [13, 8] @ [8, 3] -> [13, 3]
    let nu_f32 = petersen_matrix_tensor::<CpuRuntime>(&params, DType::F32, &device)?;
    let rho_t32 = Tensor::<CpuRuntime>::from_slice(&rho_f32, &[ASM1_PROCESS_COUNT, batch], &device)
        .map_err(|err| ProcessError::TensorOp(err.to_string()))?;
    let out_f32 = reaction_rates_tensor(&client, &nu_f32, &rho_t32)?;
    assert_eq!(out_f32.shape(), [ASM1_STATE_COUNT, batch]);
    assert_eq!(out_f32.dtype(), DType::F32);
    let out_v32 = out_f32.to_vec::<f32>();

    for (col, expected_col) in expected.iter().enumerate() {
        for (row, &ref_val) in expected_col.iter().enumerate() {
            let idx = row * batch + col;
            assert!(
                (out_v64[idx] - ref_val).abs() < 1e-11,
                "F64 batch mismatch at ({row}, {col})"
            );
            let scale = ref_val.abs().max(1.0);
            assert!(
                (f64::from(out_v32[idx]) - ref_val).abs() < 1e-4 * scale,
                "F32 batch mismatch at ({row}, {col})"
            );
        }
    }
    Ok(())
}

#[test]
fn tensor_api_rejects_unsupported_dtype_and_mismatched_shapes() -> Result<()> {
    let params = Asm1Parameters::default();
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    assert!(matches!(
        petersen_matrix_tensor::<CpuRuntime>(&params, DType::I32, &device),
        Err(ProcessError::UnsupportedDType(DType::I32))
    ));

    let nu_f64 = petersen_matrix_tensor::<CpuRuntime>(&params, DType::F64, &device)?;
    let rho_f32 = Tensor::<CpuRuntime>::from_slice(
        &[0.0_f32; ASM1_PROCESS_COUNT],
        &[ASM1_PROCESS_COUNT, 1],
        &device,
    )
    .map_err(|err| ProcessError::TensorOp(err.to_string()))?;
    assert!(matches!(
        reaction_rates_tensor(&client, &nu_f64, &rho_f32),
        Err(ProcessError::ShapeMismatch(_))
    ));

    let bad_rho = Tensor::<CpuRuntime>::from_slice(&[0.0_f64; 4], &[4, 1], &device)
        .map_err(|err| ProcessError::TensorOp(err.to_string()))?;
    assert!(matches!(
        reaction_rates_tensor(&client, &nu_f64, &bad_rho),
        Err(ProcessError::ShapeMismatch(_))
    ));
    Ok(())
}
