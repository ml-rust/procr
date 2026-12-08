//! # procr
//!
//! Pure-Rust biochemical and chemical process engineering solver built on `numr` and `solvr`:
//!
//! - [`asm1`]: IWA Activated Sludge Model No. 1 (13 state variables, 8 kinetic processes,
//!   Petersen stoichiometric matrix, and analytical COD and nitrogen conservation checks).
//! - [`settling`]: Takacs 1D double-exponential settling velocity and gravity solids flux.
//! - [`aeration`]: Clean-to-field oxygen transfer (`kLa`, alpha-factor, SOTE/AOTE, DO saturation)
//!   and adiabatic blower shaft power.

pub mod aeration;
pub mod asm1;
pub mod error;
pub mod settling;

pub use aeration::{
    AerationParams, BlowerParams, DRY_AIR_GAS_CONSTANT, STANDARD_ATMOSPHERE_PA,
    actual_oxygen_transfer_efficiency, blower_shaft_power_watts, do_saturation_clean_water,
    field_kla, oxygen_transfer_rate,
};
pub use asm1::{
    ASM1_PROCESS_COUNT, ASM1_STATE_COUNT, Asm1Parameters, Asm1ProcessRates, Asm1State,
    COD_REDUCED_N_REL_N2, ConservationSummary, O2_PER_NH4_TO_NO3, O2_PER_NO3_TO_N2,
    check_rate_conservation, cod_continuity_residuals, cod_conversion_vector,
    component_reaction_rates, nitrogen_continuity_residuals, nitrogen_conversion_vector,
    petersen_matrix, petersen_matrix_tensor, process_rates, reaction_rates, reaction_rates_tensor,
};
pub use error::{ProcessError, Result};
pub use settling::{TakacsParams, settling_velocity, settling_velocity_profile, solids_flux};
