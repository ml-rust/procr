# AGENTS.md

Repository rules for `procr` (`https://github.com/ml-rust/procr`).

## Scope & Domain Boundaries

- `procr` is a pure-Rust biochemical and chemical process engineering solver built on `numr` and `solvr`.
- **In scope**:
  - `asm1`: IWA Activated Sludge Model No. 1 (13 state variables, 8 kinetic processes, Petersen stoichiometric matrix, COD and nitrogen conservation checks).
  - `settling`: Takacs 1D double-exponential settling velocity and gravity solids flux.
  - `aeration`: Oxygen transfer (`kLa`, alpha-factor, SOTE/AOTE, DO saturation) and adiabatic blower shaft power.
- **Out of scope** (never duplicate):
  - Open-channel hydraulics, hydrology, and SWMM drainage belong in `hydr`.
  - Pressurized pipe networks, water hammer, and CFD belong in `cfdr`.
  - No PLC/SCADA I/O, no persistent database/storage layer, and no GUI/web UI.

## Build & Local Checkout

- Copy `.cargo/config.toml.example` to `.cargo/config.toml` (gitignored) to resolve local `../numr` and `../solvr` sibling checkouts.
- Enforces `unsafe_code = "forbid"`, `missing_docs = "warn"`, and zero-panic Clippy lints (`unwrap_used`, `expect_used`, `panic`, `todo`, `unimplemented`, `unreachable` are denied).
- `src/lib.rs` is wiring-only: module declarations and public re-exports.
- **Multi-runtime and multi-DType invariant**: Core `numr` tensor APIs must be generic over `R: numr::Runtime<DType = DType>` (and `C: RuntimeClient<R> + ...`) and support both `DType::F64` and `DType::F32`. Never hardcode `CpuRuntime` or `f64`-only tensors in core tensor APIs; keep CPU `f64` helpers as thin convenience wrappers over the generic tensor functions.
- Forward backend features `rayon` (default), `cuda`, and `wgpu` directly to `numr`.

## Verification

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo nextest run --all-targets
cargo test --doc
```
