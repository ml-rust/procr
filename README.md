<div align="center">

# procr

<h3>Biochemical and chemical process engineering in pure Rust.</h3>

<p>
  IWA Activated Sludge Model No. 1 (ASM1) kinetics and Petersen stoichiometry, Takacs 1D double-exponential
  settling velocity, and aeration oxygen transfer on <a href="https://github.com/ml-rust/numr">numr</a> and
  <a href="https://github.com/ml-rust/solvr">solvr</a>.
</p>

<p>
  <a href="https://docs.rs/procr"><strong>Docs</strong></a>
  ·
  <a href="https://crates.io/crates/procr"><strong>Crate</strong></a>
  ·
  <a href="#models"><strong>Models</strong></a>
  ·
  <a href="#quick-start"><strong>Quick Start</strong></a>
  ·
  <a href="#building-from-source"><strong>Build</strong></a>
</p>

<p>
  <a href="https://discord.gg/jBhFk9kHPg">
    <img src="https://img.shields.io/discord/1453357769720594543?label=Discord&logo=discord&logoColor=white&color=5865F2" alt="Join the Discord">
  </a>
</p>

<p>
  <a href="https://github.com/ml-rust/procr/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/ml-rust/procr/ci.yml?branch=main&label=ci" alt="CI status">
  </a>
  <a href="https://crates.io/crates/procr">
    <img src="https://img.shields.io/crates/v/procr" alt="crates.io">
  </a>
  <a href="https://docs.rs/procr">
    <img src="https://img.shields.io/docsrs/procr" alt="docs.rs">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/crates/l/procr" alt="License">
  </a>
  <a href="https://github.com/ml-rust/procr/stargazers">
    <img src="https://img.shields.io/github/stars/ml-rust/procr?style=social" alt="GitHub stars">
  </a>
</p>

</div>

`procr` is a pure-Rust (`#![forbid(unsafe_code)]`), multi-runtime (`CPU`, `CUDA`, `WebGPU`) and multi-precision (`F64`, `F32`) biochemical and chemical process engineering library for wastewater treatment, activated sludge (IWA ASM1 / BSM1), secondary clarifier settling, and aeration blower modeling.

- **Exact stoichiometry**: Every ASM1 kinetic process checks COD and nitrogen continuity to machine precision.
- **Runtime- and dtype-agnostic on `ml-rust`**: Generic over `R: numr::Runtime` and `DType::F64`/`F32` for single or batched `[8, N]` stoichiometric evaluation on [numr](https://github.com/ml-rust/numr) tensors, pairing cleanly with [solvr](https://github.com/ml-rust/solvr).
- **Zero-panic contracts**: Enforces `unsafe_code = "forbid"` and zero-panic Clippy lints across all public APIs.

## Models

| Module | What It Computes | Key Equations |
| --- | --- | --- |
| `procr::asm1` | 13-state IWA ASM1 Petersen stoichiometry, 8 kinetic rate laws, component reaction rates, and COD/N continuity residuals | Monod switching kinetics, `r = nu * rho` |
| `procr::settling` | Takacs 1D double-exponential settling velocity and gravity solids flux across flocculant and hindered zones | `v_s(X) = min(v0', v0 * (exp(-rh*(X-Xmin)) - exp(-rp*(X-Xmin))))` |
| `procr::aeration` | Dissolved oxygen saturation, field `kLa`, oxygen transfer rate, SOTE-to-AOTE conversion, and adiabatic blower shaft power | Alpha/beta/theta corrections, adiabatic compression |

## Quick Start

```rust
use procr::{
    AerationParams, Asm1Parameters, Asm1State, TakacsParams, field_kla, reaction_rates,
    settling_velocity,
};

fn main() -> procr::Result<()> {
    let params = Asm1Parameters::default();
    let state = Asm1State {
        s_i: 30.0,
        s_s: 20.0,
        x_i: 1000.0,
        x_s: 100.0,
        x_bh: 2500.0,
        x_ba: 150.0,
        x_p: 450.0,
        s_o: 2.0,
        s_no: 8.0,
        s_nh: 15.0,
        s_nd: 2.0,
        x_nd: 5.0,
        s_alk: 4.5,
    };

    let rates = reaction_rates(&state, &params)?;
    let vs = settling_velocity(3500.0, 2000.0, &TakacsParams::default())?;
    let kla = field_kla(240.0, 20.0, &AerationParams::default())?;

    println!(
        "dS_S/dt = {:.2} g COD/(m3*d), v_s = {:.2} m/d, kLa = {:.2} d^-1",
        rates.s_s, vs, kla
    );
    Ok(())
}
```

## Building from Source

Requires Rust 1.95 or newer:

```sh
git clone https://github.com/ml-rust/procr.git
cd procr
cp .cargo/config.toml.example .cargo/config.toml
cargo nextest run --all-targets
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
