<div align="center">

# procr

<h3>Wastewater and process simulation in pure Rust. CPU, CUDA, and WebGPU.</h3>

<p>
Simulate activated sludge kinetics (IWA ASM1), secondary clarifier settling, and aeration blower power in F64 or F32.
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

`procr` simulates wastewater treatment reactions, clarifier settling, and aeration power in pure Rust across CPU and GPU backends.

- **Mass-checked kinetics**: Every IWA ASM1 reaction verifies COD and nitrogen conservation to machine precision.
- **Runtime- and precision-agnostic**: Runs generic `R: numr::Runtime` (`CPU`, `CUDA`, `WebGPU`) in `F64` or `F32` on [numr](https://github.com/ml-rust/numr) tensors.
- **No unsafe or panics**: Enforces `unsafe_code = "forbid"` and zero-panic Clippy rules across every public API.

## Models

| Module | What It Computes | Key Equations |
| --- | --- | --- |
| `procr::asm1` | 13-state IWA ASM1 stoichiometry, 8 kinetic rates, reaction rates, and COD/N balance checks | Monod kinetics, `r = nu * rho` |
| `procr::settling` | Takacs 1D double-exponential settling velocity and gravity solids flux | `v_s(X) = min(v0', v0 * (exp(-rh*(X-Xmin)) - exp(-rp*(X-Xmin))))` |
| `procr::aeration` | Dissolved oxygen saturation, field `kLa`, oxygen transfer rate, and adiabatic blower power | Alpha/beta/theta transfer, adiabatic compression |

## Quick Start

Requires Rust 1.95 or newer. Add `procr`:

```bash
cargo add procr
```

Compute ASM1 reaction rates, clarifier settling velocity, and field oxygen transfer:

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

```bash
git clone https://github.com/ml-rust/procr.git
cd procr
cp .cargo/config.toml.example .cargo/config.toml
cargo nextest run --all-targets
```

## License

Apache-2.0. See [LICENSE](LICENSE).
