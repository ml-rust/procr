# Changelog

All notable changes to `procr` are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
`procr` uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-08

### Added

- `procr::asm1`: IWA Activated Sludge Model No. 1 (13 state variables, 8 kinetic processes, Petersen stoichiometric matrix, and analytical COD and nitrogen conservation checks).
- `procr::settling`: Takacs 1D double-exponential settling velocity and gravity solids flux.
- `procr::aeration`: clean-to-field oxygen transfer (`kLa`, alpha-factor, SOTE/AOTE, DO saturation) and adiabatic blower shaft power.

[Unreleased]: https://github.com/ml-rust/procr/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/ml-rust/procr/releases/tag/v0.1.0
