# Heston Model Calibrator

High-performance C++17 calibrator for the **classical Heston stochastic volatility model** (Heston 1993), with a Python ctypes wrapper.

## Features

- **COS method** (Fang & Oosterlee 2009) for fast, accurate option pricing
- **Closed-form characteristic function** — Lord-Kahl (2010) formulation for numerical stability
- **Hybrid optimiser** — Differential Evolution (global) followed by Nelder-Mead + Levenberg-Marquardt (local polish)
- **Analytic Jacobian** — exact CF derivatives for efficient LM polish
- **Zero external dependencies** — pure C++17, no QuantLib or Boost required
- **Python wrapper** via ctypes for seamless integration

## Quick Start

### Build (Windows / MSVC)

```powershell
cd cpp
mkdir build && cd build
cmake ..
cmake --build . --config Release
copy bin\Release\heston_calibrator_v2.dll ..\..\python\
```

### Build (Linux / GCC)

```bash
cd cpp && mkdir build && cd build
cmake .. && make -j$(nproc)
cp lib/libheston_calibrator_v2.so ../../python/
```

### Run example

```bash
# Generate synthetic data
cd data && python generate_synthetic_options.py

# Calibrate
cd ../examples && python example_calibration.py
```

## Architecture

```
cpp/
  heston_calibrator_v2.h     Public C API (5 functions, 5 structs)
  heston_calibrator_v2.cpp   ~1860 lines:
    Black-Scholes helpers -> COS pricing grid ->
    Heston characteristic function (Lord-Kahl) ->
    Calibration objective (IV-space RMSE) ->
    Differential Evolution -> Nelder-Mead -> Levenberg-Marquardt ->
    Public API

python/
  heston_cpp_wrapper.py      ctypes bridge

data/
  generate_synthetic_options.py  Black-Scholes synthetic chain generator
  synthetic_options.json         75 options, 5 maturities

examples/
  example_calibration.py     End-to-end calibration demo
```

## API Summary

```c
// Fill config with sensible defaults
void h_default_config(HConfig* cfg);

// Calibrate: DE + Nelder-Mead + LM
int h_calibrate(const HOptionData* opts, int n,
                const HConfig* cfg, HCalibrationResult* result);

// Compute model IVs given parameters
int h_compute_iv(const HOptionData* opts, int n,
                 const HParams* p, int Ncos, double L,
                 double* model_iv);

// Per-maturity RMSE diagnostics
int h_maturity_diagnostics(const HOptionData* opts, int n,
                           const HParams* p, int Ncos, double L,
                           HMaturityDiag* diag, int max_mat, int* n_mat);

// Check Feller condition: 2*kappa*theta > sigma^2
int h_check_feller(double kappa, double theta, double sigma);
```

## Python Usage

```python
import sys
sys.path.insert(0, "python/")
from heston_cpp_wrapper import (
    calibrate_heston_cpp,
    compute_model_iv_cpp,
    maturity_diagnostics_cpp,
)

options = [
    {"log_moneyness": -0.10, "maturity": 0.25, "market_iv": 0.58},
    {"log_moneyness":  0.00, "maturity": 0.25, "market_iv": 0.52},
    {"log_moneyness":  0.10, "maturity": 0.25, "market_iv": 0.56},
    # ... more options
]

result = calibrate_heston_cpp(options)
if result["success"]:
    p = result["params"]
    print(f"v0={p['v0']:.4f}  kappa={p['kappa']:.4f}  "
          f"theta={p['theta']:.4f}  sigma={p['sigma']:.4f}  rho={p['rho']:.4f}")
    print(f"RMSE(IV) = {result['rmse']:.6f}")
    print(f"Feller   = {'satisfied' if result['feller_satisfied'] else 'violated'}")
```

## Parameters

| Symbol | Field   | Default bounds   | Description                     |
|--------|---------|------------------|---------------------------------|
| v₀     | `v0`    | [0.001, 1.0]     | Initial instantaneous variance  |
| κ      | `kappa` | [0.01, 10.0]     | Mean-reversion speed            |
| θ      | `theta` | [0.01, 2.0]      | Long-run variance               |
| σ      | `sigma` | [0.01, 2.0]      | Vol-of-vol                      |
| ρ      | `rho`   | [-0.99, 0.99]    | Spot-variance correlation       |

## Configuration

Key `HConfig` fields (see `cpp/heston_calibrator_v2.h` for the full list):

| Field                   | Default | Description                              |
|-------------------------|---------|------------------------------------------|
| `Ncos`                  | 128     | COS expansion terms                      |
| `L_cos`                 | 12.0    | COS truncation (std-dev multiples)       |
| `de_maxiter`            | 80      | DE iterations                            |
| `de_popsize`            | 15      | DE population factor                     |
| `nm_maxiter`            | 500     | Nelder-Mead iterations                   |
| `lm_maxiter`            | 50      | LM iterations                            |
| `use_analytic_jacobian` | 1       | 1 = exact CF derivatives, 0 = FD        |
| `maturity_weighted`     | 1       | 1 = equal weight per maturity            |
| `n_restarts`            | 1       | Multi-start DE restarts                  |
| `seed`                  | 42      | RNG seed for reproducibility             |

Override via `config_overrides`:

```python
result = calibrate_heston_cpp(
    options,
    config_overrides={"de_maxiter": 150, "n_restarts": 3, "seed": 0},
)
```

## References

- Heston, S. L. (1993). A closed-form solution for options with stochastic volatility with applications to bond and currency options. *Review of Financial Studies*, 6(2), 327–343.
- Fang, F. & Oosterlee, C. W. (2009). A novel pricing method for European options based on Fourier-cosine series expansions. *SIAM Journal on Scientific Computing*, 31(2), 826–848.
- Lord, R. & Kahl, C. (2010). Complex logarithms in Heston-like models. *Mathematical Finance*, 20(4), 671–694.

## Citation

```bibtex
@software{heston_calibrator,
  author  = {Michael},
  title   = {Heston Model Calibrator: High-Performance C++17 Implementation},
  year    = {2025},
  url     = {https://github.com/USERNAME/heston-calibrator}
}
```

## License

MIT — see [LICENSE](LICENSE).
