#!/usr/bin/env python3
"""
Example: calibrate the Heston model to synthetic option data.

Demonstrates the Python -> C++ DLL workflow:

    1. Load synthetic options (JSON)
    2. Call calibrate_heston_cpp() — Differential Evolution + Nelder-Mead + LM
    3. Compute model IVs and compare to market
    4. Print per-maturity diagnostics

Prerequisites
-------------
    1. Build the DLL:
           cd cpp && mkdir build && cd build
           cmake .. && cmake --build . --config Release
    2. Copy the DLL to python/:
           Windows: copy cpp\\build\\bin\\Release\\heston_calibrator_v2.dll python\\
           Linux:   cp cpp/build/lib/libheston_calibrator_v2.so python/
    3. Install Python dependencies:
           pip install numpy scipy

Usage
-----
    python example_calibration.py
    python example_calibration.py --data ../data/synthetic_options.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np

# Make the python/ wrapper importable from examples/
script_dir = os.path.dirname(os.path.abspath(__file__))
python_dir = os.path.join(os.path.dirname(script_dir), "python")
sys.path.insert(0, python_dir)

from heston_cpp_wrapper import (
    calibrate_heston_cpp,
    compute_model_iv_cpp,
    maturity_diagnostics_cpp,
    check_feller_condition,
    is_available as cpp_available,
)


def main():
    parser = argparse.ArgumentParser(description="Heston calibration example")
    parser.add_argument(
        "--data",
        type=str,
        default=os.path.join(script_dir, "..", "data", "synthetic_options.json"),
        help="Path to JSON option data",
    )
    args = parser.parse_args()

    # ── Check DLL availability ────────────────────────────────────────────
    if not cpp_available():
        print("ERROR: heston_calibrator_v2 DLL not found.")
        print("Build instructions: see docs/BUILD.md")
        sys.exit(1)

    # ── Load option data ──────────────────────────────────────────────────
    with open(args.data) as f:
        data = json.load(f)

    spot = data["spot"]
    options = data["options"]
    print(f"Loaded {len(options)} options  (spot = ${spot:,.2f})")

    cal_options = [
        {
            "log_moneyness": o["log_moneyness"],
            "maturity":      o["maturity"],
            "market_iv":     o["market_iv"],
        }
        for o in options
    ]

    # ── Calibrate ─────────────────────────────────────────────────────────
    print("\nCalibrating Heston model (DE + Nelder-Mead + LM) ...")
    t0 = time.perf_counter()
    result = calibrate_heston_cpp(cal_options)
    wall_time = time.perf_counter() - t0

    if not result["success"]:
        print(f"Calibration FAILED: {result['error_message']}")
        sys.exit(1)

    p = result["params"]
    print(f"\n{'='*60}")
    print("Calibrated parameters:")
    print(f"  v0    = {p['v0']:.6f}   (initial variance)")
    print(f"  kappa = {p['kappa']:.6f}   (mean-reversion speed)")
    print(f"  theta = {p['theta']:.6f}   (long-run variance)")
    print(f"  sigma = {p['sigma']:.6f}   (vol-of-vol)")
    print(f"  rho   = {p['rho']:.6f}   (spot-vol correlation)")
    print(f"\n  RMSE(IV)  = {result['rmse']:.6f}")
    print(f"  Time      = {wall_time:.2f}s  (C++ internal: {result['calibration_time_s']:.2f}s)")
    print(f"  Obj evals = {result['n_evals']}")
    print(f"  Feller    = {'satisfied' if result['feller_satisfied'] else 'VIOLATED'}")

    # ── Model IVs ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("Model vs Market IV (first 10 options):")
    model_ivs = compute_model_iv_cpp(cal_options, p)

    print(f"  {'k':>8s}  {'T':>8s}  {'Mkt IV':>8s}  {'Mod IV':>8s}  {'Err':>8s}")
    for i in range(min(10, len(cal_options))):
        k   = cal_options[i]["log_moneyness"]
        T   = cal_options[i]["maturity"]
        mkt = cal_options[i]["market_iv"]
        mod = model_ivs[i]
        print(f"  {k:8.4f}  {T:8.5f}  {mkt:8.4f}  {mod:8.4f}  {mod - mkt:+8.4f}")

    max_err  = float(np.nanmax(np.abs(model_ivs - np.array([o["market_iv"] for o in cal_options]))))
    mean_err = float(np.nanmean(np.abs(model_ivs - np.array([o["market_iv"] for o in cal_options]))))
    print(f"\n  Max  |IV error| = {max_err:.6f}")
    print(f"  Mean |IV error| = {mean_err:.6f}")

    # ── Per-maturity diagnostics ──────────────────────────────────────────
    print(f"\n{'='*60}")
    print("Per-maturity RMSE:")
    diags = maturity_diagnostics_cpp(cal_options, p)
    print(f"  {'T (years)':>10s}  {'N opts':>6s}  {'RMSE':>10s}")
    for d in diags:
        print(f"  {d['maturity']:10.5f}  {d['n_options']:6d}  {d['rmse']:10.6f}")

    print(f"\n{'='*60}")
    print("Done.")


if __name__ == "__main__":
    main()
