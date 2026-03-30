#!/usr/bin/env python3
"""
Generate synthetic option data for testing the Heston calibrator.

Creates a JSON file with European call options priced under Black-Scholes
with a realistic volatility smile.  The resulting file is consumed by
``examples/example_calibration.py``.

Usage
-----
    python generate_synthetic_options.py [--spot 90000] [--iv 0.55] [-o options.json]

Output JSON schema
------------------
    {
      "spot": 90000.0,
      "description": "...",
      "options": [
        {"log_moneyness": -0.15, "maturity": 0.0411, "market_iv": 0.582, ...},
        ...
      ]
    }
"""

import argparse
import json
import math
from typing import List, Dict

import numpy as np
from scipy.stats import norm


def bs_call_price(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
    """Black-Scholes call price."""
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)


def bs_vega(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
    """Black-Scholes vega (dC/dsigma)."""
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return S * norm.pdf(d1) * math.sqrt(T)


def generate_options(
    spot: float = 90_000.0,
    base_iv: float = 0.55,
    maturities_days: List[int] = None,
    moneyness_range: tuple = (-0.25, 0.25),
    n_strikes_per_mat: int = 15,
    smile_curvature: float = 0.8,
    smile_skew: float = -0.15,
    noise_pct: float = 0.005,
    seed: int = 42,
) -> List[Dict]:
    """
    Generate a realistic-looking option chain with volatility smile.

    Parameters
    ----------
    spot : float
        Spot price (e.g. 90000 for BTC).
    base_iv : float
        ATM implied volatility (e.g. 0.55 = 55%).
    maturities_days : list of int
        Expiries in days.  Default: [15, 30, 60, 90, 180].
    moneyness_range : tuple
        (min, max) log-moneyness.
    n_strikes_per_mat : int
        Number of strikes per maturity.
    smile_curvature : float
        Quadratic smile coefficient (higher = more curvature).
    smile_skew : float
        Linear skew (negative = steeper for OTM puts).
    noise_pct : float
        Relative IV noise (e.g. 0.005 = 0.5%).
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    list of dict
        Keys: log_moneyness, maturity, market_iv, strike, price.
    """
    if maturities_days is None:
        maturities_days = [15, 30, 60, 90, 180]

    rng = np.random.default_rng(seed)
    options = []

    for days in maturities_days:
        T = days / 365.25

        # Slight ATM term structure
        atm_iv = base_iv * (1.0 + 0.05 * math.log(T / 0.25))

        ks = np.linspace(moneyness_range[0], moneyness_range[1], n_strikes_per_mat)

        for k in ks:
            K = spot * math.exp(k)

            # Smile: IV(k) = ATM + skew * k + curvature * k^2
            iv = atm_iv + smile_skew * k + smile_curvature * k**2

            # Add small noise
            iv *= 1.0 + rng.normal(0, noise_pct)
            iv = max(iv, 0.05)
            iv = min(iv, 3.0)

            price = bs_call_price(spot, K, T, iv)

            options.append({
                "log_moneyness": round(float(k), 6),
                "maturity":      round(float(T), 8),
                "market_iv":     round(float(iv), 6),
                "strike":        round(float(K), 2),
                "price":         round(float(price), 4),
            })

    return options


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic option data for Heston calibration testing"
    )
    parser.add_argument("--spot", type=float, default=90_000.0,
                        help="Spot price (default: 90000)")
    parser.add_argument("--iv", type=float, default=0.55,
                        help="Base ATM IV (default: 0.55)")
    parser.add_argument("-o", "--output", type=str, default="synthetic_options.json",
                        help="Output JSON file (default: synthetic_options.json)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")

    args = parser.parse_args()

    options = generate_options(spot=args.spot, base_iv=args.iv, seed=args.seed)

    data = {
        "spot": args.spot,
        "description": (
            f"Synthetic European call options with Black-Scholes smile. "
            f"Spot={args.spot}, base_IV={args.iv}, {len(options)} options across "
            f"5 maturities (15d, 30d, 60d, 90d, 180d). "
            f"Smile: skew=-0.15, curvature=0.8, noise=0.5%."
        ),
        "options": options,
    }

    with open(args.output, "w") as f:
        json.dump(data, f, indent=2)

    print(f"Generated {len(options)} synthetic options -> {args.output}")
    print(f"  Spot:       ${args.spot:,.2f}")
    print(f"  Base IV:    {args.iv:.1%}")
    print(f"  Maturities: 15d, 30d, 60d, 90d, 180d ({len(options)//5} strikes each)")


if __name__ == "__main__":
    main()
