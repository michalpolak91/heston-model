"""
Python wrapper for the Heston C++ calibration library (ctypes).

Uses normalised option data (log_moneyness, maturity, market_iv):
  - COS expansion pricing (Fang & Oosterlee 2009)
  - Closed-form Heston characteristic function (Lord-Kahl formulation)
  - Differential Evolution (DE/best/1/bin) global optimiser
  - Nelder-Mead + Levenberg-Marquardt local polish
  - Analytic Jacobian for exact CF derivatives in LM phase

No QuantLib required — pure C++17.

Usage
-----
    from heston_cpp_wrapper import calibrate_heston_cpp

    options = [
        {'log_moneyness': -0.05, 'maturity': 0.25, 'market_iv': 0.52},
        ...
    ]
    result = calibrate_heston_cpp(options)
    if result['success']:
        print(result['params'])
"""

import ctypes
import os
import platform
from typing import List, Dict, Any, Optional
import numpy as np
from scipy.special import erfc as _erfc


# ═══════════════════════════════════════════════════════════════
#  Library loading
# ═══════════════════════════════════════════════════════════════

def _get_library_path() -> str:
    """Locate the compiled heston_calibrator_v2 shared library.

    Looks in the same directory as this file.  After building, copy
    (or symlink) the DLL / .so / .dylib here:

        Windows : python/heston_calibrator_v2.dll
        Linux   : python/libheston_calibrator_v2.so
        macOS   : python/libheston_calibrator_v2.dylib
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if platform.system() == 'Windows':
        lib_name = 'heston_calibrator_v2.dll'
    elif platform.system() == 'Darwin':
        lib_name = 'libheston_calibrator_v2.dylib'
    else:
        lib_name = 'libheston_calibrator_v2.so'

    lib_path = os.path.join(current_dir, lib_name)
    if not os.path.exists(lib_path):
        raise FileNotFoundError(
            f"Could not find Heston library at {lib_path}.\n"
            "Build instructions: see docs/BUILD.md\n"
            "  cd cpp && mkdir build && cd build\n"
            "  cmake .. && cmake --build . --config Release\n"
            "Then copy the DLL/so to python/"
        )
    return lib_path


try:
    _lib_path = _get_library_path()
    _h_lib = ctypes.CDLL(_lib_path)
except FileNotFoundError as e:
    print(f"Warning: {e}")
    _h_lib = None


# ═══════════════════════════════════════════════════════════════
#  C structures — must match heston_calibrator_v2.h exactly
# ═══════════════════════════════════════════════════════════════

class _HOptionDataC(ctypes.Structure):
    _fields_ = [
        ('log_moneyness', ctypes.c_double),
        ('maturity',      ctypes.c_double),
        ('market_iv',     ctypes.c_double),
        ('market_price',  ctypes.c_double),
        ('inv_vega',      ctypes.c_double),
        ('weight',        ctypes.c_double),
    ]


class _HParamsC(ctypes.Structure):
    _fields_ = [
        ('v0',    ctypes.c_double),
        ('kappa', ctypes.c_double),
        ('theta', ctypes.c_double),
        ('sigma', ctypes.c_double),
        ('rho',   ctypes.c_double),
    ]


class _HConfigC(ctypes.Structure):
    _fields_ = [
        ('Ncos',   ctypes.c_int),
        ('L_cos',  ctypes.c_double),

        ('de_Ncos',   ctypes.c_int),
        ('de_L_cos',  ctypes.c_double),

        ('de_maxiter', ctypes.c_int),
        ('de_popsize', ctypes.c_int),
        ('de_F',       ctypes.c_double),
        ('de_CR',      ctypes.c_double),
        ('de_tol',     ctypes.c_double),

        ('nm_maxiter', ctypes.c_int),
        ('nm_tol',     ctypes.c_double),

        ('lm_maxiter', ctypes.c_int),
        ('lm_tol',     ctypes.c_double),

        ('maturity_weighted', ctypes.c_int),
        ('price_space',      ctypes.c_int),

        ('v0_lo',    ctypes.c_double), ('v0_hi',    ctypes.c_double),
        ('kappa_lo', ctypes.c_double), ('kappa_hi', ctypes.c_double),
        ('theta_lo', ctypes.c_double), ('theta_hi', ctypes.c_double),
        ('sigma_lo', ctypes.c_double), ('sigma_hi', ctypes.c_double),
        ('rho_lo',   ctypes.c_double), ('rho_hi',   ctypes.c_double),

        ('seed', ctypes.c_uint),
        ('n_restarts', ctypes.c_int),
        ('use_analytic_jacobian', ctypes.c_int),
    ]


class _HCalibrationResultC(ctypes.Structure):
    _fields_ = [
        ('params',             _HParamsC),
        ('rmse',               ctypes.c_double),
        ('calibration_time_s', ctypes.c_double),
        ('success',            ctypes.c_int),
        ('n_evals',            ctypes.c_int),
        ('error_message',      ctypes.c_char * 256),
    ]


class _HMaturityDiagC(ctypes.Structure):
    _fields_ = [
        ('maturity',  ctypes.c_double),
        ('rmse',      ctypes.c_double),
        ('n_options', ctypes.c_int),
    ]


# ═══════════════════════════════════════════════════════════════
#  Register function signatures
# ═══════════════════════════════════════════════════════════════

if _h_lib is not None:
    _h_lib.h_default_config.argtypes = [ctypes.POINTER(_HConfigC)]
    _h_lib.h_default_config.restype  = None

    _h_lib.h_calibrate.argtypes = [
        ctypes.POINTER(_HOptionDataC),
        ctypes.c_int,
        ctypes.POINTER(_HConfigC),
        ctypes.POINTER(_HCalibrationResultC),
    ]
    _h_lib.h_calibrate.restype = ctypes.c_int

    _h_lib.h_compute_iv.argtypes = [
        ctypes.POINTER(_HOptionDataC),
        ctypes.c_int,
        ctypes.POINTER(_HParamsC),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
    ]
    _h_lib.h_compute_iv.restype = ctypes.c_int

    _h_lib.h_maturity_diagnostics.argtypes = [
        ctypes.POINTER(_HOptionDataC),
        ctypes.c_int,
        ctypes.POINTER(_HParamsC),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(_HMaturityDiagC),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    _h_lib.h_maturity_diagnostics.restype = ctypes.c_int

    _h_lib.h_check_feller.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    _h_lib.h_check_feller.restype = ctypes.c_int


# ═══════════════════════════════════════════════════════════════
#  Helper: build C option array from Python list-of-dicts
# ═══════════════════════════════════════════════════════════════

def _make_option_array(options: List[Dict]) -> ctypes.Array:
    """Convert list of {'log_moneyness', 'maturity', 'market_iv'} dicts.

    If 'market_price' and 'inv_vega' are not provided they are computed
    from market_iv using normalised Black-Scholes (S=1, r=0).
    'weight' defaults to 1.0 (uniform weighting).
    """
    n = len(options)
    arr = (_HOptionDataC * n)()
    _inv_sqrt2pi = 1.0 / np.sqrt(2.0 * np.pi)
    for i, o in enumerate(options):
        k   = o['log_moneyness']
        T   = o['maturity']
        iv  = o['market_iv']
        arr[i].log_moneyness = k
        arr[i].maturity      = T
        arr[i].market_iv     = iv

        if 'market_price' in o and 'inv_vega' in o:
            arr[i].market_price = o['market_price']
            arr[i].inv_vega     = o['inv_vega']
        else:
            sigma = max(iv, 1e-6)
            sqrtT = np.sqrt(T)
            K     = np.exp(k)
            d1    = (-k + 0.5 * sigma * sigma * T) / (sigma * sqrtT)
            d2    = d1 - sigma * sqrtT
            _ncdf = lambda x: 0.5 * _erfc(-x / np.sqrt(2.0))
            arr[i].market_price = _ncdf(d1) - K * _ncdf(d2)
            vega = sqrtT * _inv_sqrt2pi * np.exp(-0.5 * d1 * d1)
            arr[i].inv_vega = 1.0 / vega if vega > 1e-30 else 0.0

        arr[i].weight = o.get('weight', 1.0)
    return arr


def _make_config(overrides: Optional[Dict] = None) -> _HConfigC:
    """Get default config with optional field overrides."""
    cfg = _HConfigC()
    _h_lib.h_default_config(ctypes.byref(cfg))
    if overrides:
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    return cfg


# ═══════════════════════════════════════════════════════════════
#  Weighting utilities
# ═══════════════════════════════════════════════════════════════

def add_moneyness_weights(
    options: List[Dict],
    n_bins: int = 5,
) -> List[Dict]:
    """Per-maturity moneyness bin weights.

    Divides |k| into ``n_bins`` equal-width bins per maturity.
    Each occupied bin contributes equally regardless of how many options
    fall in it.  Weights sum to 1.0 per maturity.

    Modifies *options* in-place and returns the list.
    """
    from collections import defaultdict
    groups: Dict[float, List[int]] = defaultdict(list)
    for idx, o in enumerate(options):
        groups[o['maturity']].append(idx)

    for T, indices in groups.items():
        abs_k = np.array([abs(options[i]['log_moneyness']) for i in indices])
        J = len(abs_k)
        if J <= 1:
            for i in indices:
                options[i]['weight'] = 1.0
            continue
        edges = np.linspace(0.0, abs_k.max() + 1e-12, n_bins + 1)
        bin_idx = np.clip(np.digitize(abs_k, edges) - 1, 0, n_bins - 1)
        counts = np.bincount(bin_idx, minlength=n_bins)
        n_occupied = int(np.sum(counts > 0))
        w = np.zeros(J)
        for b in range(n_bins):
            mask_b = bin_idx == b
            if counts[b] > 0:
                w[mask_b] = 1.0 / (n_occupied * counts[b])
        for j, i in enumerate(indices):
            options[i]['weight'] = float(w[j])

    return options


def add_gaussian_atm_weights(
    options: List[Dict],
    bandwidth: float = 0.05,
    floor: float = 0.05,
) -> List[Dict]:
    """Gaussian kernel weighting centred at ATM (k=0), per maturity.

    weight w(k) ∝ exp(−k² / 2h²)  with per-maturity normalisation.

    Modifies *options* in-place and returns the list.
    """
    from collections import defaultdict
    groups: Dict[float, List[int]] = defaultdict(list)
    for idx, o in enumerate(options):
        groups[o['maturity']].append(idx)

    inv_2h2 = 1.0 / (2.0 * bandwidth * bandwidth)
    for T, indices in groups.items():
        J = len(indices)
        if J <= 1:
            for i in indices:
                options[i]['weight'] = 1.0
            continue
        k_arr = np.array([options[i]['log_moneyness'] for i in indices])
        raw_w = np.exp(-k_arr ** 2 * inv_2h2)
        raw_w = np.maximum(raw_w, floor)
        raw_w /= raw_w.sum()
        for j, i in enumerate(indices):
            options[i]['weight'] = float(raw_w[j])

    return options


def add_liquidity_weights(
    options: List[Dict],
    liquidity_values: List[float],
    *,
    transform: str = "log",
    floor: float = 0.05,
) -> List[Dict]:
    """Weight options by a liquidity proxy (e.g. open interest), per maturity.

    Supports transforms: "log" (w ∝ log(1+OI)), "sqrt", "linear".

    Modifies *options* in-place and returns the list.
    """
    assert len(options) == len(liquidity_values)

    from collections import defaultdict
    groups: Dict[float, List[int]] = defaultdict(list)
    for idx, o in enumerate(options):
        groups[o['maturity']].append(idx)

    for T, indices in groups.items():
        J = len(indices)
        if J <= 1:
            for i in indices:
                options[i]['weight'] = 1.0
            continue

        liq = np.array([max(liquidity_values[i], 0.0) for i in indices])

        if transform == "log":
            raw_w = np.log1p(liq)
        elif transform == "sqrt":
            raw_w = np.sqrt(liq)
        elif transform == "linear":
            raw_w = liq.copy()
        else:
            raise ValueError(f"Unknown transform '{transform}'")

        max_w = raw_w.max()
        if max_w > 0:
            raw_w = np.maximum(raw_w, floor * max_w)
        else:
            raw_w = np.ones(J)

        raw_w /= raw_w.sum()
        for j, i in enumerate(indices):
            options[i]['weight'] = float(raw_w[j])

    return options


# ═══════════════════════════════════════════════════════════════
#  Public API
# ═══════════════════════════════════════════════════════════════

def calibrate_heston_cpp(
    options: List[Dict],
    config_overrides: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Calibrate Heston model parameters via C++ (DE + Nelder-Mead + LM).

    Uses COS expansion pricing with the closed-form Heston characteristic
    function.  No QuantLib dependency — pure C++17.

    Parameters
    ----------
    options : list of dict
        Each dict must have keys 'log_moneyness', 'maturity', 'market_iv'.
        IV in decimal form (e.g. 0.52 for 52%).
        Optional: 'weight' (default 1.0), 'market_price', 'inv_vega'.
    config_overrides : dict, optional
        HConfig field overrides, e.g. {'de_maxiter': 120, 'seed': 123}.

    Returns
    -------
    dict
        success, params (dict with v0/kappa/theta/sigma/rho),
        rmse, calibration_time_s, n_evals, error_message, feller_satisfied.
    """
    if _h_lib is None:
        raise RuntimeError(
            "Heston C++ library not loaded. Build the DLL first.\n"
            "See docs/BUILD.md for instructions."
        )
    if not options:
        raise ValueError("options list cannot be empty")

    opts_c = _make_option_array(options)
    cfg    = _make_config(config_overrides)
    res    = _HCalibrationResultC()

    _h_lib.h_calibrate(opts_c, len(options), ctypes.byref(cfg), ctypes.byref(res))

    feller_ok = False
    if res.success:
        feller_ok = bool(_h_lib.h_check_feller(
            res.params.kappa, res.params.theta, res.params.sigma
        ))

    return {
        'success': bool(res.success),
        'params': {
            'v0':    res.params.v0,
            'kappa': res.params.kappa,
            'theta': res.params.theta,
            'sigma': res.params.sigma,
            'rho':   res.params.rho,
        },
        'rmse':               res.rmse,
        'calibration_time_s': res.calibration_time_s,
        'n_evals':            res.n_evals,
        'error_message':      res.error_message.decode('utf-8').rstrip('\x00'),
        'feller_satisfied':   feller_ok,
    }


def compute_model_iv_cpp(
    options: List[Dict],
    params: Dict[str, float],
    Ncos: int = 128,
    L_cos: float = 12.0,
) -> np.ndarray:
    """
    Compute model implied volatilities for given Heston parameters.

    Parameters
    ----------
    options : list of dict
        Same format as calibrate_heston_cpp (only k and T are used).
    params : dict
        Keys: v0, kappa, theta, sigma, rho.
    Ncos : int
        COS expansion terms (default 128).
    L_cos : float
        COS truncation range in std-dev multiples (default 12.0).

    Returns
    -------
    numpy.ndarray
        Model IVs, same length as *options*.
    """
    if _h_lib is None:
        raise RuntimeError("Heston C++ library not loaded.")
    if not options:
        raise ValueError("options list cannot be empty")

    n = len(options)
    opts_c = _make_option_array(options)
    par_c  = _HParamsC(
        v0=params['v0'], kappa=params['kappa'], theta=params['theta'],
        sigma=params['sigma'], rho=params['rho'],
    )
    iv_out = (ctypes.c_double * n)()

    _h_lib.h_compute_iv(opts_c, n, ctypes.byref(par_c), Ncos, L_cos, iv_out)
    return np.array(iv_out[:])


def maturity_diagnostics_cpp(
    options: List[Dict],
    params: Dict[str, float],
    Ncos: int = 128,
    L_cos: float = 12.0,
    max_maturities: int = 50,
) -> List[Dict]:
    """
    Per-maturity RMSE diagnostics.

    Returns
    -------
    list of dict
        [{'maturity': float, 'n_options': int, 'rmse': float}, ...]
    """
    if _h_lib is None:
        raise RuntimeError("Heston C++ library not loaded.")

    n = len(options)
    opts_c = _make_option_array(options)
    par_c  = _HParamsC(
        v0=params['v0'], kappa=params['kappa'], theta=params['theta'],
        sigma=params['sigma'], rho=params['rho'],
    )
    diag   = (_HMaturityDiagC * max_maturities)()
    n_mats = ctypes.c_int(0)

    _h_lib.h_maturity_diagnostics(
        opts_c, n, ctypes.byref(par_c),
        Ncos, L_cos,
        diag, max_maturities, ctypes.byref(n_mats),
    )

    return [
        {
            'maturity':  diag[i].maturity,
            'n_options': diag[i].n_options,
            'rmse':      diag[i].rmse,
        }
        for i in range(n_mats.value)
    ]


def check_feller_condition(kappa: float, theta: float, sigma: float) -> bool:
    """Check Feller condition: 2*kappa*theta > sigma^2."""
    if _h_lib is None:
        return (2.0 * kappa * theta) > (sigma * sigma)
    return bool(_h_lib.h_check_feller(kappa, theta, sigma))


def is_available() -> bool:
    """Return True if the C++ library is loaded and ready."""
    return _h_lib is not None


# ═══════════════════════════════════════════════════════════════
#  Self-test
# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("Heston C++ Wrapper (COS + DE/NM/LM, no QuantLib)")
    print("=" * 55)

    if not is_available():
        print("\nLibrary not loaded.  Build instructions:")
        print("  cd cpp && mkdir build && cd build")
        print("  cmake .. && cmake --build . --config Release")
        print("  copy DLL to python/")
        raise SystemExit(1)

    print("Library loaded OK.")

    test_options = []
    for T in [0.1, 0.3]:
        for k in np.linspace(-0.15, 0.15, 7):
            iv = 0.50 + 0.2 * k**2 / T
            test_options.append({
                'log_moneyness': float(k),
                'maturity':      float(T),
                'market_iv':     float(iv),
            })

    print(f"\nCalibrating with {len(test_options)} synthetic options ...")
    result = calibrate_heston_cpp(
        test_options,
        config_overrides={'de_maxiter': 30, 'de_popsize': 10},
    )

    if result['success']:
        p = result['params']
        print(f"  v0={p['v0']:.6f}  kappa={p['kappa']:.4f}  "
              f"theta={p['theta']:.6f}  sigma={p['sigma']:.4f}  "
              f"rho={p['rho']:.4f}")
        print(f"  RMSE = {result['rmse']:.6f}")
        print(f"  Time = {result['calibration_time_s']:.3f}s")
        print(f"  Feller: {'satisfied' if result['feller_satisfied'] else 'violated'}")
    else:
        print(f"  FAILED: {result['error_message']}")
