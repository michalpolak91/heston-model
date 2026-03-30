/**
 * Heston Model Calibrator v2 — Pure C++17 Implementation
 *
 * Drop-in replacement for the QuantLib-based heston_calibrator.
 * Uses the same architecture as rough_heston_calibrator:
 *   - COS expansion for option pricing (Fang & Oosterlee 2009)
 *   - Closed-form Heston characteristic function (Heston 1993)
 *   - Differential Evolution (DE/best/1/bin) + Nelder-Mead polish
 *   - Zero-allocation workspace with pre-computed COS phases
 *   - Newton-Raphson IV solver (seeded with market IV)
 *   - Per-option weights (moneyness, liquidity, Gaussian ATM)
 *
 * No external dependencies (no QuantLib, no Boost). Pure C++17 + <cmath>.
 *
 * References:
 *   - Heston (1993), "A closed-form solution for options with stochastic
 *     volatility with applications to bond and currency options"
 *   - Fang & Oosterlee (2009), "A novel pricing method for European options
 *     based on Fourier-cosine series expansions"
 *   - Lord & Kahl (2010), "Complex logarithms in Heston-like models"
 */

#ifndef HESTON_CALIBRATOR_V2_H
#define HESTON_CALIBRATOR_V2_H

#ifdef _WIN32
  #ifdef HESTON_CALIBRATOR_V2_EXPORTS
    #define HESTON_V2_API __declspec(dllexport)
  #else
    #define HESTON_V2_API __declspec(dllimport)
  #endif
#else
  #define HESTON_V2_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ── Option data for calibration ─────────────────────────────── */

typedef struct {
    double log_moneyness;     /* k = ln(K/S), S normalised to 1   */
    double maturity;          /* T in years                        */
    double market_iv;         /* market implied vol (decimal, e.g. 0.65) */
    double market_price;      /* BS call price at market IV (S=1)  */
    double inv_vega;          /* 1/vega for price→IV conversion    */
    double weight;            /* per-option weight (default 1.0)   */
} HOptionData;

/* ── Heston parameters ───────────────────────────────────────── */

typedef struct {
    double v0;       /* initial instantaneous variance           */
    double kappa;    /* mean-reversion speed                     */
    double theta;    /* long-run variance                        */
    double sigma;    /* vol-of-vol (ξ)                           */
    double rho;      /* price–variance correlation               */
} HParams;

/* ── Calibration configuration ───────────────────────────────── */

typedef struct {
    /* COS pricer (full resolution — used for NM polish + final eval) */
    int    Ncos;          /* COS expansion terms (default: 128)       */
    double L_cos;         /* COS truncation in std-dev multiples (12) */

    /* DE-phase COS resolution (two-tier: lower res for DE, full for NM) */
    int    de_Ncos;       /* COS terms during DE (default: 128)       */
    double de_L_cos;      /* COS truncation during DE (default: 12)   */

    /* Differential Evolution */
    int    de_maxiter;    /* DE iterations (default: 80)              */
    int    de_popsize;    /* DE population factor (default: 15)       */
    double de_F;          /* DE mutation factor (default: 0.8)        */
    double de_CR;         /* DE crossover probability (default: 0.7)  */
    double de_tol;        /* DE convergence tolerance (default: 1e-7) */

    /* Nelder-Mead polish */
    int    nm_maxiter;    /* NM iterations (default: 500)             */
    double nm_tol;        /* NM convergence tolerance (default: 1e-10)*/

    /* Levenberg-Marquardt polish */
    int    lm_maxiter;    /* LM iterations (default: 50)              */
    double lm_tol;        /* LM convergence tolerance (default: 1e-10)*/

    /* Loss configuration */
    int    maturity_weighted;  /* 1 = equal weight per maturity      */
    int    price_space;        /* 0 = IV-space loss (default)          */
                               /* 1 = vega-weighted price loss         */
                               /* 2 = raw price loss (no vega weights) */
                               /* 3 = relative price error             */

    /* Bounds [lo, hi] for each parameter */
    double v0_lo,    v0_hi;
    double kappa_lo, kappa_hi;
    double theta_lo, theta_hi;
    double sigma_lo, sigma_hi;
    double rho_lo,   rho_hi;

    /* Seed for reproducibility */
    unsigned int seed;

    /* Multi-start: number of DE restarts with different seeds */
    int n_restarts;       /* default 1 = single run; set >1 for multi-start */

    /* Analytic Jacobian: use exact CF derivatives in LM phase */
    int use_analytic_jacobian;  /* 0 = numerical FD (default), 1 = analytic */
} HConfig;

/* ── Calibration result ──────────────────────────────────────── */

typedef struct {
    HParams  params;
    double   rmse;                  /* overall IV RMSE            */
    double   calibration_time_s;    /* wall-clock seconds         */
    int      success;               /* 1 = success, 0 = failure   */
    int      n_evals;               /* total objective evaluations*/
    char     error_message[256];
} HCalibrationResult;

/* ── Per-maturity diagnostics ────────────────────────────────── */

typedef struct {
    double maturity;
    double rmse;
    int    n_options;
} HMaturityDiag;

/* ═══════════════════════════════════════════════════════════════
 *  Public API
 * ═══════════════════════════════════════════════════════════════ */

/**
 * Fill config with sensible defaults (crypto-tuned).
 */
HESTON_V2_API void h_default_config(HConfig* cfg);

/**
 * Calibrate standard Heston to a set of options.
 *
 * @param options      Array of option data (k, T, market_iv, weight).
 * @param n_options    Number of options.
 * @param cfg          Calibration configuration.
 * @param result       Output: calibrated parameters + diagnostics.
 * @return 1 on success, 0 on failure.
 */
HESTON_V2_API int h_calibrate(
    const HOptionData* options,
    int n_options,
    const HConfig* cfg,
    HCalibrationResult* result
);

/**
 * Compute model implied vols for given options and params.
 *
 * @param options      Array of option data (only k, T used).
 * @param n_options    Number of options.
 * @param params       Model parameters.
 * @param Ncos         COS expansion terms.
 * @param L_cos        COS truncation range.
 * @param model_iv     Output array (caller-allocated, length n_options).
 * @return 1 on success, 0 on failure.
 */
HESTON_V2_API int h_compute_iv(
    const HOptionData* options,
    int n_options,
    const HParams* params,
    int Ncos,
    double L_cos,
    double* model_iv
);

/**
 * Compute per-maturity RMSE diagnostics.
 *
 * @param options         Array of option data.
 * @param n_options       Number of options.
 * @param params          Model parameters.
 * @param Ncos, L_cos     COS config.
 * @param diag            Output array (caller-allocated).
 * @param max_maturities  Size of diag array.
 * @param n_maturities    Output: actual number of maturities filled.
 * @return 1 on success, 0 on failure.
 */
HESTON_V2_API int h_maturity_diagnostics(
    const HOptionData* options,
    int n_options,
    const HParams* params,
    int Ncos, double L_cos,
    HMaturityDiag* diag,
    int max_maturities,
    int* n_maturities
);

/**
 * Check the Feller condition: 2*kappa*theta > sigma^2.
 *
 * @return 1 if satisfied, 0 if violated.
 */
HESTON_V2_API int h_check_feller(double kappa, double theta, double sigma);

#ifdef __cplusplus
}
#endif

#endif /* HESTON_CALIBRATOR_V2_H */
