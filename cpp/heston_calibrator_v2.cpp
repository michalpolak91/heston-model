/**
 * Heston Model Calibrator v2 — Pure C++17 Implementation
 *
 * Architecture mirrors rough_heston_calibrator.cpp:
 *   1. Black-Scholes helpers (call price, IV bisection, Newton IV)
 *   2. COS pricing grid (Fang & Oosterlee 2009)
 *   3. Closed-form Heston characteristic function (Lord-Kahl formulation)
 *   4. Surface data + calibration workspace (zero-allocation hot loop)
 *   5. Calibration objective (IV-space, price-space, maturity-weighted)
 *   6. Differential Evolution (DE/best/1/bin with dithering)
 *   7. Nelder-Mead polish (bounded)
 *   8. Public API
 *
 * NO external dependencies — pure standard library.
 */

#include "heston_calibrator_v2.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <chrono>
#include <functional>
#include <numeric>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using cx = std::complex<double>;
static const double PI = 3.14159265358979323846;
static const double INV_SQRT2PI = 1.0 / std::sqrt(2.0 * PI);
static const cx    I(0.0, 1.0);

/* ═══════════════════════════════════════════════════════════════
 *  1. Black-Scholes helpers
 * ═══════════════════════════════════════════════════════════════ */

static double norm_cdf(double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

static double bs_call(double S, double K, double T, double r, double sigma) {
    if (sigma < 1e-12 || T < 1e-12)
        return std::max(S - K * std::exp(-r * T), 0.0);
    double sqrtT = std::sqrt(T);
    double d1 = (std::log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrtT);
    double d2 = d1 - sigma * sqrtT;
    return S * norm_cdf(d1) - K * std::exp(-r * T) * norm_cdf(d2);
}

/**
 * Vectorised bisection IV solver.
 * Prices: absolute call prices (S=1, r=0). K = exp(k). T = maturity.
 */
static void implied_vol_bisection(
    const double* prices, const double* K, int J, double T,
    double* iv_out, double tol = 1e-12, int max_iter = 100)
{
    double S = 1.0, r = 0.0;
    std::vector<double> lo(J, 1e-6), hi(J, 5.0);
    std::vector<double> f_lo(J), f_hi(J);
    std::vector<bool> ok(J, true);

    for (int j = 0; j < J; ++j) {
        if (!std::isfinite(prices[j]) || prices[j] <= 0.0) {
            ok[j] = false;
            continue;
        }
        f_lo[j] = bs_call(S, K[j], T, r, lo[j]) - prices[j];
        f_hi[j] = bs_call(S, K[j], T, r, hi[j]) - prices[j];
    }

    for (int iter = 0; iter < 8; ++iter) {
        bool any_expand = false;
        for (int j = 0; j < J; ++j) {
            if (ok[j] && f_lo[j] * f_hi[j] > 0.0) {
                hi[j] *= 2.0;
                f_hi[j] = bs_call(S, K[j], T, r, hi[j]) - prices[j];
                any_expand = true;
            }
        }
        if (!any_expand) break;
    }

    std::vector<bool> brack(J);
    for (int j = 0; j < J; ++j)
        brack[j] = ok[j] && (f_lo[j] * f_hi[j] <= 0.0);

    for (int iter = 0; iter < max_iter; ++iter) {
        bool converged = true;
        for (int j = 0; j < J; ++j) {
            if (!brack[j]) continue;
            double mid = 0.5 * (lo[j] + hi[j]);
            double f_mid = bs_call(S, K[j], T, r, mid) - prices[j];
            if (f_lo[j] * f_mid <= 0.0) {
                hi[j] = mid;
            } else {
                lo[j] = mid;
                f_lo[j] = f_mid;
            }
            if (std::abs(f_mid) > tol) converged = false;
        }
        if (converged) break;
    }

    for (int j = 0; j < J; ++j)
        iv_out[j] = brack[j] ? 0.5 * (lo[j] + hi[j])
                              : std::numeric_limits<double>::quiet_NaN();
}

/**
 * Newton-Raphson IV solver seeded with market IV.
 * Converges in ~5-8 iterations vs ~100 for bisection.
 */
static void implied_vol_newton(
    const double* prices, const double* K, int J, double T,
    const double* seed_iv, double* iv_out, int max_iter = 8)
{
    double sqrtT = std::sqrt(T);
    for (int j = 0; j < J; ++j) {
        double price = prices[j];
        if (!std::isfinite(price) || price <= 0.0) {
            iv_out[j] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        double sigma = std::clamp(seed_iv[j], 0.01, 3.0);
        for (int it = 0; it < max_iter; ++it) {
            double Kj = K[j];
            double d1 = (-std::log(Kj) + 0.5 * sigma * sigma * T) / (sigma * sqrtT);
            double d2 = d1 - sigma * sqrtT;
            double c = norm_cdf(d1) - Kj * norm_cdf(d2);
            double vega = sqrtT * INV_SQRT2PI * std::exp(-0.5 * d1 * d1);
            if (vega < 1e-30) break;
            double delta = (c - price) / vega;
            sigma -= delta;
            sigma = std::clamp(sigma, 1e-6, 5.0);
            if (std::abs(delta) < 1e-10) break;
        }
        iv_out[j] = sigma;
    }
}

/* ═══════════════════════════════════════════════════════════════
 *  2. COS pricing grid
 * ═══════════════════════════════════════════════════════════════ */

struct COSGrid {
    double a, b;
    int    Ncos;
    std::vector<double> u;     // u_k = k*π/(b-a), length Ncos
    std::vector<double> Vk;    // payoff coefficients, length Ncos
};

static COSGrid build_cos_grid(double T, double iv_atm, int Ncos, double L) {
    COSGrid g;
    g.Ncos = Ncos;
    double clamped_iv = std::clamp(iv_atm, 0.05, 3.0);  // prevent overflow
    double std_dev = std::max(clamped_iv * std::sqrt(T), 0.05);
    g.a = std::min(-L * std_dev, -0.5);
    g.b = std::max( L * std_dev,  0.5);
    double bma = g.b - g.a;

    g.u.resize(Ncos);
    for (int k = 0; k < Ncos; ++k)
        g.u[k] = k * PI / bma;

    // Payoff coefficients for call: c=0, d=b
    double c = 0.0, d = g.b;
    g.Vk.resize(Ncos);
    for (int k = 0; k < Ncos; ++k) {
        double uk = g.u[k];
        double chi_k, psi_k;

        if (k == 0) {
            chi_k = std::exp(d) - std::exp(c);
            psi_k = d - c;
        } else {
            double cos_d = std::cos(uk * (d - g.a));
            double sin_d = std::sin(uk * (d - g.a));
            double cos_c = std::cos(uk * (c - g.a));
            double sin_c = std::sin(uk * (c - g.a));
            double denom = 1.0 + uk * uk;
            chi_k = (std::exp(d) * (cos_d + uk * sin_d)
                   - std::exp(c) * (cos_c + uk * sin_c)) / denom;
            psi_k = (std::sin(uk * (d - g.a)) - std::sin(uk * (c - g.a))) / uk;
        }
        g.Vk[k] = 2.0 / bma * (chi_k - psi_k);
    }
    return g;
}

/* ═══════════════════════════════════════════════════════════════
 *  3. Heston characteristic function (closed-form)
 *
 *  Using the Lord-Kahl (2010) formulation for numerical stability:
 *
 *  φ(u, T) = exp(C(u,T) + D(u,T)·v₀ + i·u·r·T)
 *
 *  With r=0 (crypto / normalised pricing):
 *    a   = −½u(u+i)
 *    β   = κ − ρσiu
 *    d   = √(β² − σ²·2a) = √(β² + σ²u(u+i))
 *    g   = (β−d)/(β+d)
 *    D   = (β−d)/σ² · (1 − e^{−dT}) / (1 − g·e^{−dT})
 *    C   = κθ/σ² · ((β−d)T − 2·ln((1 − g·e^{−dT})/(1−g)))
 *
 *  Branch cut: Re(d) ≥ 0 (Lord-Kahl convention).
 * ═══════════════════════════════════════════════════════════════ */

static void heston_cf(
    const cx* u_arr, int Nu, double T,
    double v0, double kappa, double theta, double sigma, double rho,
    cx* phi_out)
{
    double sig2 = sigma * sigma;

    for (int i = 0; i < Nu; ++i) {
        cx u = u_arr[i];

        // a = −½u(u+i)   [the characteristic exponent coefficient]
        cx a = -0.5 * u * (u + I);

        // β = κ − ρσiu
        cx beta = kappa - rho * sigma * I * u;

        // d = √(β² − 2σ²a) = √(β² + σ²u(u+i))
        cx disc = beta * beta - 2.0 * sig2 * a;
        cx d = std::sqrt(disc);

        // Lord-Kahl: enforce Re(d) ≥ 0
        if (d.real() < 0.0) d = -d;

        // g = (β − d) / (β + d)
        cx bmd = beta - d;
        cx bpd = beta + d;
        cx g(0.0, 0.0);
        if (std::abs(bpd) > 1e-30)
            g = bmd / bpd;

        // exp(−dT)
        cx edT = std::exp(-d * T);

        // D = (β−d)/σ² · (1 − e^{−dT}) / (1 − g·e^{−dT})
        cx D(0.0, 0.0);
        cx denom_D = 1.0 - g * edT;
        if (std::abs(denom_D) > 1e-30 && sig2 > 1e-30)
            D = bmd / sig2 * (1.0 - edT) / denom_D;

        // C = κθ/σ² · ((β−d)T − 2·ln((1 − g·e^{−dT})/(1−g)))
        cx C(0.0, 0.0);
        if (sig2 > 1e-30) {
            cx log_arg = denom_D;
            cx log_arg0 = 1.0 - g;
            if (std::abs(log_arg) > 1e-30 && std::abs(log_arg0) > 1e-30) {
                C = kappa * theta / sig2 * (
                    bmd * T - 2.0 * std::log(log_arg / log_arg0)
                );
            }
        }

        // φ = exp(C + D·v₀)   [r=0 for normalised pricing]
        cx exponent = C + D * v0;

        // Clamp real part to prevent overflow
        double re = std::clamp(exponent.real(), -500.0, 20.0);
        phi_out[i] = std::exp(cx(re, exponent.imag()));
    }
}

/* ═══════════════════════════════════════════════════════════════
 *  3b. Heston CF with analytic parameter derivatives
 *
 *  Since φ = exp(C + D·v₀), we have:
 *    ∂φ/∂θᵢ = (∂C/∂θᵢ + ∂D/∂θᵢ · v₀) · φ
 *
 *  Simple cases:
 *    ∂φ/∂v₀  = D · φ
 *    ∂φ/∂θ   = (C/θ) · φ   [C is linear in θ]
 *
 *  For κ, σ, ρ: chain rule through d, g, bmd → D, C.
 *  All derivatives are exact (no finite differences).
 * ═══════════════════════════════════════════════════════════════ */

static void heston_cf_with_derivatives(
    const cx* u_arr, int Nu, double T,
    double v0, double kappa, double theta, double sigma, double rho,
    cx* phi_out,
    cx* dphi_dv0,    // [Nu]
    cx* dphi_dkappa, // [Nu]
    cx* dphi_dtheta, // [Nu]
    cx* dphi_dsigma, // [Nu]
    cx* dphi_drho)   // [Nu]
{
    double sig2 = sigma * sigma;

    for (int i = 0; i < Nu; ++i) {
        cx u = u_arr[i];

        // ── Forward pass (same as heston_cf) ─────────────────
        cx a = -0.5 * u * (u + I);
        cx beta = kappa - rho * sigma * I * u;

        cx disc = beta * beta - 2.0 * sig2 * a;
        cx d = std::sqrt(disc);
        if (d.real() < 0.0) d = -d;

        cx bmd = beta - d;
        cx bpd = beta + d;
        cx g(0.0, 0.0);
        if (std::abs(bpd) > 1e-30)
            g = bmd / bpd;

        cx edT = std::exp(-d * T);
        cx denom_D = 1.0 - g * edT;

        cx D_val(0.0, 0.0);
        if (std::abs(denom_D) > 1e-30 && sig2 > 1e-30)
            D_val = bmd / sig2 * (1.0 - edT) / denom_D;

        cx C_val(0.0, 0.0);
        if (sig2 > 1e-30) {
            cx log_arg = denom_D;
            cx log_arg0 = 1.0 - g;
            if (std::abs(log_arg) > 1e-30 && std::abs(log_arg0) > 1e-30)
                C_val = kappa * theta / sig2 * (
                    bmd * T - 2.0 * std::log(log_arg / log_arg0));
        }

        cx exponent = C_val + D_val * v0;
        double re = std::clamp(exponent.real(), -500.0, 20.0);
        cx phi = std::exp(cx(re, exponent.imag()));
        phi_out[i] = phi;

        // ── ∂φ/∂v₀ = D · φ ──────────────────────────────────
        dphi_dv0[i] = D_val * phi;

        // ── ∂φ/∂θ = (C/θ) · φ  [C ∝ θ] ─────────────────────
        if (std::abs(theta) > 1e-30)
            dphi_dtheta[i] = (C_val / theta) * phi;
        else
            dphi_dtheta[i] = cx(0.0, 0.0);

        // ── Helper: compute (dD, dC) given ∂β/∂x and ∂(σ²)/∂x ──
        // This lambda captures the forward-pass intermediates.
        auto compute_dD_dC = [&](cx dbeta_dx, cx dsig2_dx,
                                  cx& dD_out, cx& dC_out,
                                  bool has_explicit_kappa = false) {
            // ∂d/∂x via implicit diff: d² = β² − 2σ²a
            // 2d·dd = 2β·dβ − 2a·d(σ²)
            cx dd_dx(0.0, 0.0);
            if (std::abs(d) > 1e-30)
                dd_dx = (beta * dbeta_dx - a * dsig2_dx) / d;

            cx dbmd_dx = dbeta_dx - dd_dx;
            cx dbpd_dx = dbeta_dx + dd_dx;

            // ∂g/∂x = (dbmd·bpd − bmd·dbpd) / bpd²
            cx dg_dx(0.0, 0.0);
            if (std::abs(bpd) > 1e-30)
                dg_dx = (dbmd_dx * bpd - bmd * dbpd_dx) / (bpd * bpd);

            // ∂(edT)/∂x = −T·dd_dx · edT
            cx dedT_dx = -T * dd_dx * edT;

            // D = N/M where N = bmd*(1−edT), M = σ²·denom_D
            cx N_val = bmd * (1.0 - edT);
            cx M_val = sig2 * denom_D;

            cx dN_dx = dbmd_dx * (1.0 - edT) + bmd * (-dedT_dx);
            cx ddenom_D_dx = -dg_dx * edT - g * dedT_dx;
            cx dM_dx = dsig2_dx * denom_D + sig2 * ddenom_D_dx;

            dD_out = cx(0.0, 0.0);
            if (std::abs(M_val) > 1e-30)
                dD_out = (dN_dx * M_val - N_val * dM_dx) / (M_val * M_val);

            // C = (κθ/σ²) · f  where f = bmd·T − 2·ln(denom_D/(1−g))
            cx f_val(0.0, 0.0);
            if (std::abs(denom_D) > 1e-30 && std::abs(1.0 - g) > 1e-30)
                f_val = bmd * T - 2.0 * std::log(denom_D / (1.0 - g));

            // ∂f/∂x
            cx d_one_minus_g_dx = -dg_dx;
            cx df_dx = dbmd_dx * T;
            if (std::abs(denom_D) > 1e-30)
                df_dx -= 2.0 * ddenom_D_dx / denom_D;
            if (std::abs(1.0 - g) > 1e-30)
                df_dx += 2.0 * d_one_minus_g_dx / (1.0 - g);

            // ∂C/∂x = κθ · (−d(σ²)/σ⁴ · f + df/σ²)
            dC_out = cx(0.0, 0.0);
            if (sig2 > 1e-30) {
                dC_out = kappa * theta * (
                    -dsig2_dx / (sig2 * sig2) * f_val + df_dx / sig2);
            }

            // If differentiating w.r.t. κ, add explicit C/κ term
            if (has_explicit_kappa && std::abs(kappa) > 1e-30)
                dC_out += C_val / kappa;
        };

        // ── ∂φ/∂κ: ∂β/∂κ = 1, ∂(σ²)/∂κ = 0, plus C/κ explicit ──
        {
            cx dD_dk, dC_dk;
            compute_dD_dC(cx(1.0, 0.0), cx(0.0, 0.0), dD_dk, dC_dk, true);
            dphi_dkappa[i] = (dC_dk + dD_dk * v0) * phi;
        }

        // ── ∂φ/∂σ: ∂β/∂σ = −ρiu, ∂(σ²)/∂σ = 2σ ─────────────
        {
            cx dbeta_ds = -rho * I * u;
            cx dsig2_ds(2.0 * sigma, 0.0);
            cx dD_ds, dC_ds;
            compute_dD_dC(dbeta_ds, dsig2_ds, dD_ds, dC_ds);
            dphi_dsigma[i] = (dC_ds + dD_ds * v0) * phi;
        }

        // ── ∂φ/∂ρ: ∂β/∂ρ = −σiu, ∂(σ²)/∂ρ = 0 ──────────────
        {
            cx dbeta_dr = -sigma * I * u;
            cx dD_dr, dC_dr;
            compute_dD_dC(dbeta_dr, cx(0.0, 0.0), dD_dr, dC_dr);
            dphi_drho[i] = (dC_dr + dD_dr * v0) * phi;
        }
    }
}

/* ═══════════════════════════════════════════════════════════════
 *  4. Surface data + workspace
 * ═══════════════════════════════════════════════════════════════ */

struct SurfaceData {
    std::vector<double> maturities;
    std::vector<std::vector<double>> k_per_mat;
    std::vector<std::vector<double>> iv_per_mat;
    std::vector<std::vector<double>> price_per_mat;
    std::vector<std::vector<double>> ivega_per_mat;
    std::vector<std::vector<double>> weight_per_mat;
    std::vector<double> iv_atm;
};

static SurfaceData build_surface(const HOptionData* options, int n) {
    SurfaceData S;

    std::vector<double> all_T(n);
    for (int i = 0; i < n; ++i) all_T[i] = options[i].maturity;
    std::sort(all_T.begin(), all_T.end());
    all_T.erase(std::unique(all_T.begin(), all_T.end(),
        [](double a, double b){ return std::abs(a - b) < 1e-12; }), all_T.end());
    S.maturities = all_T;
    int M = (int)S.maturities.size();

    S.k_per_mat.resize(M);
    S.iv_per_mat.resize(M);
    S.price_per_mat.resize(M);
    S.ivega_per_mat.resize(M);
    S.weight_per_mat.resize(M);
    S.iv_atm.resize(M, 0.5);

    for (int m = 0; m < M; ++m) {
        double T = S.maturities[m];
        struct OptTuple { double k, iv, price, ivega, w; };
        std::vector<OptTuple> tuples;
        for (int i = 0; i < n; ++i) {
            if (std::abs(options[i].maturity - T) < 1e-12) {
                tuples.push_back({options[i].log_moneyness,
                                  options[i].market_iv,
                                  options[i].market_price,
                                  options[i].inv_vega,
                                  options[i].weight});
            }
        }
        std::sort(tuples.begin(), tuples.end(),
                  [](const OptTuple& a, const OptTuple& b){ return a.k < b.k; });
        size_t J = tuples.size();
        S.k_per_mat[m].resize(J);
        S.iv_per_mat[m].resize(J);
        S.price_per_mat[m].resize(J);
        S.ivega_per_mat[m].resize(J);
        S.weight_per_mat[m].resize(J);
        for (size_t j = 0; j < J; ++j) {
            S.k_per_mat[m][j]      = tuples[j].k;
            S.iv_per_mat[m][j]     = tuples[j].iv;
            S.price_per_mat[m][j]  = tuples[j].price;
            S.ivega_per_mat[m][j]  = tuples[j].ivega;
            S.weight_per_mat[m][j] = tuples[j].w;
        }
        double min_abs_k = 1e30;
        for (size_t j = 0; j < J; ++j) {
            if (std::abs(tuples[j].k) < min_abs_k) {
                min_abs_k = std::abs(tuples[j].k);
                S.iv_atm[m] = tuples[j].iv;
            }
        }
    }
    return S;
}

/* ── Calibration workspace — zero-allocation objective ──────── */

struct CalibWorkspace {
    struct MatCache {
        double T;
        int J, Ncos;
        std::vector<double> cos_phase;   // [J × Ncos]
        std::vector<double> sin_phase;   // [J × Ncos]
        std::vector<double> Vk;          // [Ncos] (first halved)
        std::vector<double> K;           // [J] = exp(k)
        std::vector<double> market_iv;   // [J]
        std::vector<double> target_iv;   // [J]
        std::vector<double> market_price;// [J]
        std::vector<double> inv_vega;    // [J]
        std::vector<double> weights;     // [J]
        std::vector<cx> u_cx;            // [Ncos] complex u values
    };

    int M, max_Ncos, max_J;
    std::vector<MatCache> mc;

    // Per-thread scratch
    struct PerThread {
        std::vector<cx> phi;
        std::vector<double> prices, iv_buf;
    };
    int n_threads;
    std::vector<PerThread> thr;
};

static CalibWorkspace build_workspace(
    const SurfaceData& surf,
    const std::vector<COSGrid>& grids)
{
    CalibWorkspace ws;
    int M = (int)surf.maturities.size();
    ws.M = M;
    ws.max_Ncos = 0;
    ws.max_J = 0;

    ws.mc.resize(M);
    for (int m = 0; m < M; ++m) {
        auto& mc = ws.mc[m];
        const auto& g = grids[m];
        mc.T = surf.maturities[m];
        mc.J = (int)surf.k_per_mat[m].size();
        mc.Ncos = g.Ncos;
        ws.max_Ncos = std::max(ws.max_Ncos, mc.Ncos);
        ws.max_J = std::max(ws.max_J, mc.J);

        mc.K.resize(mc.J);
        mc.market_iv.resize(mc.J);
        mc.target_iv.resize(mc.J);
        mc.market_price.resize(mc.J);
        mc.inv_vega.resize(mc.J);
        mc.weights.resize(mc.J);
        for (int j = 0; j < mc.J; ++j) {
            mc.K[j] = std::exp(surf.k_per_mat[m][j]);
            mc.market_iv[j] = surf.iv_per_mat[m][j];
            mc.target_iv[j] = surf.iv_per_mat[m][j];
            mc.market_price[j] = surf.price_per_mat[m][j];
            mc.inv_vega[j]     = surf.ivega_per_mat[m][j];
            mc.weights[j]      = surf.weight_per_mat[m][j];
        }

        // Payoff coefficients (first element halved for prime sum)
        mc.Vk.resize(mc.Ncos);
        for (int k = 0; k < mc.Ncos; ++k)
            mc.Vk[k] = g.Vk[k];
        mc.Vk[0] *= 0.5;

        // Pre-compute COS phase matrices
        mc.cos_phase.resize(mc.J * mc.Ncos);
        mc.sin_phase.resize(mc.J * mc.Ncos);
        for (int j = 0; j < mc.J; ++j) {
            double x = -surf.k_per_mat[m][j];  // x = log(S/K) = -k
            for (int k = 0; k < mc.Ncos; ++k) {
                double phase = g.u[k] * (x - g.a);
                mc.cos_phase[j * mc.Ncos + k] = std::cos(phase);
                mc.sin_phase[j * mc.Ncos + k] = std::sin(phase);
            }
        }

        // Complex u values for CF
        mc.u_cx.resize(mc.Ncos);
        for (int k = 0; k < mc.Ncos; ++k)
            mc.u_cx[k] = cx(g.u[k], 0.0);
    }

    // Per-thread scratch
#ifdef _OPENMP
    ws.n_threads = omp_get_max_threads();
#else
    ws.n_threads = 1;
#endif
    ws.thr.resize(ws.n_threads);
    for (auto& t : ws.thr) {
        t.phi.resize(ws.max_Ncos);
        t.prices.resize(ws.max_J);
        t.iv_buf.resize(ws.max_J);
    }

    return ws;
}

/* ═══════════════════════════════════════════════════════════════
 *  5. Fast objective — zero allocation, pre-computed COS phases
 *
 *  The Heston CF is closed-form (no quadrature), so this is
 *  significantly faster per-evaluation than rough Heston.
 * ═══════════════════════════════════════════════════════════════ */

static double compute_objective_fast(
    const HParams& params,
    CalibWorkspace& ws,
    bool maturity_weighted,
    int price_space = 0)
{
    int M = ws.M;
    double total_loss = 0.0;
    double n_total = 0.0;
    int n_mats_ok = 0;

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) reduction(+:total_loss, n_total, n_mats_ok)
#endif
    for (int m = 0; m < M; ++m) {
        const auto& mc = ws.mc[m];
        if (mc.J == 0) continue;

#ifdef _OPENMP
        auto& t = ws.thr[omp_get_thread_num()];
#else
        auto& t = ws.thr[0];
#endif

        // Compute Heston CF for all u_k at this maturity
        heston_cf(mc.u_cx.data(), mc.Ncos, mc.T,
                  params.v0, params.kappa, params.theta, params.sigma, params.rho,
                  t.phi.data());

        // COS pricing with pre-computed phase matrices (no trig calls)
        for (int j = 0; j < mc.J; ++j) {
            double sum = 0.0;
            const double* cp = mc.cos_phase.data() + j * mc.Ncos;
            const double* sp = mc.sin_phase.data() + j * mc.Ncos;
            for (int k = 0; k < mc.Ncos; ++k) {
                sum += (t.phi[k].real() * cp[k]
                      - t.phi[k].imag() * sp[k]) * mc.Vk[k];
            }
            t.prices[j] = sum * mc.K[j];
        }

        // Compute loss (IV-space or price-space)
        double sse = 0.0;
        double w_sum = 0.0;
        int n_valid = 0;

        if (price_space == 1) {
            // Vega-weighted price-space loss (≈ IV error)
            for (int j = 0; j < mc.J; ++j) {
                double p_model = t.prices[j];
                if (std::isfinite(p_model) && mc.inv_vega[j] > 0.0) {
                    double diff = (p_model - mc.market_price[j]) * mc.inv_vega[j];
                    double w_j = mc.weights[j];
                    sse += w_j * diff * diff;
                    w_sum += w_j;
                    ++n_valid;
                }
            }
        } else if (price_space == 2) {
            // Raw price-space loss
            for (int j = 0; j < mc.J; ++j) {
                double p_model = t.prices[j];
                if (std::isfinite(p_model)) {
                    double diff = p_model - mc.market_price[j];
                    double w_j = mc.weights[j];
                    sse += w_j * diff * diff;
                    w_sum += w_j;
                    ++n_valid;
                }
            }
        } else if (price_space == 3) {
            // Relative price error
            for (int j = 0; j < mc.J; ++j) {
                double p_model = t.prices[j];
                if (std::isfinite(p_model) && mc.market_price[j] > 1e-30) {
                    double diff = (p_model - mc.market_price[j]) / mc.market_price[j];
                    double w_j = mc.weights[j];
                    sse += w_j * diff * diff;
                    w_sum += w_j;
                    ++n_valid;
                }
            }
        } else {
            // IV-space: Newton IV seeded with market IV
            implied_vol_newton(t.prices.data(), mc.K.data(), mc.J, mc.T,
                               mc.market_iv.data(), t.iv_buf.data(), 8);
            for (int j = 0; j < mc.J; ++j) {
                if (std::isfinite(t.iv_buf[j])) {
                    double diff = t.iv_buf[j] - mc.target_iv[j];
                    double w_j = mc.weights[j];
                    sse += w_j * diff * diff;
                    w_sum += w_j;
                    ++n_valid;
                }
            }
        }

        if (n_valid > 0) n_mats_ok += 1;

        if (maturity_weighted) {
            if (n_valid > 0) {
                double denom = (w_sum > 1e-30) ? w_sum : (double)n_valid;
                total_loss += sse / denom;
                n_total += 1.0;
            }
        } else {
            total_loss += sse;
            n_total += w_sum;
        }
    }

    if (n_total <= 0.0) return 1e30;
    double mse = total_loss / n_total;
    double rmse = std::sqrt(std::max(mse, 0.0));
    if (n_mats_ok < M) rmse += 1.0 * (M - n_mats_ok);
    return rmse * rmse;
}

/* ═══════════════════════════════════════════════════════════════
 *  6. Differential Evolution (DE/best/1/bin)
 *     Mirrors rough_heston_calibrator implementation exactly.
 * ═══════════════════════════════════════════════════════════════ */

struct DEResult {
    std::vector<double> x;
    double fval;
    int n_evals;
};

static DEResult differential_evolution(
    std::function<double(const double*)> objective,
    const std::vector<std::pair<double,double>>& bounds,
    int maxiter, int popsize_factor,
    double F, double CR, double tol, unsigned int seed)
{
    int D = (int)bounds.size();
    int NP = popsize_factor * D;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::uniform_int_distribution<int> rand_idx(0, NP - 1);
    std::uniform_int_distribution<int> rand_dim(0, D - 1);

    double F_lo = std::max(F - 0.3, 0.2);
    double F_hi = std::min(F + 0.7, 1.5);  // Wide dithering to match scipy (0.5, 1.5)

    std::vector<std::vector<double>> pop(NP, std::vector<double>(D));
    std::vector<double> fitness(NP);

    // Latin Hypercube initialization (matching scipy init='latinhypercube')
    for (int d = 0; d < D; ++d) {
        std::vector<int> perm(NP);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int i = 0; i < NP; ++i) {
            double u = (perm[i] + unif(rng)) / NP;
            pop[i][d] = bounds[d].first + u * (bounds[d].second - bounds[d].first);
        }
    }
    for (int i = 0; i < NP; ++i)
        fitness[i] = objective(pop[i].data());

    int n_evals = NP;
    int best_idx = (int)(std::min_element(fitness.begin(), fitness.end()) - fitness.begin());

    std::vector<double> trial(D);

    for (int gen = 0; gen < maxiter; ++gen) {
        // Convergence check
        double f_mean = 0.0;
        for (int i = 0; i < NP; ++i) f_mean += fitness[i];
        f_mean /= NP;
        double var = 0.0;
        for (int i = 0; i < NP; ++i) {
            double d = fitness[i] - f_mean;
            var += d * d;
        }
        double stddev = std::sqrt(var / NP);
        double convergence = stddev / (std::abs(f_mean) + 1e-30);
        if (convergence < tol && gen > 5) break;

        for (int i = 0; i < NP; ++i) {
            // Per-individual dithering (matching scipy behavior)
            double F_i = F_lo + unif(rng) * (F_hi - F_lo);

            int r1, r2;
            do { r1 = rand_idx(rng); } while (r1 == i);
            do { r2 = rand_idx(rng); } while (r2 == i || r2 == r1);

            int j_rand = rand_dim(rng);
            for (int d = 0; d < D; ++d) {
                if (unif(rng) < CR || d == j_rand) {
                    trial[d] = pop[best_idx][d] + F_i * (pop[r1][d] - pop[r2][d]);
                    trial[d] = std::clamp(trial[d], bounds[d].first, bounds[d].second);
                } else {
                    trial[d] = pop[i][d];
                }
            }

            double f_trial = objective(trial.data());
            ++n_evals;

            if (f_trial <= fitness[i]) {
                pop[i] = trial;
                fitness[i] = f_trial;
                if (f_trial < fitness[best_idx])
                    best_idx = i;
            }
        }
    }

    DEResult res;
    res.x = pop[best_idx];
    res.fval = fitness[best_idx];
    res.n_evals = n_evals;
    return res;
}

/* ═══════════════════════════════════════════════════════════════
 *  7. Nelder-Mead simplex (bounded via clamping)
 * ═══════════════════════════════════════════════════════════════ */

static void clamp_to_bounds(double* x, int D,
                            const std::vector<std::pair<double,double>>& bounds) {
    for (int d = 0; d < D; ++d)
        x[d] = std::clamp(x[d], bounds[d].first, bounds[d].second);
}

struct NMResult {
    std::vector<double> x;
    double fval;
    int n_evals;
};

static NMResult nelder_mead(
    std::function<double(const double*)> objective,
    const double* x0, int D,
    const std::vector<std::pair<double,double>>& bounds,
    int maxiter, double tol)
{
    int N = D + 1;
    std::vector<std::vector<double>> simplex(N, std::vector<double>(x0, x0 + D));
    std::vector<double> fvals(N);

    for (int d = 0; d < D; ++d) {
        double delta = std::max(std::abs(x0[d]) * 0.05, 1e-4);
        simplex[d + 1][d] += delta;
        clamp_to_bounds(simplex[d + 1].data(), D, bounds);
    }

    int n_evals = 0;
    for (int i = 0; i < N; ++i) {
        fvals[i] = objective(simplex[i].data());
        ++n_evals;
    }

    const double alpha = 1.0, gamma = 2.0, rho_nm = 0.5, sigma_nm = 0.5;
    std::vector<double> centroid(D), xr(D), xe(D), xc(D);

    for (int iter = 0; iter < maxiter; ++iter) {
        std::vector<int> idx(N);
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            return fvals[a] < fvals[b];
        });

        double spread = fvals[idx[N - 1]] - fvals[idx[0]];
        if (spread < tol) break;

        std::fill(centroid.begin(), centroid.end(), 0.0);
        for (int i = 0; i < N - 1; ++i)
            for (int d = 0; d < D; ++d)
                centroid[d] += simplex[idx[i]][d];
        for (int d = 0; d < D; ++d)
            centroid[d] /= (N - 1);

        int worst = idx[N - 1];

        // Reflection
        for (int d = 0; d < D; ++d)
            xr[d] = centroid[d] + alpha * (centroid[d] - simplex[worst][d]);
        clamp_to_bounds(xr.data(), D, bounds);
        double fr = objective(xr.data()); ++n_evals;

        if (fr < fvals[idx[0]]) {
            for (int d = 0; d < D; ++d)
                xe[d] = centroid[d] + gamma * (xr[d] - centroid[d]);
            clamp_to_bounds(xe.data(), D, bounds);
            double fe = objective(xe.data()); ++n_evals;
            if (fe < fr) {
                simplex[worst] = xe; fvals[worst] = fe;
            } else {
                simplex[worst] = xr; fvals[worst] = fr;
            }
        } else if (fr < fvals[idx[N - 2]]) {
            simplex[worst] = xr; fvals[worst] = fr;
        } else {
            for (int d = 0; d < D; ++d)
                xc[d] = centroid[d] + rho_nm * (simplex[worst][d] - centroid[d]);
            clamp_to_bounds(xc.data(), D, bounds);
            double fc = objective(xc.data()); ++n_evals;
            if (fc < fvals[worst]) {
                simplex[worst] = xc; fvals[worst] = fc;
            } else {
                for (int i = 1; i < N; ++i) {
                    for (int d = 0; d < D; ++d)
                        simplex[idx[i]][d] = simplex[idx[0]][d]
                            + sigma_nm * (simplex[idx[i]][d] - simplex[idx[0]][d]);
                    clamp_to_bounds(simplex[idx[i]].data(), D, bounds);
                    fvals[idx[i]] = objective(simplex[idx[i]].data()); ++n_evals;
                }
            }
        }
    }

    int best = (int)(std::min_element(fvals.begin(), fvals.end()) - fvals.begin());
    NMResult res;
    res.x = simplex[best];
    res.fval = fvals[best];
    res.n_evals = n_evals;
    return res;
}

/* ═══════════════════════════════════════════════════════════════
 *  7b. Levenberg-Marquardt polish (numerical Jacobian, bounded)
 * ═══════════════════════════════════════════════════════════════ */

static int count_total_options(const CalibWorkspace& ws) {
    int n = 0;
    for (int m = 0; m < ws.M; ++m)
        n += ws.mc[m].J;
    return n;
}

static int compute_residuals_flat(
    const double* x,
    CalibWorkspace& ws,
    bool maturity_weighted,
    int price_space,
    double* residuals)
{
    HParams params;
    params.v0    = x[0]; params.kappa = x[1]; params.theta = x[2];
    params.sigma = x[3]; params.rho   = x[4];

    int M = ws.M;
    int r_idx = 0;

    for (int m = 0; m < M; ++m) {
        const auto& mc = ws.mc[m];
        if (mc.J == 0) continue;
        auto& t = ws.thr[0];

        heston_cf(mc.u_cx.data(), mc.Ncos, mc.T,
                  params.v0, params.kappa, params.theta, params.sigma, params.rho,
                  t.phi.data());

        for (int j = 0; j < mc.J; ++j) {
            double sum = 0.0;
            const double* cp = mc.cos_phase.data() + j * mc.Ncos;
            const double* sp = mc.sin_phase.data() + j * mc.Ncos;
            for (int k = 0; k < mc.Ncos; ++k)
                sum += (t.phi[k].real() * cp[k]
                      - t.phi[k].imag() * sp[k]) * mc.Vk[k];
            t.prices[j] = sum * mc.K[j];
        }

        if (price_space == 0) {
            implied_vol_newton(t.prices.data(), mc.K.data(), mc.J, mc.T,
                               mc.market_iv.data(), t.iv_buf.data(), 8);
        }

        double w_valid = 0.0;
        int n_valid = 0;
        for (int j = 0; j < mc.J; ++j) {
            bool ok = false;
            if (price_space == 0)      ok = std::isfinite(t.iv_buf[j]);
            else if (price_space == 1) ok = std::isfinite(t.prices[j]) && mc.inv_vega[j] > 0.0;
            else                       ok = std::isfinite(t.prices[j]) && mc.market_price[j] > 1e-30;
            if (ok) { w_valid += mc.weights[j]; ++n_valid; }
        }

        double denom = (w_valid > 1e-30) ? w_valid : std::max((double)n_valid, 1.0);
        double scale = maturity_weighted ? 1.0 / std::sqrt(denom * (double)M) : 1.0;

        for (int j = 0; j < mc.J; ++j) {
            double diff = 0.0;
            bool ok = false;

            if (price_space == 0) {
                ok = std::isfinite(t.iv_buf[j]);
                if (ok) diff = t.iv_buf[j] - mc.target_iv[j];
            } else if (price_space == 3) {
                ok = std::isfinite(t.prices[j]) && mc.market_price[j] > 1e-30;
                if (ok) diff = (t.prices[j] - mc.market_price[j]) / mc.market_price[j];
            } else if (price_space == 1) {
                ok = std::isfinite(t.prices[j]) && mc.inv_vega[j] > 0.0;
                if (ok) diff = (t.prices[j] - mc.market_price[j]) * mc.inv_vega[j];
            } else {
                ok = std::isfinite(t.prices[j]);
                if (ok) diff = t.prices[j] - mc.market_price[j];
            }

            residuals[r_idx++] = ok ? std::sqrt(mc.weights[j]) * scale * diff : 0.0;
        }
    }
    return r_idx;
}

static bool cholesky_solve(const double* A, const double* b, int D, double* x) {
    double L[64] = {};
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i * D + j];
            for (int k = 0; k < j; ++k) s -= L[i * D + k] * L[j * D + k];
            if (i == j) {
                if (s <= 1e-30) return false;
                L[i * D + j] = std::sqrt(s);
            } else {
                L[i * D + j] = s / L[j * D + j];
            }
        }
    }
    double y[8];
    for (int i = 0; i < D; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i * D + k] * y[k];
        y[i] = s / L[i * D + i];
    }
    for (int i = D - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < D; ++k) s -= L[k * D + i] * x[k];
        x[i] = s / L[i * D + i];
    }
    return true;
}

struct LMResult {
    std::vector<double> x;
    double fval;
    int n_evals;
};

static LMResult levenberg_marquardt_polish(
    CalibWorkspace& ws,
    bool maturity_weighted,
    int price_space,
    const double* x0, int D,
    const std::vector<std::pair<double,double>>& bounds,
    int maxiter, double tol)
{
    int N = count_total_options(ws);

    std::vector<double> x(x0, x0 + D);
    std::vector<double> r(N, 0.0), r_trial(N, 0.0);
    std::vector<double> J(N * D, 0.0);
    double JTJ[64], JTr[8], step[8], A[64], neg_g[8];

    int n_evals = 0;

    compute_residuals_flat(x.data(), ws, maturity_weighted, price_space, r.data());
    ++n_evals;

    double cost = 0.0;
    for (int i = 0; i < N; ++i) cost += r[i] * r[i];

    double lambda = -1.0;
    double nu = 2.0;

    for (int iter = 0; iter < maxiter; ++iter) {
        const double eps_rel = 1e-7, eps_abs = 1e-10;

        for (int p = 0; p < D; ++p) {
            double h = std::max(std::abs(x[p]) * eps_rel, eps_abs);
            double x_fwd = std::min(x[p] + h, bounds[p].second);
            double h_act = x_fwd - x[p];

            double saved = x[p];
            if (std::abs(h_act) < eps_abs) {
                double x_bwd = std::max(x[p] - h, bounds[p].first);
                h_act = x[p] - x_bwd;
                if (std::abs(h_act) < eps_abs) {
                    for (int i = 0; i < N; ++i) J[i * D + p] = 0.0;
                    continue;
                }
                x[p] = x_bwd;
                compute_residuals_flat(x.data(), ws, maturity_weighted, price_space, r_trial.data());
                ++n_evals;
                double inv_h = 1.0 / h_act;
                for (int i = 0; i < N; ++i)
                    J[i * D + p] = (r[i] - r_trial[i]) * inv_h;
            } else {
                x[p] = x_fwd;
                compute_residuals_flat(x.data(), ws, maturity_weighted, price_space, r_trial.data());
                ++n_evals;
                double inv_h = 1.0 / h_act;
                for (int i = 0; i < N; ++i)
                    J[i * D + p] = (r_trial[i] - r[i]) * inv_h;
            }
            x[p] = saved;
        }

        for (int p = 0; p < D; ++p) {
            for (int q = p; q < D; ++q) {
                double s = 0.0;
                for (int i = 0; i < N; ++i)
                    s += J[i * D + p] * J[i * D + q];
                JTJ[p * D + q] = s;
                JTJ[q * D + p] = s;
            }
            double s = 0.0;
            for (int i = 0; i < N; ++i) s += J[i * D + p] * r[i];
            JTr[p] = s;
        }

        if (lambda < 0.0) {
            double diag_max = 0.0;
            for (int p = 0; p < D; ++p)
                diag_max = std::max(diag_max, JTJ[p * D + p]);
            lambda = 1e-3 * std::max(diag_max, 1e-10);
            nu = 2.0;
        }

        double g_inf = 0.0;
        for (int p = 0; p < D; ++p) g_inf = std::max(g_inf, std::abs(JTr[p]));
        if (g_inf < tol) break;

        for (int i = 0; i < D * D; ++i) A[i] = JTJ[i];
        for (int p = 0; p < D; ++p)
            A[p * D + p] += lambda * std::max(JTJ[p * D + p], 1e-10);

        for (int p = 0; p < D; ++p) neg_g[p] = -JTr[p];

        if (!cholesky_solve(A, neg_g, D, step)) {
            lambda *= 10.0;
            continue;
        }

        std::vector<double> x_trial(D);
        for (int p = 0; p < D; ++p)
            x_trial[p] = std::clamp(x[p] + step[p], bounds[p].first, bounds[p].second);

        compute_residuals_flat(x_trial.data(), ws, maturity_weighted, price_space, r_trial.data());
        ++n_evals;

        double cost_trial = 0.0;
        for (int i = 0; i < N; ++i) cost_trial += r_trial[i] * r_trial[i];

        double actual = cost - cost_trial;

        double pred = 0.0;
        for (int p = 0; p < D; ++p) pred -= 2.0 * JTr[p] * step[p];
        for (int p = 0; p < D; ++p)
            for (int q = 0; q < D; ++q)
                pred -= step[p] * JTJ[p * D + q] * step[q];
        pred = std::max(pred, 1e-30);

        double rho = actual / pred;

        if (rho > 1e-4 && actual > 0) {
            x = x_trial;
            std::copy(r_trial.begin(), r_trial.end(), r.begin());
            cost = cost_trial;
            lambda *= std::max(1.0 / 3.0, 1.0 - std::pow(2.0 * rho - 1.0, 3));
            nu = 2.0;
        } else {
            lambda *= nu;
            nu *= 2.0;
        }

        double snorm = 0.0, xnorm = 0.0;
        for (int p = 0; p < D; ++p) {
            snorm += step[p] * step[p];
            xnorm += x[p] * x[p];
        }
        if (std::sqrt(snorm) < tol * (std::sqrt(xnorm) + tol)) break;
        if (actual > 0 && actual < tol * tol * cost) break;
    }

    LMResult res;
    res.x = x;
    res.fval = cost;
    res.n_evals = n_evals;
    return res;
}

/* ═══════════════════════════════════════════════════════════════
 *  7c. Analytic Jacobian: residuals + ∂residual/∂θ in one pass
 *
 *  For IV-space calibration:
 *    residual_j  = IV_model_j − IV_market_j
 *    J_jp        = ∂IV_j/∂θ_p = (∂Price_j/∂θ_p) / vega_BS(IV_model_j)
 *
 *  The key: ∂Price_j/∂θ_p = K_j · Re[Σ_k (∂φ_k/∂θ_p) · e^{iu_k(x_j−a)} · V_k]
 *  Same COS sum but with ∂φ/∂θ replacing φ.
 * ═══════════════════════════════════════════════════════════════ */

static int compute_residuals_and_jacobian_analytic(
    const double* x,
    CalibWorkspace& ws,
    bool maturity_weighted,
    int price_space,
    double* residuals,
    double* jacobian)  // [N × 5], row-major: jacobian[i*5 + p]
{
    const int D = 5;
    HParams params;
    params.v0    = x[0]; params.kappa = x[1]; params.theta = x[2];
    params.sigma = x[3]; params.rho   = x[4];

    int M = ws.M;
    int r_idx = 0;

    for (int m = 0; m < M; ++m) {
        const auto& mc = ws.mc[m];
        if (mc.J == 0) continue;
        auto& t = ws.thr[0];

        // Compute CF AND derivatives for all u_k at this maturity
        int Ncos = mc.Ncos;
        std::vector<cx> dphi_dv0(Ncos), dphi_dkappa(Ncos),
                         dphi_dtheta(Ncos), dphi_dsigma(Ncos), dphi_drho(Ncos);

        heston_cf_with_derivatives(
            mc.u_cx.data(), Ncos, mc.T,
            params.v0, params.kappa, params.theta, params.sigma, params.rho,
            t.phi.data(),
            dphi_dv0.data(), dphi_dkappa.data(), dphi_dtheta.data(),
            dphi_dsigma.data(), dphi_drho.data());

        // Arrays of derivative CFs for indexing by parameter
        cx* dphi_arr[5] = {
            dphi_dv0.data(), dphi_dkappa.data(), dphi_dtheta.data(),
            dphi_dsigma.data(), dphi_drho.data()
        };

        // COS pricing + parameter sensitivities
        std::vector<double> dPrice(mc.J * D, 0.0);

        for (int j = 0; j < mc.J; ++j) {
            // Price
            double sum = 0.0;
            const double* cp = mc.cos_phase.data() + j * Ncos;
            const double* sp = mc.sin_phase.data() + j * Ncos;
            for (int k = 0; k < Ncos; ++k)
                sum += (t.phi[k].real() * cp[k]
                      - t.phi[k].imag() * sp[k]) * mc.Vk[k];
            t.prices[j] = sum * mc.K[j];

            // ∂Price/∂θ_p = K_j · Re[Σ_k (∂φ_k/∂θ_p)(cos_phase + i·sin_phase) V_k]
            for (int p = 0; p < D; ++p) {
                double dp_sum = 0.0;
                for (int k = 0; k < Ncos; ++k) {
                    dp_sum += (dphi_arr[p][k].real() * cp[k]
                             - dphi_arr[p][k].imag() * sp[k]) * mc.Vk[k];
                }
                dPrice[j * D + p] = dp_sum * mc.K[j];
            }
        }

        // IV-space: Newton IV + BS vega for chain rule
        if (price_space == 0) {
            implied_vol_newton(t.prices.data(), mc.K.data(), mc.J, mc.T,
                               mc.market_iv.data(), t.iv_buf.data(), 8);
        }

        // Weighting
        double w_valid = 0.0;
        int n_valid = 0;
        for (int j = 0; j < mc.J; ++j) {
            bool ok = (price_space == 0) ? std::isfinite(t.iv_buf[j])
                                         : std::isfinite(t.prices[j]);
            if (ok) { w_valid += mc.weights[j]; ++n_valid; }
        }
        double denom = (w_valid > 1e-30) ? w_valid : std::max((double)n_valid, 1.0);
        double scale = maturity_weighted ? 1.0 / std::sqrt(denom * (double)M) : 1.0;

        double sqrtT = std::sqrt(mc.T);

        for (int j = 0; j < mc.J; ++j) {
            double w_sqrt = std::sqrt(mc.weights[j]) * scale;

            if (price_space == 0) {
                // IV-space
                if (!std::isfinite(t.iv_buf[j])) {
                    residuals[r_idx] = 0.0;
                    for (int p = 0; p < D; ++p)
                        jacobian[r_idx * D + p] = 0.0;
                    r_idx++;
                    continue;
                }

                double diff = t.iv_buf[j] - mc.target_iv[j];
                residuals[r_idx] = w_sqrt * diff;

                // BS vega at model IV: vega = √T · φ(d₁) where φ = pdf of N(0,1)
                double model_iv = t.iv_buf[j];
                double d1 = (-std::log(mc.K[j]) + 0.5 * model_iv * model_iv * mc.T)
                            / (model_iv * sqrtT);
                double vega = sqrtT * INV_SQRT2PI * std::exp(-0.5 * d1 * d1);
                double inv_vega = (vega > 1e-30) ? 1.0 / vega : 0.0;

                // ∂IV/∂θ_p = (∂Price/∂θ_p) / vega_BS
                for (int p = 0; p < D; ++p)
                    jacobian[r_idx * D + p] = w_sqrt * dPrice[j * D + p] * inv_vega;

            } else if (price_space == 1) {
                // Vega-weighted price
                if (!std::isfinite(t.prices[j]) || mc.inv_vega[j] <= 0.0) {
                    residuals[r_idx] = 0.0;
                    for (int p = 0; p < D; ++p) jacobian[r_idx * D + p] = 0.0;
                    r_idx++;
                    continue;
                }
                double diff = (t.prices[j] - mc.market_price[j]) * mc.inv_vega[j];
                residuals[r_idx] = w_sqrt * diff;
                for (int p = 0; p < D; ++p)
                    jacobian[r_idx * D + p] = w_sqrt * dPrice[j * D + p] * mc.inv_vega[j];

            } else if (price_space == 3) {
                // Relative price
                if (!std::isfinite(t.prices[j]) || mc.market_price[j] < 1e-30) {
                    residuals[r_idx] = 0.0;
                    for (int p = 0; p < D; ++p) jacobian[r_idx * D + p] = 0.0;
                    r_idx++;
                    continue;
                }
                double diff = (t.prices[j] - mc.market_price[j]) / mc.market_price[j];
                residuals[r_idx] = w_sqrt * diff;
                double inv_mp = 1.0 / mc.market_price[j];
                for (int p = 0; p < D; ++p)
                    jacobian[r_idx * D + p] = w_sqrt * dPrice[j * D + p] * inv_mp;

            } else {
                // Raw price
                if (!std::isfinite(t.prices[j])) {
                    residuals[r_idx] = 0.0;
                    for (int p = 0; p < D; ++p) jacobian[r_idx * D + p] = 0.0;
                    r_idx++;
                    continue;
                }
                double diff = t.prices[j] - mc.market_price[j];
                residuals[r_idx] = w_sqrt * diff;
                for (int p = 0; p < D; ++p)
                    jacobian[r_idx * D + p] = w_sqrt * dPrice[j * D + p];
            }
            r_idx++;
        }
    }
    return r_idx;
}

/* ═══════════════════════════════════════════════════════════════
 *  7d. LM with analytic Jacobian (no finite-difference overhead)
 * ═══════════════════════════════════════════════════════════════ */

static LMResult levenberg_marquardt_analytic(
    CalibWorkspace& ws,
    bool maturity_weighted,
    int price_space,
    const double* x0, int D,
    const std::vector<std::pair<double,double>>& bounds,
    int maxiter, double tol)
{
    int N = count_total_options(ws);

    std::vector<double> x(x0, x0 + D);
    std::vector<double> r(N, 0.0), r_trial(N, 0.0);
    std::vector<double> J(N * D, 0.0), J_trial(N * D, 0.0);
    double JTJ[64], JTr[8], step[8], A[64], neg_g[8];

    int n_evals = 0;

    // Initial residuals + Jacobian
    compute_residuals_and_jacobian_analytic(
        x.data(), ws, maturity_weighted, price_space, r.data(), J.data());
    ++n_evals;

    double cost = 0.0;
    for (int i = 0; i < N; ++i) cost += r[i] * r[i];

    double lambda = -1.0;
    double nu = 2.0;

    for (int iter = 0; iter < maxiter; ++iter) {
        // J^T J and J^T r
        for (int p = 0; p < D; ++p) {
            for (int q = p; q < D; ++q) {
                double s = 0.0;
                for (int i = 0; i < N; ++i)
                    s += J[i * D + p] * J[i * D + q];
                JTJ[p * D + q] = s;
                JTJ[q * D + p] = s;
            }
            double s = 0.0;
            for (int i = 0; i < N; ++i) s += J[i * D + p] * r[i];
            JTr[p] = s;
        }

        // Initialize lambda
        if (lambda < 0.0) {
            double diag_max = 0.0;
            for (int p = 0; p < D; ++p)
                diag_max = std::max(diag_max, JTJ[p * D + p]);
            lambda = 1e-3 * std::max(diag_max, 1e-10);
            nu = 2.0;
        }

        // Gradient convergence check
        double g_inf = 0.0;
        for (int p = 0; p < D; ++p) g_inf = std::max(g_inf, std::abs(JTr[p]));
        if (g_inf < tol) break;

        // Solve (J^T J + λ diag) step = −J^T r
        for (int i = 0; i < D * D; ++i) A[i] = JTJ[i];
        for (int p = 0; p < D; ++p)
            A[p * D + p] += lambda * std::max(JTJ[p * D + p], 1e-10);

        for (int p = 0; p < D; ++p) neg_g[p] = -JTr[p];

        if (!cholesky_solve(A, neg_g, D, step)) {
            lambda *= 10.0;
            continue;
        }

        // Trial point
        std::vector<double> x_trial(D);
        for (int p = 0; p < D; ++p)
            x_trial[p] = std::clamp(x[p] + step[p], bounds[p].first, bounds[p].second);

        // Compute residuals AND new Jacobian at trial point
        compute_residuals_and_jacobian_analytic(
            x_trial.data(), ws, maturity_weighted, price_space,
            r_trial.data(), J_trial.data());
        ++n_evals;

        double cost_trial = 0.0;
        for (int i = 0; i < N; ++i) cost_trial += r_trial[i] * r_trial[i];

        double actual = cost - cost_trial;
        double pred = 0.0;
        for (int p = 0; p < D; ++p) pred -= 2.0 * JTr[p] * step[p];
        for (int p = 0; p < D; ++p)
            for (int q = 0; q < D; ++q)
                pred -= step[p] * JTJ[p * D + q] * step[q];
        pred = std::max(pred, 1e-30);

        double rho_lm = actual / pred;

        if (rho_lm > 1e-4 && actual > 0) {
            x = x_trial;
            std::swap(r, r_trial);
            std::swap(J, J_trial);
            cost = cost_trial;
            lambda *= std::max(1.0 / 3.0, 1.0 - std::pow(2.0 * rho_lm - 1.0, 3));
            nu = 2.0;
        } else {
            lambda *= nu;
            nu *= 2.0;
        }

        double snorm = 0.0, xnorm = 0.0;
        for (int p = 0; p < D; ++p) {
            snorm += step[p] * step[p];
            xnorm += x[p] * x[p];
        }
        if (std::sqrt(snorm) < tol * (std::sqrt(xnorm) + tol)) break;
        if (actual > 0 && actual < tol * tol * cost) break;
    }

    LMResult res;
    res.x = x;

    // Recompute final cost properly
    double final_cost = 0.0;
    for (int i = 0; i < N; ++i) final_cost += r[i] * r[i];
    res.fval = final_cost;
    res.n_evals = n_evals;
    return res;
}

/* ═══════════════════════════════════════════════════════════════
 *  8. Public API
 * ═══════════════════════════════════════════════════════════════ */

extern "C" {

void h_default_config(HConfig* cfg) {
    cfg->Ncos     = 128;
    cfg->L_cos    = 12.0;

    cfg->de_Ncos  = 128;
    cfg->de_L_cos = 12.0;

    cfg->de_maxiter = 80;
    cfg->de_popsize = 15;
    cfg->de_F       = 0.8;
    cfg->de_CR      = 0.7;
    cfg->de_tol     = 1e-7;

    cfg->nm_maxiter = 500;
    cfg->nm_tol     = 1e-10;

    cfg->lm_maxiter = 50;
    cfg->lm_tol     = 1e-10;

    cfg->maturity_weighted = 1;
    cfg->price_space = 0;

    // Heston crypto-tuned bounds
    cfg->v0_lo    = 1e-4;   cfg->v0_hi    = 2.0;
    cfg->kappa_lo = 0.01;   cfg->kappa_hi = 10.0;
    cfg->theta_lo = 1e-4;   cfg->theta_hi = 2.0;
    cfg->sigma_lo = 0.01;   cfg->sigma_hi = 5.0;
    cfg->rho_lo   = -0.99;  cfg->rho_hi   = 0.99;

    cfg->seed     = 42;
    cfg->n_restarts = 1;
    cfg->use_analytic_jacobian = 0;  // default: numerical FD (set 1 for analytic)
}

int h_calibrate(
    const HOptionData* options,
    int n_options,
    const HConfig* cfg,
    HCalibrationResult* result)
{
    std::memset(result, 0, sizeof(HCalibrationResult));
    auto t_start = std::chrono::high_resolution_clock::now();

    if (n_options <= 0) {
        std::strncpy(result->error_message, "No options provided", 255);
        return 0;
    }

    // Build surface
    SurfaceData surf = build_surface(options, n_options);
    int M = (int)surf.maturities.size();
    if (M == 0) {
        std::strncpy(result->error_message, "No valid maturities", 255);
        return 0;
    }

    // Two-tier COS grids (DE-tier and NM-tier)
    bool two_tier = (cfg->de_Ncos != cfg->Ncos || cfg->de_L_cos != cfg->L_cos);

    std::vector<COSGrid> de_grids(M);
    for (int m = 0; m < M; ++m)
        de_grids[m] = build_cos_grid(surf.maturities[m], surf.iv_atm[m],
                                     cfg->de_Ncos, cfg->de_L_cos);
    CalibWorkspace de_ws = build_workspace(surf, de_grids);

    CalibWorkspace* nm_ws_ptr;
    CalibWorkspace nm_ws;
    if (two_tier) {
        std::vector<COSGrid> nm_grids(M);
        for (int m = 0; m < M; ++m)
            nm_grids[m] = build_cos_grid(surf.maturities[m], surf.iv_atm[m],
                                         cfg->Ncos, cfg->L_cos);
        nm_ws = build_workspace(surf, nm_grids);
        nm_ws_ptr = &nm_ws;
    } else {
        nm_ws_ptr = &de_ws;
    }

    // Bounds: [v0, kappa, theta, sigma, rho]
    std::vector<std::pair<double,double>> bounds = {
        {cfg->v0_lo,    cfg->v0_hi},
        {cfg->kappa_lo, cfg->kappa_hi},
        {cfg->theta_lo, cfg->theta_hi},
        {cfg->sigma_lo, cfg->sigma_hi},
        {cfg->rho_lo,   cfg->rho_hi},
    };

    bool mat_w = (cfg->maturity_weighted != 0);
    int  ps    = cfg->price_space;

    auto de_obj = [&](const double* x) -> double {
        HParams p;
        p.v0    = x[0];
        p.kappa = x[1];
        p.theta = x[2];
        p.sigma = x[3];
        p.rho   = x[4];
        return compute_objective_fast(p, de_ws, mat_w, ps);
    };

    auto nm_obj = [&](const double* x) -> double {
        HParams p;
        p.v0    = x[0];
        p.kappa = x[1];
        p.theta = x[2];
        p.sigma = x[3];
        p.rho   = x[4];
        return compute_objective_fast(p, *nm_ws_ptr, mat_w, ps);
    };

    // ── Multi-start loop ──
    int n_runs = std::max(cfg->n_restarts, 1);
    std::vector<double> global_best_x(5);
    double global_best_f = 1e30;
    int total_evals = 0;

    for (int run = 0; run < n_runs; ++run) {
        unsigned int run_seed = cfg->seed + run * 1000;

        // Phase 1: Differential Evolution
        DEResult de_res = differential_evolution(
            de_obj, bounds, cfg->de_maxiter, cfg->de_popsize,
            cfg->de_F, cfg->de_CR, cfg->de_tol, run_seed);
        total_evals += de_res.n_evals;

        // Evaluate DE result on NM grid
        double de_f_nm = nm_obj(de_res.x.data());
        total_evals += 1;

        // Phase 2: Levenberg-Marquardt polish
        LMResult lm_res;
        if (cfg->use_analytic_jacobian) {
            lm_res = levenberg_marquardt_analytic(
                *nm_ws_ptr, mat_w, ps,
                de_res.x.data(), 5, bounds,
                cfg->lm_maxiter, cfg->lm_tol);
        } else {
            lm_res = levenberg_marquardt_polish(
                *nm_ws_ptr, mat_w, ps,
                de_res.x.data(), 5, bounds,
                cfg->lm_maxiter, cfg->lm_tol);
        }
        total_evals += lm_res.n_evals;

        double lm_f_nm = nm_obj(lm_res.x.data());
        total_evals += 1;

        // Phase 3: Nelder-Mead polish from best of DE/LM
        const double* nm_start = (lm_f_nm < de_f_nm) ? lm_res.x.data() : de_res.x.data();
        NMResult nm_res = nelder_mead(
            nm_obj, nm_start, 5, bounds,
            cfg->nm_maxiter, cfg->nm_tol);
        total_evals += nm_res.n_evals;

        // Pick best of all three phases
        double run_best_f = de_f_nm;
        const double* run_best_x = de_res.x.data();
        if (lm_f_nm < run_best_f) {
            run_best_f = lm_f_nm;
            run_best_x = lm_res.x.data();
        }
        if (nm_res.fval < run_best_f) {
            run_best_f = nm_res.fval;
            run_best_x = nm_res.x.data();
        }

        // Update global best
        if (run_best_f < global_best_f) {
            global_best_f = run_best_f;
            std::copy(run_best_x, run_best_x + 5, global_best_x.data());
        }
    }

    result->params.v0    = global_best_x[0];
    result->params.kappa = global_best_x[1];
    result->params.theta = global_best_x[2];
    result->params.sigma = global_best_x[3];
    result->params.rho   = global_best_x[4];
    result->rmse = std::sqrt(std::max(global_best_f, 0.0));
    result->n_evals = total_evals;
    result->success = std::isfinite(result->rmse) ? 1 : 0;

    auto t_end = std::chrono::high_resolution_clock::now();
    result->calibration_time_s =
        std::chrono::duration<double>(t_end - t_start).count();

    return result->success;
}

int h_compute_iv(
    const HOptionData* options,
    int n_options,
    const HParams* params,
    int Ncos,
    double L_cos,
    double* model_iv)
{
    if (n_options <= 0) return 0;

    SurfaceData surf = build_surface(options, n_options);
    int M = (int)surf.maturities.size();

    // Build COS grids
    std::vector<COSGrid> grids(M);
    for (int m = 0; m < M; ++m)
        grids[m] = build_cos_grid(surf.maturities[m], surf.iv_atm[m], Ncos, L_cos);

    // Map output index: for each input option, find its (m, j) position
    // We'll compute per-maturity then scatter back

    // Compute IVs per maturity
    std::vector<std::vector<double>> iv_per_mat(M);
    for (int m = 0; m < M; ++m) {
        double T = surf.maturities[m];
        int J = (int)surf.k_per_mat[m].size();
        if (J == 0) continue;

        const auto& g = grids[m];

        // CF
        std::vector<cx> u_cx(g.Ncos);
        for (int k = 0; k < g.Ncos; ++k)
            u_cx[k] = cx(g.u[k], 0.0);

        std::vector<cx> phi(g.Ncos);
        heston_cf(u_cx.data(), g.Ncos, T,
                  params->v0, params->kappa, params->theta,
                  params->sigma, params->rho, phi.data());

        // COS pricing
        std::vector<double> Vk_prime(g.Ncos);
        for (int k = 0; k < g.Ncos; ++k) Vk_prime[k] = g.Vk[k];
        Vk_prime[0] *= 0.5;

        std::vector<double> abs_prices(J), K_arr(J);
        for (int j = 0; j < J; ++j) {
            K_arr[j] = std::exp(surf.k_per_mat[m][j]);
            double x = -surf.k_per_mat[m][j];
            double bma = g.b - g.a;
            double sum = 0.0;
            for (int k = 0; k < g.Ncos; ++k) {
                double uk = k * PI / bma;
                double phase = uk * (x - g.a);
                sum += (phi[k].real() * std::cos(phase)
                      - phi[k].imag() * std::sin(phase)) * Vk_prime[k];
            }
            abs_prices[j] = sum * K_arr[j];
        }

        // IV inversion (bisection for API accuracy)
        iv_per_mat[m].resize(J);
        implied_vol_bisection(abs_prices.data(), K_arr.data(), J, T,
                              iv_per_mat[m].data());
    }

    // Scatter model IVs back to original option order
    // Match options[i] to (maturity, log_moneyness) → surface position
    for (int i = 0; i < n_options; ++i) {
        double T_i = options[i].maturity;
        double k_i = options[i].log_moneyness;
        model_iv[i] = std::numeric_limits<double>::quiet_NaN();

        for (int m = 0; m < M; ++m) {
            if (std::abs(surf.maturities[m] - T_i) < 1e-12) {
                for (int j = 0; j < (int)surf.k_per_mat[m].size(); ++j) {
                    if (std::abs(surf.k_per_mat[m][j] - k_i) < 1e-12) {
                        if (j < (int)iv_per_mat[m].size())
                            model_iv[i] = iv_per_mat[m][j];
                        break;
                    }
                }
                break;
            }
        }
    }

    return 1;
}

int h_maturity_diagnostics(
    const HOptionData* options,
    int n_options,
    const HParams* params,
    int Ncos, double L_cos,
    HMaturityDiag* diag,
    int max_maturities,
    int* n_maturities)
{
    *n_maturities = 0;
    if (n_options <= 0) return 0;

    SurfaceData surf = build_surface(options, n_options);
    int M = std::min((int)surf.maturities.size(), max_maturities);

    std::vector<COSGrid> grids(M);
    for (int m = 0; m < M; ++m)
        grids[m] = build_cos_grid(surf.maturities[m], surf.iv_atm[m], Ncos, L_cos);

    for (int m = 0; m < M; ++m) {
        double T = surf.maturities[m];
        int J = (int)surf.k_per_mat[m].size();
        if (J == 0) continue;

        const auto& g = grids[m];

        std::vector<cx> u_cx(g.Ncos);
        for (int k = 0; k < g.Ncos; ++k)
            u_cx[k] = cx(g.u[k], 0.0);

        std::vector<cx> phi(g.Ncos);
        heston_cf(u_cx.data(), g.Ncos, T,
                  params->v0, params->kappa, params->theta,
                  params->sigma, params->rho, phi.data());

        std::vector<double> Vk_prime(g.Ncos);
        for (int k = 0; k < g.Ncos; ++k) Vk_prime[k] = g.Vk[k];
        Vk_prime[0] *= 0.5;

        std::vector<double> abs_prices(J), K_arr(J);
        for (int j = 0; j < J; ++j) {
            K_arr[j] = std::exp(surf.k_per_mat[m][j]);
            double x = -surf.k_per_mat[m][j];
            double bma = g.b - g.a;
            double sum = 0.0;
            for (int k = 0; k < g.Ncos; ++k) {
                double uk = k * PI / bma;
                double phase = uk * (x - g.a);
                sum += (phi[k].real() * std::cos(phase)
                      - phi[k].imag() * std::sin(phase)) * Vk_prime[k];
            }
            abs_prices[j] = sum * K_arr[j];
        }

        std::vector<double> model_iv_mat(J);
        implied_vol_bisection(abs_prices.data(), K_arr.data(), J, T,
                              model_iv_mat.data());

        double sse = 0.0;
        int n_valid = 0;
        for (int j = 0; j < J; ++j) {
            if (std::isfinite(model_iv_mat[j])) {
                double diff = model_iv_mat[j] - surf.iv_per_mat[m][j];
                sse += diff * diff;
                ++n_valid;
            }
        }

        diag[*n_maturities].maturity = T;
        diag[*n_maturities].n_options = J;
        diag[*n_maturities].rmse = (n_valid > 0)
            ? std::sqrt(sse / n_valid) : std::numeric_limits<double>::quiet_NaN();
        (*n_maturities)++;
    }

    return 1;
}

int h_check_feller(double kappa, double theta, double sigma) {
    return (2.0 * kappa * theta) > (sigma * sigma) ? 1 : 0;
}

} // extern "C"
