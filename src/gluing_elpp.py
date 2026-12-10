"""
ELPP-style automatic gluing of near-range and far-range lidar signals.

Implements the algorithm described in D'Amico et al. (2016), Atmos. Meas. Tech., 9, 491–507,
Section 2.3 (first guess, optimization by slope test + stability test, and final combination).

Design notes
- Fits are "through the origin" as in Sf = K*Sn and R = k*z.
- All computations ignore NaN/Inf values.
- The code is intentionally dependency-light (NumPy only).

Typical usage
-------------
from gluing_elpp import glue_signals

res = glue_signals(
    z, sn, sf,
    sigma_n=sigma_sn, sigma_f=sigma_sf,
    z0=2500.0, z1=4000.0,     # meters (or pass indices)
    r_th=0.90, dz_step=30.0,  # meters (or bins)
    m=2, n=1,
)

glued = res["signal"]
glued_sigma = res["sigma"]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

ArrayLike = Union[np.ndarray]


@dataclass(frozen=True)
class GluingResult:
    """Result container for one glued profile."""
    ok: bool
    message: str
    # optimal region
    z0_opt: Optional[float] = None
    z1_opt: Optional[float] = None
    idx0_opt: Optional[int] = None
    idx1_opt: Optional[int] = None
    # normalization
    K: Optional[float] = None
    sigma_K: Optional[float] = None
    # gluing point
    zg: Optional[float] = None
    idxg: Optional[int] = None
    # outputs
    signal: Optional[np.ndarray] = None
    sigma: Optional[np.ndarray] = None
    # debug / diagnostics
    diagnostics: Optional[Dict[str, Any]] = None


def _as_1d(a: ArrayLike) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim != 1:
        raise ValueError("Expected 1D array.")
    return a


def _finite_mask(*arrs: np.ndarray) -> np.ndarray:
    m = np.ones_like(arrs[0], dtype=bool)
    for a in arrs:
        m &= np.isfinite(a)
    return m


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    m = _finite_mask(x, y)
    x = x[m]
    y = y[m]
    if x.size < 2:
        return np.nan
    x0 = x - np.mean(x)
    y0 = y - np.mean(y)
    den = np.sqrt(np.sum(x0 * x0) * np.sum(y0 * y0))
    if den == 0:
        return np.nan
    return float(np.sum(x0 * y0) / den)


def _fit_through_origin(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """
    Least squares fit y = a*x (through origin).
    Returns (a, sigma_a) where sigma_a is the standard deviation of the slope estimate.
    """
    m = _finite_mask(x, y)
    x = x[m]
    y = y[m]
    n = x.size
    if n < 2:
        return np.nan, np.nan
    sxx = float(np.sum(x * x))
    if sxx == 0.0:
        return np.nan, np.nan
    a = float(np.sum(x * y) / sxx)

    # residual variance estimate with 1 parameter (a)
    resid = y - a * x
    dof = max(n - 1, 1)
    s2 = float(np.sum(resid * resid) / dof)
    sigma_a = float(np.sqrt(s2 / sxx))
    return a, sigma_a


def _to_index(z: np.ndarray, v: Union[int, float]) -> int:
    """
    Convert a z-value or an index to an integer index.
    - If v is an int, it is treated as an index.
    - If v is a float, it is treated as z coordinate; nearest index is used.
    """
    if isinstance(v, (int, np.integer)):
        return int(v)
    # float coordinate: choose nearest
    return int(np.nanargmin(np.abs(z - float(v))))


def _dz_to_bins(z: np.ndarray, dz_step: Union[int, float]) -> int:
    """
    Convert dz_step given as meters (float) or bins (int) to bins.
    If dz_step is float, uses median spacing of z.
    """
    if isinstance(dz_step, (int, np.integer)):
        return max(int(dz_step), 1)
    dz = float(dz_step)
    if dz <= 0:
        raise ValueError("dz_step must be positive.")
    # robust estimate of bin size
    diffs = np.diff(z.astype(float))
    diffs = diffs[np.isfinite(diffs)]
    if diffs.size == 0:
        raise ValueError("Cannot infer z spacing from z array.")
    dz_bin = float(np.median(np.abs(diffs)))
    return max(int(np.round(dz / dz_bin)), 1)


def _slope_test(
    z: np.ndarray,
    sn: np.ndarray,
    sf: np.ndarray,
    idx0: int,
    idx1: int,
    m: int = 2,
    curvature_split_n: int = 30,
) -> Tuple[bool, Dict[str, float]]:
    """
    Slope test as described in Section 2.3.2.
    Steps:
      1) Fit Sf = K*Sn in I
      2) R = K*Sn - Sf
      3) Fit R = k*z in I
      4) Accept if |k| < m*sigma_k
      5) If N > curvature_split_n, also accept only if |k1 - k2| < m*sqrt(sigma_k1^2 + sigma_k2^2)
    """
    if idx1 <= idx0:
        return False, {"reason": "empty_interval"}

    I = slice(idx0, idx1 + 1)
    zz = z[I]
    x = sn[I]
    y = sf[I]

    K, sigma_K = _fit_through_origin(x, y)
    if not np.isfinite(K):
        return False, {"reason": "bad_K"}

    R = K * x - y
    k, sigma_k = _fit_through_origin(zz, R)

    out = {
        "K": float(K),
        "sigma_K": float(sigma_K),
        "k": float(k),
        "sigma_k": float(sigma_k),
        "N": int(idx1 - idx0 + 1),
    }

    if not (np.isfinite(k) and np.isfinite(sigma_k) and sigma_k >= 0):
        out["reason"] = "bad_k"
        return False, out

    if abs(k) >= m * sigma_k:
        out["reason"] = "slope_fail"
        return False, out

    N = out["N"]
    if N > curvature_split_n:
        mid = idx0 + N // 2
        I1 = slice(idx0, mid)
        I2 = slice(mid, idx1 + 1)

        # refit K for each half as in the paper's description of curvature on residual slopes
        K1, _ = _fit_through_origin(sn[I1], sf[I1])
        K2, _ = _fit_through_origin(sn[I2], sf[I2])
        R1 = K1 * sn[I1] - sf[I1]
        R2 = K2 * sn[I2] - sf[I2]
        k1, sigma_k1 = _fit_through_origin(z[I1], R1)
        k2, sigma_k2 = _fit_through_origin(z[I2], R2)

        C = abs(k1 - k2)
        sigma_C = float(np.sqrt(sigma_k1 * sigma_k1 + sigma_k2 * sigma_k2))

        out.update(
            {
                "k1": float(k1),
                "k2": float(k2),
                "sigma_k1": float(sigma_k1),
                "sigma_k2": float(sigma_k2),
                "C": float(C),
                "sigma_C": float(sigma_C),
            }
        )

        if not (np.isfinite(C) and np.isfinite(sigma_C)):
            out["reason"] = "bad_curvature"
            return False, out

        if C >= m * sigma_C:
            out["reason"] = "curvature_fail"
            return False, out

    out["reason"] = "pass"
    return True, out


def _stability_test(
    sn: np.ndarray,
    sf: np.ndarray,
    idx0: int,
    idx1: int,
    n: int = 1,
) -> Tuple[bool, Dict[str, float]]:
    """
    Stability test (Eq. 14): split region into two halves, fit K1 and K2,
    and check |K1 - K2| < n*sqrt(sigma_K1^2 + sigma_K2^2).
    """
    N = idx1 - idx0 + 1
    if N < 4:
        return False, {"reason": "too_few_points", "N": int(N)}

    mid = idx0 + N // 2
    I1 = slice(idx0, mid)
    I2 = slice(mid, idx1 + 1)

    K1, sigma_K1 = _fit_through_origin(sn[I1], sf[I1])
    K2, sigma_K2 = _fit_through_origin(sn[I2], sf[I2])

    out = {
        "K1": float(K1),
        "K2": float(K2),
        "sigma_K1": float(sigma_K1),
        "sigma_K2": float(sigma_K2),
        "N": int(N),
    }

    if not (np.isfinite(K1) and np.isfinite(K2) and np.isfinite(sigma_K1) and np.isfinite(sigma_K2)):
        out["reason"] = "bad_fit"
        return False, out

    lhs = abs(K1 - K2)
    rhs = n * float(np.sqrt(sigma_K1 * sigma_K1 + sigma_K2 * sigma_K2))

    out["lhs"] = float(lhs)
    out["rhs"] = float(rhs)

    if lhs < rhs:
        out["reason"] = "pass"
        return True, out

    out["reason"] = "fail"
    return False, out


def optimize_gluing_region(
    z: ArrayLike,
    sn: ArrayLike,
    sf: ArrayLike,
    *,
    z0: Union[int, float],
    z1: Union[int, float],
    r_th: float = 0.90,
    dz_step: Union[int, float] = 30.0,
    m: int = 2,
    n: int = 1,
    min_points: int = 15,
    curvature_split_n: int = 30,
) -> GluingResult:
    """
    Find an optimal gluing region using the ELPP workflow (Section 2.3.2).

    Parameters
    ----------
    z : 1D array
        Range/altitude coordinate.
    sn, sf : 1D arrays
        Near-range and far-range signals on the same z grid.
    z0, z1 : float or int
        First-guess region bounds. If float: interpreted as z coordinate, if int: as index.
    r_th : float
        Pearson correlation threshold for initial region.
    dz_step : float or int
        Shrink step. If float: meters (converted to bins), if int: bins.
    m : int
        Confidence multiplier for the slope test (default 2).
    n : int
        Confidence multiplier for the stability test (default 1).
    min_points : int
        Minimum number of points required for initial region checks (default 15).
    curvature_split_n : int
        If N > this, apply curvature check as described in the paper (default 30).

    Returns
    -------
    GluingResult
    """
    z = _as_1d(z).astype(float)
    sn = _as_1d(sn).astype(float)
    sf = _as_1d(sf).astype(float)
    if not (z.size == sn.size == sf.size):
        raise ValueError("z, sn, sf must have the same length.")

    idx0 = _to_index(z, z0)
    idx1 = _to_index(z, z1)
    if idx0 > idx1:
        idx0, idx1 = idx1, idx0

    dz_bins = _dz_to_bins(z, dz_step)

    diag: Dict[str, Any] = {"dz_bins": dz_bins, "idx0_init": idx0, "idx1_init": idx1}

    N0 = idx1 - idx0 + 1
    diag["N_init"] = N0
    if N0 < min_points:
        return GluingResult(False, f"Initial region too small (N={N0} < {min_points}).", diagnostics=diag)

    r = _pearson_r(sn[idx0:idx1 + 1], sf[idx0:idx1 + 1])
    diag["r_init"] = r
    if not np.isfinite(r) or r < r_th:
        return GluingResult(False, f"Correlation test failed (r={r:.3g} < {r_th}).", diagnostics=diag)

    # --- Phase 1: keep idx0 fixed, shrink idx1 downward until slope test passes
    slope_pass = False
    best = None
    idx1_try = idx1
    while idx1_try - idx0 + 1 >= max(5, min_points):
        ok, info = _slope_test(z, sn, sf, idx0, idx1_try, m=m, curvature_split_n=curvature_split_n)
        diag.setdefault("phase1", []).append({"idx0": idx0, "idx1": idx1_try, **info})
        if ok:
            slope_pass = True
            best = (idx0, idx1_try, info)
            break
        idx1_try -= dz_bins

    # --- Phase 2: keep idx1 fixed at initial, increase idx0 upward if needed
    if not slope_pass:
        idx0_try = idx0
        while idx1 - idx0_try + 1 >= max(5, min_points):
            ok, info = _slope_test(z, sn, sf, idx0_try, idx1, m=m, curvature_split_n=curvature_split_n)
            diag.setdefault("phase2", []).append({"idx0": idx0_try, "idx1": idx1, **info})
            if ok:
                slope_pass = True
                best = (idx0_try, idx1, info)
                break
            idx0_try += dz_bins

    if not slope_pass or best is None:
        return GluingResult(False, "No region passed the slope test.", diagnostics=diag)

    idx0_s, idx1_s, info_s = best
    diag["slope_region"] = {"idx0": idx0_s, "idx1": idx1_s, **info_s}

    # --- Stability test: shrink both ends until stable
    idx0_opt = idx0_s
    idx1_opt = idx1_s
    while True:
        N = idx1_opt - idx0_opt + 1
        if N < max(5, min_points):
            return GluingResult(False, "Stability test failed: region became too small.", diagnostics=diag)

        # Re-check slope test for current region (robustness)
        ok_slope, info_now = _slope_test(z, sn, sf, idx0_opt, idx1_opt, m=m, curvature_split_n=curvature_split_n)
        diag.setdefault("stability_iter", []).append({"idx0": idx0_opt, "idx1": idx1_opt, "slope": info_now})
        if not ok_slope:
            idx0_opt += dz_bins
            idx1_opt -= dz_bins
            continue

        ok_stab, info_stab = _stability_test(sn, sf, idx0_opt, idx1_opt, n=n)
        diag["stability_iter"][-1]["stability"] = info_stab

        if ok_stab:
            # Final K, sigma_K from full optimal region
            K, sigma_K = _fit_through_origin(sn[idx0_opt:idx1_opt + 1], sf[idx0_opt:idx1_opt + 1])
            return GluingResult(
                ok=True,
                message="OK",
                z0_opt=float(z[idx0_opt]),
                z1_opt=float(z[idx1_opt]),
                idx0_opt=int(idx0_opt),
                idx1_opt=int(idx1_opt),
                K=float(K),
                sigma_K=float(sigma_K),
                diagnostics=diag,
            )

        idx0_opt += dz_bins
        idx1_opt -= dz_bins


def glue_signals(
    z: ArrayLike,
    sn: ArrayLike,
    sf: ArrayLike,
    *,
    sigma_n: Optional[ArrayLike] = None,
    sigma_f: Optional[ArrayLike] = None,
    z0: Union[int, float],
    z1: Union[int, float],
    r_th: float = 0.90,
    dz_step: Union[int, float] = 30.0,
    m: int = 2,
    n: int = 1,
    min_points: int = 15,
    curvature_split_n: int = 30,
) -> Dict[str, Any]:
    """
    Full ELPP-style gluing: optimize region, compute gluing point, and output glued profile.

    Uses:
      - Region optimization (Section 2.3.2)
      - Combination (Eqs. 15-16, Section 2.3.3)

    Parameters
    ----------
    z, sn, sf : 1D arrays
        z coordinate and near/far signals.
    sigma_n, sigma_f : 1D arrays or None
        Standard uncertainties for sn and sf. Needed to compute the glued uncertainty.
        If missing, the returned sigma will be None.
    z0, z1 : float or int
        First-guess region bounds (coordinate or indices).
    r_th, dz_step, m, n, min_points, curvature_split_n
        Passed to optimize_gluing_region.

    Returns
    -------
    dict with keys: ok, message, signal, sigma, z0_opt, z1_opt, zg, K, sigma_K, diagnostics
    """
    z = _as_1d(z).astype(float)
    sn = _as_1d(sn).astype(float)
    sf = _as_1d(sf).astype(float)

    reg = optimize_gluing_region(
        z, sn, sf,
        z0=z0, z1=z1,
        r_th=r_th, dz_step=dz_step,
        m=m, n=n,
        min_points=min_points,
        curvature_split_n=curvature_split_n,
    )

    out: Dict[str, Any] = {
        "ok": reg.ok,
        "message": reg.message,
        "diagnostics": reg.diagnostics,
        "z0_opt": reg.z0_opt,
        "z1_opt": reg.z1_opt,
        "K": reg.K,
        "sigma_K": reg.sigma_K,
    }

    if not reg.ok:
        return out

    idx0 = int(reg.idx0_opt)
    idx1 = int(reg.idx1_opt)
    K = float(reg.K)
    sigma_K = float(reg.sigma_K)

    sn_scaled = K * sn
    I = slice(idx0, idx1 + 1)

    # gluing point zg: minimize squared differences within optimal region
    diff2 = (sn_scaled[I] - sf[I]) ** 2
    # ignore non-finite
    msk = np.isfinite(diff2)
    if not np.any(msk):
        out["ok"] = False
        out["message"] = "Cannot determine gluing point: no finite differences in optimal region."
        return out

    local_arg = int(np.nanargmin(np.where(msk, diff2, np.nan)))
    idxg = idx0 + local_arg
    zg = float(z[idxg])

    glued = np.empty_like(sn, dtype=float)
    glued[:idxg] = sn_scaled[:idxg]
    glued[idxg:] = sf[idxg:]

    out.update({"zg": zg, "idxg": idxg, "signal": glued})

    if sigma_n is None or sigma_f is None:
        out["sigma"] = None
        return out

    sigma_n = _as_1d(sigma_n).astype(float)
    sigma_f = _as_1d(sigma_f).astype(float)
    if not (sigma_n.size == sigma_f.size == z.size):
        raise ValueError("sigma_n and sigma_f must match z length.")

    sigma = np.empty_like(glued, dtype=float)
    # Eq. 16: sqrt((K*sigma_n)^2 + (sn*sigma_K)^2) for z < zg, else sigma_f
    sigma[:idxg] = np.sqrt((K * sigma_n[:idxg]) ** 2 + (sn[:idxg] * sigma_K) ** 2)
    sigma[idxg:] = sigma_f[idxg:]

    out["sigma"] = sigma
    return out


def first_guess_region(
    z: ArrayLike,
    sn: ArrayLike,
    sf: ArrayLike,
    *,
    fr_upper_threshold: Optional[float] = None,
    nr_min_level: Optional[float] = None,
    adc_full_scale: Optional[float] = None,
    adc_bits: Optional[int] = None,
    nres: Optional[float] = None,
    nr_snr_threshold: Optional[float] = None,
    sigma_n: Optional[ArrayLike] = None,
) -> Tuple[Optional[float], Optional[float]]:
    """
    Convenience helper for Section 2.3.1 (first guess region).

    This function is optional because real systems often define z0, z1 empirically
    and store them per channel in configuration.

    Parameters
    ----------
    fr_upper_threshold : float, optional
        Upper threshold applied to the far-range signal to pick z0 (e.g., 10-30 MHz for count-rate).
        z0 is chosen as the first altitude where sf <= threshold.
    nr_min_level : float, optional
        If provided, z1 is chosen as the last altitude where sn >= nr_min_level.
    adc_full_scale, adc_bits, nres : optional
        If nr_min_level is not given, compute it from Eq. 12 via:
          F = (2**adc_bits - 1) / nres
          nr_min_level = adc_full_scale / F
    nr_snr_threshold : float, optional
        If near-range is photon counting and you prefer SNR criterion for z1.
        Requires sigma_n.
    sigma_n : 1D array, optional
        Needed if using nr_snr_threshold.

    Returns
    -------
    (z0, z1) in same units as z (typically meters). Any of them can be None if not computable.
    """
    z = _as_1d(z).astype(float)
    sn = _as_1d(sn).astype(float)
    sf = _as_1d(sf).astype(float)

    z0 = None
    z1 = None

    if fr_upper_threshold is not None:
        thr = float(fr_upper_threshold)
        m = np.isfinite(sf) & np.isfinite(z) & (sf <= thr)
        if np.any(m):
            z0 = float(z[np.argmax(m)])  # first True

    if nr_snr_threshold is not None:
        if sigma_n is None:
            raise ValueError("sigma_n is required for nr_snr_threshold.")
        sigma_n = _as_1d(sigma_n).astype(float)
        snr = sn / sigma_n
        thr = float(nr_snr_threshold)
        m = np.isfinite(snr) & np.isfinite(z) & (snr >= thr)
        if np.any(m):
            z1 = float(z[np.where(m)[0][-1]])
        return z0, z1

    if nr_min_level is None and adc_full_scale is not None and adc_bits is not None and nres is not None:
        F = (2 ** int(adc_bits) - 1) / float(nres)
        nr_min_level = float(adc_full_scale) / float(F)

    if nr_min_level is not None:
        thr = float(nr_min_level)
        m = np.isfinite(sn) & np.isfinite(z) & (sn >= thr)
        if np.any(m):
            z1 = float(z[np.where(m)[0][-1]])

    return z0, z1


def glue_profiles(
    z: ArrayLike,
    sn: ArrayLike,
    sf: ArrayLike,
    *,
    sigma_n: Optional[ArrayLike] = None,
    sigma_f: Optional[ArrayLike] = None,
    z0: Union[int, float],
    z1: Union[int, float],
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Vectorized wrapper for multiple profiles.

    sn and sf can be 1D (nz) or 2D (nprof, nz). If 2D, gluing is applied per profile.
    """
    z = _as_1d(z).astype(float)
    sn = np.asarray(sn, dtype=float)
    sf = np.asarray(sf, dtype=float)

    if sn.shape != sf.shape:
        raise ValueError("sn and sf must have the same shape.")
    if sn.ndim == 1:
        return glue_signals(z, sn, sf, sigma_n=sigma_n, sigma_f=sigma_f, z0=z0, z1=z1, **kwargs)
    if sn.ndim != 2:
        raise ValueError("sn/sf must be 1D or 2D (nprof, nz).")
    if sn.shape[1] != z.size:
        raise ValueError("Second dimension of sn/sf must match z length.")

    if sigma_n is not None:
        sigma_n = np.asarray(sigma_n, dtype=float)
        if sigma_n.shape != sn.shape:
            raise ValueError("sigma_n shape must match sn for 2D input.")
    if sigma_f is not None:
        sigma_f = np.asarray(sigma_f, dtype=float)
        if sigma_f.shape != sf.shape:
            raise ValueError("sigma_f shape must match sf for 2D input.")

    results = []
    for i in range(sn.shape[0]):
        res = glue_signals(
            z, sn[i], sf[i],
            sigma_n=None if sigma_n is None else sigma_n[i],
            sigma_f=None if sigma_f is None else sigma_f[i],
            z0=z0, z1=z1, **kwargs,
        )
        results.append(res)

    # stack outputs where possible
    ok = np.array([r["ok"] for r in results], dtype=bool)
    out: Dict[str, Any] = {"ok": ok, "results": results}

    if np.all(ok) and all(r.get("signal") is not None for r in results):
        out["signal"] = np.stack([r["signal"] for r in results], axis=0)
        if all(r.get("sigma") is not None for r in results):
            out["sigma"] = np.stack([r["sigma"] for r in results], axis=0)

    return out
