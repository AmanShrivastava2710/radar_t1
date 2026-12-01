"""Micro-Doppler Signature (Eqs. 8-10), Clutter Rejection (Fig. 15), and Height Signature (Eqs. 11-15)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.signal import find_peaks

from src.config import ClassifierConfig, DSPConfig


@dataclass
class MicroDopplerResult:
    """Extracted target micro-Doppler region and velocity profile."""

    mu_rd: np.ndarray  # complex, cropped (2L+1, 2H+1)
    mds_cropped: np.ndarray  # float32, shape (2H+1,)
    mds_full: np.ndarray  # float32, shape (num_doppler_bins,)
    velocity_cropped_axis: np.ndarray
    v_est_mps: float
    d_slice: Tuple[int, int]
    v_slice: Tuple[int, int]


@dataclass
class HeightSignatureResult:
    """Projected Height Signature HS(h_q, n) and peak target height."""

    mu_ra_v: np.ndarray  # float32, cropped (2L+1, num_theta2)
    hs_column: np.ndarray  # float32, shape (num_height_bins,)
    height_axis_m: np.ndarray  # float32, absolute floor-referenced height (m)
    h_est_m: float


def extract_micro_doppler(
    c_rd: np.ndarray,
    d0_idx: int,
    range_axis: np.ndarray,
    velocity_axis: np.ndarray,
    dsp_config: DSPConfig,
) -> MicroDopplerResult:
    """Crop µRD around d0 ± L*Δd and ±H*Δv (Eq. 8) and extract MDS(v, n) & v(n) (Eqs. 9-10)."""
    num_r, num_v = c_rd.shape
    l_win = max(0, int(dsp_config.range_window_L))
    h_win = max(1, int(dsp_config.velocity_window_H))

    d_low = max(0, d0_idx - l_win)
    d_high = min(num_r, d0_idx + l_win + 1)

    zero_v = num_v // 2
    v_low = max(0, zero_v - h_win)
    v_high = min(num_v, zero_v + h_win + 1)

    mu_rd = c_rd[d_low:d_high, v_low:v_high]
    mag_full = np.abs(c_rd[d_low:d_high, :])
    mds_full = np.max(mag_full, axis=0).astype(np.float32)
    mds_cropped = mds_full[v_low:v_high]

    v_cropped_axis = velocity_axis[v_low:v_high]
    if mds_cropped.size > 0 and float(np.max(mds_cropped)) > 0.0:
        v_est_mps = float(v_cropped_axis[int(np.argmax(mds_cropped))])
    else:
        v_est_mps = 0.0

    return MicroDopplerResult(
        mu_rd=mu_rd,
        mds_cropped=mds_cropped,
        mds_full=mds_full,
        velocity_cropped_axis=v_cropped_axis,
        v_est_mps=v_est_mps,
        d_slice=(d_low, d_high),
        v_slice=(v_low, v_high),
    )


def detect_target_and_clutter(
    mds_full: np.ndarray,
    velocity_axis: np.ndarray,
    classifier_config: ClassifierConfig,
) -> Tuple[bool, bool, Dict[str, float]]:
    """Apply the three Fig. 15 Doppler spectrum checks:
    1) Peak presence above amplitude & SNR thresholds.
    2) Broadband / incoherent multi-peak clutter rejection (e.g., spinning fan, Case #8).

    Returns `(target_present, is_clutter, diagnostics)`.
    """
    if mds_full.size < 3:
        return False, False, {"peak_amp": 0.0, "snr_db": 0.0, "peak_count": 0, "spread_ratio": 0.0}

    peak_idx = int(np.argmax(mds_full))
    peak_amp = float(mds_full[peak_idx])

    nonzero = mds_full[mds_full > 0]
    noise_floor = float(np.median(nonzero)) if nonzero.size > 0 else 1e-12
    noise_floor = max(noise_floor, 1e-12)
    snr_db = float(20.0 * np.log10(max(peak_amp, 1e-12) / noise_floor))

    if peak_amp < classifier_config.min_peak_amplitude or snr_db < classifier_config.min_peak_snr_db:
        return False, False, {
            "peak_amp": peak_amp,
            "snr_db": snr_db,
            "peak_count": 0,
            "spread_ratio": 0.0,
        }

    # Check multi-peak broadband clutter across full Doppler spectrum (Fig. 15(8))
    peak_height_thresh = 0.20 * peak_amp
    peaks, _ = find_peaks(mds_full, height=peak_height_thresh, distance=2)
    peak_count = int(len(peaks))

    # Measure fraction of bins outside the dominant peak neighborhood that exceed 20% of peak
    mask = np.ones(mds_full.shape[0], dtype=bool)
    mask[max(0, peak_idx - 4) : min(mds_full.shape[0], peak_idx + 5)] = False
    mask[mds_full.shape[0] // 2] = False  # ignore zeroed v=0 bin
    off_peak_bins = mds_full[mask]
    spread_ratio = (
        float(np.mean(off_peak_bins > peak_height_thresh)) if off_peak_bins.size > 0 else 0.0
    )

    # Check bilateral energy on both negative and positive high-speed wings (|v| > 2*dv)
    dv = float(abs(velocity_axis[1] - velocity_axis[0])) if velocity_axis.size > 1 else 0.077
    neg_wing = mds_full[velocity_axis < -2.1 * dv]
    pos_wing = mds_full[velocity_axis > 2.1 * dv]
    bilateral = (
        neg_wing.size > 0
        and pos_wing.size > 0
        and float(np.max(neg_wing)) >= 0.25 * peak_amp
        and float(np.max(pos_wing)) >= 0.25 * peak_amp
    )

    is_clutter = bool(
        peak_count >= classifier_config.clutter_peak_count_threshold
        and (spread_ratio >= classifier_config.clutter_spread_ratio_threshold or bilateral)
    )

    diagnostics = {
        "peak_amp": peak_amp,
        "snr_db": snr_db,
        "peak_count": float(peak_count),
        "spread_ratio": spread_ratio,
        "bilateral": float(bilateral),
    }
    return True, is_clutter, diagnostics


def extract_height_signature(
    ra_v: np.ndarray,
    d0_idx: int,
    range_axis: np.ndarray,
    theta2_grid_deg: np.ndarray,
    radar_height_m: float,
    dsp_config: DSPConfig,
    height_min_m: float = 0.0,
    height_max_m: float = 2.4,
    num_height_bins: int = 61,
) -> HeightSignatureResult:
    """Compute µRA_V (Eq. 11), project to absolute floor height (Eqs. 12-14), and extract h(n) (Eq. 15)."""
    num_r, _ = ra_v.shape
    l_win = max(0, int(dsp_config.range_window_L))
    d_low = max(0, d0_idx - l_win)
    d_high = min(num_r, d0_idx + l_win + 1)

    mu_ra_v = ra_v[d_low:d_high, :].astype(np.float32)
    height_axis_m = np.linspace(height_min_m, height_max_m, num_height_bins, dtype=np.float32)
    hs_column = np.zeros(num_height_bins, dtype=np.float32)

    theta_min = float(theta2_grid_deg[0])
    theta_max = float(theta2_grid_deg[-1])

    for rel_idx, r_idx in enumerate(range(d_low, d_high)):
        d_l = max(float(range_axis[r_idx]), 0.15)
        sin_theta = (height_axis_m - float(radar_height_m)) / d_l
        valid = np.abs(sin_theta) <= 0.999
        theta_eval = np.degrees(np.arcsin(np.clip(sin_theta, -0.999, 0.999)))
        valid &= (theta_eval >= theta_min) & (theta_eval <= theta_max)

        interp_vals = np.interp(theta_eval, theta2_grid_deg, mu_ra_v[rel_idx]).astype(np.float32)
        interp_vals[~valid] = 0.0
        hs_column += interp_vals

    if float(np.max(hs_column)) > 0.0:
        h_est_m = float(height_axis_m[int(np.argmax(hs_column))])
    else:
        h_est_m = float(radar_height_m)

    return HeightSignatureResult(
        mu_ra_v=mu_ra_v,
        hs_column=hs_column,
        height_axis_m=height_axis_m,
        h_est_m=h_est_m,
    )
