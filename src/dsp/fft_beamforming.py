"""2D Range-Doppler FFT and horizontal/vertical Range-Angle beamforming (Eqs. 4-7)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.signal import windows

from src.config import DSPConfig, RadarParams


@dataclass
class RDMapsResult:
    """Range-Doppler cubes across virtual RX channels with static clutter removed."""

    rd_channels: np.ndarray  # complex64, shape (num_vrx, num_range_bins, num_doppler_bins)
    rd0: np.ndarray  # Virtual_Rx0 = (TX1, RX1)
    rd1: np.ndarray  # Virtual_Rx1 = (TX1, RX2)
    rd2: np.ndarray  # Virtual_Rx2 = (TX2, RX1)
    rd_horiz: np.ndarray  # Horizontal TX1 virtual receivers (RX1..4 or RX1..2)
    range_axis: np.ndarray  # meters, shape (num_range_bins,)
    velocity_axis: np.ndarray  # m/s, shape (num_doppler_bins,)


@dataclass
class RangeAngleResult:
    """Horizontal & vertical Range-Angle maps (Eqs. 5-6) and peak target coordinates."""

    ra_h: np.ndarray  # float32, shape (num_range_bins, num_theta1)
    ra_v: np.ndarray  # float32, shape (num_range_bins, num_theta2)
    theta1_grid_deg: np.ndarray
    theta2_grid_deg: np.ndarray
    d0_idx: int
    d0_m: float
    theta1_deg: float
    theta2_deg: float


def _make_window(name: str, length: int) -> np.ndarray:
    key = name.strip().lower()
    if key in ("hann", "hanning"):
        return windows.hann(length, sym=False).astype(np.float32)
    if key == "blackman":
        return windows.blackman(length, sym=False).astype(np.float32)
    if key == "hamming":
        return windows.hamming(length, sym=False).astype(np.float32)
    if key in ("rect", "rectangular", "boxcar", "none"):
        return np.ones(length, dtype=np.float32)
    raise ValueError(f"Unsupported window type '{name}'.")


def compute_rd_maps(
    iq_cube: np.ndarray,
    radar_params: RadarParams,
    dsp_config: DSPConfig,
) -> RDMapsResult:
    """Compute 2D Range-Doppler maps (Eq. 4) with static clutter removal and TDM compensation.

    Accepts `iq_cube` with shape `(num_vrx, M, P)`:
    - 8 channels: `[TX1_RX1..4, TX2_RX1..4]` -> maps `Virtual_Rx0=(TX1,RX1)` [0],
      `Virtual_Rx1=(TX1,RX2)` [1], `Virtual_Rx2=(TX2,RX1)` [4].
    - 3 channels: `[Virtual_Rx0, Virtual_Rx1, Virtual_Rx2]`.
    """
    if iq_cube.ndim != 3:
        raise ValueError(f"Expected 3D iq_cube (num_vrx, M, P), got shape {iq_cube.shape}")

    num_vrx, m_loops, p_samples = iq_cube.shape
    if num_vrx < 3:
        raise ValueError(f"Need at least 3 virtual RX channels, got {num_vrx}")

    w_range = _make_window(dsp_config.window, p_samples)
    w_doppler = _make_window(dsp_config.window, m_loops)
    norm_factor = float(np.sum(w_range) * np.sum(w_doppler))
    norm_factor = max(norm_factor, 1.0)

    # 1. Fast-time Range FFT
    range_windowed = iq_cube * w_range[np.newaxis, np.newaxis, :]
    range_fft = np.fft.fft(range_windowed, axis=-1)
    num_r = min(radar_params.num_range_bins, range_fft.shape[-1])
    if dsp_config.max_range_m > 0:
        max_r_bins = int(np.ceil(dsp_config.max_range_m / radar_params.range_resolution_m))
        num_r = min(num_r, max(1, max_r_bins))
    range_profiles = range_fft[:, :, :num_r]  # (num_vrx, M, num_r)

    # 2. Subtract slow-time mean per range bin BEFORE Doppler windowing to prevent
    #    Hann mainlobe leakage of static room clutter into ±1 Δv bins.
    range_profiles = range_profiles - np.mean(range_profiles, axis=1, keepdims=True)

    # 3. Slow-time Doppler FFT + fftshift
    doppler_windowed = range_profiles * w_doppler[np.newaxis, :, np.newaxis]
    rd_raw = np.fft.fftshift(np.fft.fft(doppler_windowed, axis=1), axes=1)
    rd_channels = (rd_raw.transpose(0, 2, 1) / norm_factor).astype(np.complex64)

    # 4. Zero-Doppler bin suppression (Fig. 15)
    zero_bin = m_loops // 2
    rd_channels[:, :, zero_bin] = 0.0 + 0.0j

    range_axis = (np.arange(num_r, dtype=np.float32) * radar_params.range_resolution_m)
    velocity_axis = (
        np.fft.fftshift(np.fft.fftfreq(m_loops, d=1.0)) * (2.0 * radar_params.max_velocity_mps)
    ).astype(np.float32)

    # 5. TDM-MIMO Doppler phase compensation on TX2 virtual channels (shifted by Tc/2)
    if dsp_config.tdm_doppler_comp and radar_params.max_velocity_mps > 0:
        comp_vec = np.exp(
            -1j * (np.pi / 2.0) * (velocity_axis / radar_params.max_velocity_mps)
        ).astype(np.complex64)
        if num_vrx >= 8:
            rd_channels[4:8, :, :] *= comp_vec[np.newaxis, np.newaxis, :]
        elif num_vrx == 3:
            rd_channels[2, :, :] *= comp_vec[np.newaxis, :]

    if num_vrx >= 8:
        rd0 = rd_channels[0]
        rd1 = rd_channels[1]
        rd2 = rd_channels[4]
        rd_horiz = rd_channels[:4]
    else:
        rd0 = rd_channels[0]
        rd1 = rd_channels[1]
        rd2 = rd_channels[2]
        rd_horiz = rd_channels[:2]

    return RDMapsResult(
        rd_channels=rd_channels,
        rd0=rd0,
        rd1=rd1,
        rd2=rd2,
        rd_horiz=rd_horiz,
        range_axis=range_axis,
        velocity_axis=velocity_axis,
    )


def _phase_scale(dsp_config: DSPConfig) -> float:
    # Paper Eqs. (5)-(7) write exp(-j sin(theta)/2) as shorthand for lambda/2 spacing;
    # physically exact lambda/2 beamforming uses exp(-j * pi * sin(theta)).
    return float(np.pi) if dsp_config.use_exact_phase_shift else 0.5


def compute_range_angle_maps(
    rd_maps: RDMapsResult,
    dsp_config: DSPConfig,
) -> RangeAngleResult:
    """Compute horizontal RA_H(d, theta_1) and vertical RA_V(d, theta_2) per Eqs. (5)-(6)."""
    step = max(0.5, float(dsp_config.angle_step_deg))
    theta1_grid = np.arange(-90.0, 90.0 + 1e-6, step, dtype=np.float32)
    theta2_grid = np.arange(-90.0, 90.0 + 1e-6, step, dtype=np.float32)
    k_phase = _phase_scale(dsp_config)

    # Horizontal beamforming RA_H (Eq. 5, or 4-Rx extension)
    sin_t1 = np.sin(np.deg2rad(theta1_grid)).astype(np.float32)  # (A1,)
    if dsp_config.use_4rx_azimuth and rd_maps.rd_horiz.shape[0] >= 4:
        rx_idx = np.arange(4, dtype=np.float32)[:, np.newaxis]  # (4, 1)
        steer_h = np.exp(-1j * k_phase * rx_idx * sin_t1[np.newaxis, :]).astype(np.complex64)
        # Contract over RX axis: (4, R, V) x (4, A1) -> (R, V, A1)
        beam_h = np.einsum("rkv,ra->kva", rd_maps.rd_horiz[:4], steer_h, optimize=True)
        ra_h = np.max(np.abs(beam_h), axis=1).astype(np.float32)
    else:
        steer_h1 = np.exp(-1j * k_phase * sin_t1).astype(np.complex64)  # (A1,)
        beam_h = (
            rd_maps.rd0[:, :, np.newaxis]
            + rd_maps.rd1[:, :, np.newaxis] * steer_h1[np.newaxis, np.newaxis, :]
        )
        ra_h = np.max(np.abs(beam_h), axis=1).astype(np.float32)

    # Vertical beamforming RA_V (Eq. 6) using (Virtual_Rx0, Virtual_Rx2)
    sin_t2 = np.sin(np.deg2rad(theta2_grid)).astype(np.float32)  # (A2,)
    steer_v = np.exp(-1j * k_phase * sin_t2).astype(np.complex64)
    beam_v = (
        rd_maps.rd0[:, :, np.newaxis]
        + rd_maps.rd2[:, :, np.newaxis] * steer_v[np.newaxis, np.newaxis, :]
    )
    ra_v = np.max(np.abs(beam_v), axis=1).astype(np.float32)

    # Locate target peak (d0, theta1) ignoring near-field DC leakage bins
    valid_mask = rd_maps.range_axis >= dsp_config.min_valid_range_m
    if np.any(valid_mask):
        start_r = int(np.argmax(valid_mask))
    else:
        start_r = 0

    ra_h_search = ra_h[start_r:, :]
    flat_idx = int(np.argmax(ra_h_search))
    rel_r, t1_idx = divmod(flat_idx, ra_h_search.shape[1])
    d0_idx = start_r + rel_r
    d0_m = float(rd_maps.range_axis[d0_idx])
    theta1_deg = float(theta1_grid[t1_idx])

    t2_idx = int(np.argmax(ra_v[d0_idx, :]))
    theta2_deg = float(theta2_grid[t2_idx])

    return RangeAngleResult(
        ra_h=ra_h,
        ra_v=ra_v,
        theta1_grid_deg=theta1_grid,
        theta2_grid_deg=theta2_grid,
        d0_idx=d0_idx,
        d0_m=d0_m,
        theta1_deg=theta1_deg,
        theta2_deg=theta2_deg,
    )


def compute_composite_rd(
    rd_maps: RDMapsResult,
    theta1_deg: float,
    theta2_deg: float,
    dsp_config: DSPConfig,
) -> np.ndarray:
    """Synthesize composite RDmap cRD(d, v, theta_1, theta_2) per Eq. (7)."""
    k_phase = _phase_scale(dsp_config)
    sin_t1 = float(np.sin(np.deg2rad(theta1_deg)))
    sin_t2 = float(np.sin(np.deg2rad(theta2_deg)))

    if dsp_config.use_4rx_azimuth and rd_maps.rd_horiz.shape[0] >= 4:
        horiz_sum = np.zeros_like(rd_maps.rd0)
        for rx_i in range(4):
            horiz_sum = horiz_sum + np.exp(-1j * k_phase * rx_i * sin_t1) * rd_maps.rd_horiz[rx_i]
        # Weight horizontal sum alongside vertical pair consistently
        c_rd = 0.5 * horiz_sum + np.exp(-1j * k_phase * sin_t2) * rd_maps.rd2
    else:
        c_rd = (
            rd_maps.rd0
            + np.exp(-1j * k_phase * sin_t1) * rd_maps.rd1
            + np.exp(-1j * k_phase * sin_t2) * rd_maps.rd2
        )
    return c_rd.astype(np.complex64)
