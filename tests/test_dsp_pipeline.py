"""Tests for 2D FFT, static clutter removal, AoA phase toggle, 4-Rx beamforming, and Height Signature."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from src.config import load_room_profile, parse_awr1843_cfg
from src.drivers.simulator import Scatterer, SyntheticRadarSimulator
from src.dsp.fft_beamforming import (
    compute_composite_rd,
    compute_range_angle_maps,
    compute_rd_maps,
)
from src.dsp.signatures import extract_height_signature, extract_micro_doppler

ROOT = Path(__file__).resolve().parents[1]


def test_static_clutter_zeroed_and_moving_target_localized() -> None:
    params = parse_awr1843_cfg(ROOT / "configs" / "awr1843_indoor_motion.cfg")
    profile = load_room_profile(ROOT / "configs" / "room_profile.yaml")
    sim = SyntheticRadarSimulator(radar_params=params, radar_height_m=1.2, noise_std=0.005, seed=1)

    # Strong static wall at 3.5 m + moving target at d=2.3 m, theta1=42 deg, height=1.70 m, v=1.2 m/s
    scatterers = [
        Scatterer(range_m=3.50, theta1_deg=-15.0, height_abs_m=1.2, radial_vel_mps=0.0, amplitude=3.0),
        Scatterer(range_m=2.30, theta1_deg=42.0, height_abs_m=1.70, radial_vel_mps=1.20, amplitude=1.2),
    ]
    cube = sim._synthesize_cube(scatterers, frame_time_s=0.0)

    rd_maps = compute_rd_maps(cube, params, profile.radar)
    assert np.allclose(rd_maps.rd0[:, 32], 0.0)  # v=0 forced to zero

    ra = compute_range_angle_maps(rd_maps, profile.radar)
    assert abs(ra.d0_m - 2.30) < 0.16
    assert abs(ra.theta1_deg - 42.0) <= 4.0

    c_rd = compute_composite_rd(rd_maps, ra.theta1_deg, ra.theta2_deg, profile.radar)
    md = extract_micro_doppler(c_rd, ra.d0_idx, rd_maps.range_axis, rd_maps.velocity_axis, profile.radar)
    assert abs(md.v_est_mps - 1.20) < 0.16

    hs = extract_height_signature(
        ra.ra_v, ra.d0_idx, rd_maps.range_axis, ra.theta2_grid_deg, profile.radar.height_m, profile.radar
    )
    assert abs(hs.h_est_m - 1.70) < 0.15


def test_exact_vs_literal_phase_shift_and_4rx_sharpening() -> None:
    params = parse_awr1843_cfg(ROOT / "configs" / "awr1843_indoor_motion.cfg")
    profile = load_room_profile(ROOT / "configs" / "room_profile.yaml")
    sim = SyntheticRadarSimulator(radar_params=params, radar_height_m=1.2, noise_std=0.002, seed=2)

    scatterers = [
        Scatterer(range_m=2.50, theta1_deg=45.0, height_abs_m=1.60, radial_vel_mps=0.75, amplitude=1.4),
    ]
    cube = sim._synthesize_cube(scatterers, frame_time_s=0.0)

    rd_maps = compute_rd_maps(cube, params, profile.radar)
    ra_exact_2rx = compute_range_angle_maps(rd_maps, replace(profile.radar, use_exact_phase_shift=True, use_4rx_azimuth=False))
    ra_literal = compute_range_angle_maps(rd_maps, replace(profile.radar, use_exact_phase_shift=False, use_4rx_azimuth=False))
    ra_exact_4rx = compute_range_angle_maps(rd_maps, replace(profile.radar, use_exact_phase_shift=True, use_4rx_azimuth=True))

    # Exact e^{-j*pi*sin(theta)} locks accurately onto 45 deg; literal shorthand wraps/saturates
    assert abs(ra_exact_2rx.theta1_deg - 45.0) <= 4.0
    assert abs(ra_literal.theta1_deg - 45.0) > 10.0

    # 4-Rx horizontal beamforming narrows azimuth beamwidth vs 2-Rx
    assert abs(ra_exact_4rx.theta1_deg - 45.0) <= 2.5
    slice_2rx = ra_exact_2rx.ra_h[ra_exact_2rx.d0_idx]
    slice_4rx = ra_exact_4rx.ra_h[ra_exact_4rx.d0_idx]
    bw_2rx = int(np.sum(slice_2rx >= 0.707 * np.max(slice_2rx)))
    bw_4rx = int(np.sum(slice_4rx >= 0.707 * np.max(slice_4rx)))
    assert bw_4rx < bw_2rx
