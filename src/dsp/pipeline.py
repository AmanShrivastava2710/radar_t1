"""End-to-end signal processing pipeline uniting raw I/Q and UART TLV inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from src.config import RadarParams, RoomProfile
from src.drivers.base import RadarFrame
from src.dsp.classifier import ClassificationResult, MotionStateClassifier
from src.dsp.fft_beamforming import (
    RDMapsResult,
    RangeAngleResult,
    compute_composite_rd,
    compute_range_angle_maps,
    compute_rd_maps,
)
from src.dsp.signatures import (
    HeightSignatureResult,
    MicroDopplerResult,
    detect_target_and_clutter,
    extract_height_signature,
    extract_micro_doppler,
)


@dataclass
class FrameAnalysisResult:
    """Complete per-frame DSP feature extraction and motion classification output."""

    frame_index: int
    timestamp: float
    mode: str
    rd_mag: np.ndarray  # float32, shape (R, V)
    range_axis: np.ndarray
    velocity_axis: np.ndarray
    ra_h: np.ndarray
    ra_v: np.ndarray
    theta1_grid_deg: np.ndarray
    theta2_grid_deg: np.ndarray
    d0_idx: int
    d0_m: float
    theta1_deg: float
    theta2_deg: float
    micro_doppler: MicroDopplerResult
    height_signature: HeightSignatureResult
    classification: ClassificationResult
    diagnostics: Dict[str, float]
    ground_truth: Optional[Dict] = None


class RadarProcessingPipeline:
    """Executes Sections III-IV DSP and threshold classification on RadarFrame objects."""

    def __init__(self, radar_params: RadarParams, profile: RoomProfile) -> None:
        self.radar_params = radar_params
        self.profile = profile
        self.classifier = MotionStateClassifier(profile)

    def reset(self) -> None:
        self.classifier.reset()

    def update_profile(self, profile: RoomProfile) -> None:
        self.profile = profile
        self.classifier.update_profile(profile)

    def _process_raw_iq(self, frame: RadarFrame) -> FrameAnalysisResult:
        assert frame.iq_cube is not None
        dsp_cfg = self.profile.radar
        rd_maps: RDMapsResult = compute_rd_maps(frame.iq_cube, self.radar_params, dsp_cfg)
        ra: RangeAngleResult = compute_range_angle_maps(rd_maps, dsp_cfg)
        c_rd = compute_composite_rd(rd_maps, ra.theta1_deg, ra.theta2_deg, dsp_cfg)

        md = extract_micro_doppler(
            c_rd, ra.d0_idx, rd_maps.range_axis, rd_maps.velocity_axis, dsp_cfg
        )
        present, is_clutter, diag = detect_target_and_clutter(
            md.mds_full, rd_maps.velocity_axis, self.profile.classifier
        )
        hs = extract_height_signature(
            ra.ra_v,
            ra.d0_idx,
            rd_maps.range_axis,
            ra.theta2_grid_deg,
            dsp_cfg.height_m,
            dsp_cfg,
        )

        cls_res = self.classifier.classify(
            v_mps=md.v_est_mps,
            h_m=hs.h_est_m,
            d0_m=ra.d0_m,
            theta1_deg=ra.theta1_deg,
            velocity_resolution_mps=self.radar_params.velocity_resolution_mps,
            target_present=present,
            is_clutter=is_clutter,
        )

        return FrameAnalysisResult(
            frame_index=frame.frame_index,
            timestamp=frame.timestamp,
            mode=frame.mode,
            rd_mag=np.abs(c_rd).astype(np.float32),
            range_axis=rd_maps.range_axis,
            velocity_axis=rd_maps.velocity_axis,
            ra_h=ra.ra_h,
            ra_v=ra.ra_v,
            theta1_grid_deg=ra.theta1_grid_deg,
            theta2_grid_deg=ra.theta2_grid_deg,
            d0_idx=ra.d0_idx,
            d0_m=ra.d0_m,
            theta1_deg=ra.theta1_deg,
            theta2_deg=ra.theta2_deg,
            micro_doppler=md,
            height_signature=hs,
            classification=cls_res,
            diagnostics=diag,
            ground_truth=frame.ground_truth,
        )

    def _process_uart_tlv(self, frame: RadarFrame) -> FrameAnalysisResult:
        """Process Backend B standalone USB-UART TLV outputs into the unified result schema."""
        dsp_cfg = self.profile.radar
        num_r = self.radar_params.num_range_bins
        num_v = self.radar_params.num_chirps_per_frame
        range_axis = np.arange(num_r, dtype=np.float32) * self.radar_params.range_resolution_m
        velocity_axis = (
            np.fft.fftshift(np.fft.fftfreq(num_v, d=1.0)) * (2.0 * self.radar_params.max_velocity_mps)
        ).astype(np.float32)

        if frame.rd_map_tlv is not None:
            rd_mag = frame.rd_map_tlv.astype(np.float32).copy()
        else:
            rd_mag = np.zeros((num_r, num_v), dtype=np.float32)
            for pt in frame.detected_points or []:
                d_pt = float(np.sqrt(pt["x"] ** 2 + pt["y"] ** 2 + pt["z"] ** 2))
                v_pt = float(pt.get("v", 0.0))
                r_i = int(np.clip(round(d_pt / self.radar_params.range_resolution_m), 0, num_r - 1))
                v_i = int(np.argmin(np.abs(velocity_axis - v_pt)))
                rd_mag[r_i, v_i] = max(rd_mag[r_i, v_i], float(pt.get("snr", 20.0)))

        # Suppress zero-Doppler bin consistently with raw pipeline
        rd_mag[:, num_v // 2] = 0.0

        step = max(0.5, float(dsp_cfg.angle_step_deg))
        theta1_grid = np.arange(-90.0, 90.0 + 1e-6, step, dtype=np.float32)
        theta2_grid = np.arange(-90.0, 90.0 + 1e-6, step, dtype=np.float32)
        k_phase = float(np.pi) if dsp_cfg.use_exact_phase_shift else 0.5

        if frame.az_el_heatmap_tlv is not None:
            az_el = frame.az_el_heatmap_tlv
            vrx = az_el.shape[1]
            rx0 = az_el[:, 0:1]
            rx1 = az_el[:, 1:2] if vrx > 1 else rx0
            rx2 = az_el[:, 4:5] if vrx >= 5 else (az_el[:, 2:3] if vrx >= 3 else rx0)

            sin_t1 = np.sin(np.deg2rad(theta1_grid))[np.newaxis, :]
            sin_t2 = np.sin(np.deg2rad(theta2_grid))[np.newaxis, :]
            if dsp_cfg.use_4rx_azimuth and vrx >= 4:
                ra_h = np.zeros((az_el.shape[0], theta1_grid.size), dtype=np.complex64)
                for r_i in range(4):
                    ra_h += az_el[:, r_i : r_i + 1] * np.exp(-1j * k_phase * r_i * sin_t1)
                ra_h = np.abs(ra_h).astype(np.float32)
            else:
                ra_h = np.abs(rx0 + rx1 * np.exp(-1j * k_phase * sin_t1)).astype(np.float32)
            ra_v = np.abs(rx0 + rx2 * np.exp(-1j * k_phase * sin_t2)).astype(np.float32)
        else:
            ra_h = np.zeros((num_r, theta1_grid.size), dtype=np.float32)
            ra_v = np.zeros((num_r, theta2_grid.size), dtype=np.float32)

        # Prefer high-SNR detected points when available, fallback to RA peak
        pts = frame.detected_points or []
        valid_mask = range_axis >= dsp_cfg.min_valid_range_m
        start_r = int(np.argmax(valid_mask)) if np.any(valid_mask) else 0

        if pts:
            best = max(pts, key=lambda p: p.get("snr", 1.0))
            d0_m = float(np.sqrt(best["x"] ** 2 + best["y"] ** 2 + best["z"] ** 2))
            d0_idx = int(np.clip(round(d0_m / self.radar_params.range_resolution_m), 0, num_r - 1))
            theta1_deg = float(np.degrees(np.arctan2(best["x"], max(best["y"], 1e-6))))
            theta2_deg = float(np.degrees(np.arcsin(np.clip(best["z"] / max(d0_m, 1e-6), -1.0, 1.0))))
            if float(np.max(ra_v[d0_idx])) == 0.0:
                t2_i = int(np.argmin(np.abs(theta2_grid - theta2_deg)))
                ra_v[d0_idx, t2_i] = float(best.get("snr", 15.0))
            if float(np.max(ra_h[d0_idx])) == 0.0:
                t1_i = int(np.argmin(np.abs(theta1_grid - theta1_deg)))
                ra_h[d0_idx, t1_i] = float(best.get("snr", 15.0))
        elif float(np.max(ra_h[start_r:])) > 0.0:
            sub = ra_h[start_r:, :]
            rel_r, t1_i = divmod(int(np.argmax(sub)), sub.shape[1])
            d0_idx = start_r + rel_r
            d0_m = float(range_axis[d0_idx])
            theta1_deg = float(theta1_grid[t1_i])
            theta2_deg = float(theta2_grid[int(np.argmax(ra_v[d0_idx]))])
        else:
            sub = rd_mag[start_r:, :]
            rel_r, _ = divmod(int(np.argmax(sub)), sub.shape[1])
            d0_idx = start_r + rel_r
            d0_m = float(range_axis[d0_idx])
            theta1_deg = 0.0
            theta2_deg = 0.0

        md = extract_micro_doppler(
            rd_mag.astype(np.complex64), d0_idx, range_axis, velocity_axis, dsp_cfg
        )
        if pts and float(np.max(md.mds_full)) == 0.0:
            v_est = float(pts[0].get("v", 0.0))
            md.v_est_mps = v_est

        present, is_clutter, diag = detect_target_and_clutter(
            md.mds_full, velocity_axis, self.profile.classifier
        )
        if not present and pts:
            present = True

        hs = extract_height_signature(
            ra_v, d0_idx, range_axis, theta2_grid, dsp_cfg.height_m, dsp_cfg
        )
        cls_res = self.classifier.classify(
            v_mps=md.v_est_mps,
            h_m=hs.h_est_m,
            d0_m=d0_m,
            theta1_deg=theta1_deg,
            velocity_resolution_mps=self.radar_params.velocity_resolution_mps,
            target_present=present,
            is_clutter=is_clutter,
        )

        return FrameAnalysisResult(
            frame_index=frame.frame_index,
            timestamp=frame.timestamp,
            mode=frame.mode,
            rd_mag=rd_mag,
            range_axis=range_axis,
            velocity_axis=velocity_axis,
            ra_h=ra_h,
            ra_v=ra_v,
            theta1_grid_deg=theta1_grid,
            theta2_grid_deg=theta2_grid,
            d0_idx=d0_idx,
            d0_m=d0_m,
            theta1_deg=theta1_deg,
            theta2_deg=theta2_deg,
            micro_doppler=md,
            height_signature=hs,
            classification=cls_res,
            diagnostics=diag,
            ground_truth=frame.ground_truth,
        )

    def process_frame(self, frame: RadarFrame) -> FrameAnalysisResult:
        """Run DSP + Threshold Comparison Classification on any RadarFrame."""
        if frame.iq_cube is not None:
            return self._process_raw_iq(frame)
        return self._process_uart_tlv(frame)
