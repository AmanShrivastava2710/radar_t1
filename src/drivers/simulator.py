"""Backend C: Physics-based 77 GHz TI AWR1843BOOST synthetic FMCW radar simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.config import SPEED_OF_LIGHT, RadarParams
from src.drivers.base import RadarDriver, RadarFrame

# 8 virtual channels: (tx_idx, rx_idx)
# tx_idx in {0, 1} corresponds to TX1 (z=0), TX2 (z=lambda/2)
# rx_idx in {0, 1, 2, 3} corresponds to RX1..RX4 (x=0, lambda/2, lambda, 3*lambda/2)
_VIRTUAL_COORDS: List[Tuple[int, int]] = [
    (tx, rx) for tx in range(2) for rx in range(4)
]


@dataclass
class Scatterer:
    """Single point scatterer in room coordinates relative to radar."""

    range_m: float
    theta1_deg: float  # azimuth (-90..90 deg)
    height_abs_m: float  # height above floor (m)
    radial_vel_mps: float  # radial velocity (+ away, - toward)
    amplitude: float
    micro_amp_m: float = 0.0  # sinusoidal micro-displacement amplitude
    micro_freq_hz: float = 0.0  # sinusoidal frequency (breathing / fidget)
    phase_offset: float = 0.0


def _polar_to_xy(d: float, theta_deg: float) -> Tuple[float, float]:
    rad = math.radians(theta_deg)
    return d * math.sin(rad), d * math.cos(rad)


def _xy_to_polar(x: float, y: float) -> Tuple[float, float]:
    d = math.hypot(x, y)
    theta = math.degrees(math.atan2(x, max(y, 1e-6)))
    return d, theta


def _lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


@dataclass
class SequenceSegment:
    duration_s: float
    state: str
    zone: str
    xy_start: Tuple[float, float]
    xy_end: Tuple[float, float]
    height_m: float
    slight_motion: bool = False


def build_fig19_segments() -> List[SequenceSegment]:
    """Continuous 6-step room sequence matching Fig. 19 of He et al. (IEEE Access, 2025):
    Enter Door -> Walk -> Stand 10s -> Walk -> Sit in Chair 10s -> Walk -> Lie on Bed 10s -> Walk -> Exit Door.
    """
    door_entry = _polar_to_xy(3.60, -56.0)
    door_inner = _polar_to_xy(3.00, -45.0)
    stand_pos = _polar_to_xy(1.65, -2.0)
    chair_pos = _polar_to_xy(2.65, -18.0)
    bed_pos = _polar_to_xy(2.70, 38.0)

    return [
        SequenceSegment(3.0, "Coming in / out", "door", door_entry, door_inner, 1.66),
        SequenceSegment(3.0, "Walking", "open_space", door_inner, stand_pos, 1.66),
        SequenceSegment(10.0, "Standing", "open_space", stand_pos, stand_pos, 1.66),
        SequenceSegment(3.0, "Walking", "open_space", stand_pos, chair_pos, 1.66),
        SequenceSegment(10.0, "Sitting", "chair", chair_pos, chair_pos, 1.15, slight_motion=True),
        SequenceSegment(4.0, "Walking", "open_space", chair_pos, bed_pos, 1.66),
        SequenceSegment(10.0, "Lying", "bed", bed_pos, bed_pos, 0.62),
        SequenceSegment(5.0, "Walking", "open_space", bed_pos, door_inner, 1.66),
        SequenceSegment(3.0, "Coming in / out", "door", door_inner, door_entry, 1.66),
    ]


class SyntheticRadarSimulator(RadarDriver):
    """Simulates realistic 77 GHz AWR1843BOOST TDM-MIMO beat signals for all paper scenarios."""

    AVAILABLE_SCENARIOS = (
        "room_sequence_fig19",
        "tangential_walking",
        "case1_empty_chair",
        "case2_sitting_still",
        "case3_sitting_slight_motion",
        "case4_standing_still",
        "case5_standing_slight_motion",
        "case6_walking",
        "case7_fan_off",
        "case8_fan_on",
    )

    def __init__(
        self,
        scenario: str = "room_sequence_fig19",
        radar_params: Optional[RadarParams] = None,
        radar_height_m: float = 1.2,
        noise_std: float = 0.018,
        seed: int = 42,
        loop: bool = True,
    ) -> None:
        if scenario not in self.AVAILABLE_SCENARIOS:
            raise ValueError(
                f"Unknown scenario '{scenario}'. Choose from {self.AVAILABLE_SCENARIOS}"
            )
        self.scenario = scenario
        self.radar_params = radar_params or RadarParams()
        self.radar_height_m = radar_height_m
        self.noise_std = noise_std
        self.seed = seed
        self.loop = loop

        self._rng = np.random.default_rng(seed)
        self._frame_idx = 0
        self._fig19_segments = build_fig19_segments()
        self._fig19_total_s = sum(seg.duration_s for seg in self._fig19_segments)

        # Static room clutter (walls, empty chair, bed frame)
        self._static_clutter: List[Scatterer] = [
            Scatterer(2.65, -18.0, 0.45, 0.0, 1.15),  # chair frame
            Scatterer(2.70, 38.0, 0.45, 0.0, 1.35),   # bed frame
            Scatterer(4.35, -10.0, 1.20, 0.0, 1.60),  # rear wall
            Scatterer(4.20, 22.0, 1.20, 0.0, 1.40),   # rear wall right
            Scatterer(3.60, -52.0, 1.10, 0.0, 1.10),  # door frame
        ]

    def set_scenario(self, scenario: str) -> None:
        if scenario not in self.AVAILABLE_SCENARIOS:
            raise ValueError(f"Unknown scenario '{scenario}'")
        self.scenario = scenario
        self._frame_idx = 0

    def start(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._frame_idx = 0

    def stop(self) -> None:
        pass

    def _synthesize_cube(self, scatterers: List[Scatterer], frame_time_s: float) -> np.ndarray:
        p = self.radar_params
        num_vrx = p.num_virtual_rx
        m_loops = p.num_chirps_per_frame
        p_samples = p.num_adc_samples

        tau = np.arange(p_samples, dtype=np.float64) / p.sample_rate_hz  # (P,)
        m_idx = np.arange(m_loops, dtype=np.float64)  # (M,)
        lam = p.wavelength_m
        slope = p.slope_hz_per_s
        tc = p.slow_time_period_s

        cube = np.zeros((num_vrx, m_loops, p_samples), dtype=np.complex64)

        for sc in scatterers:
            d = max(0.3, sc.range_m)
            theta1_rad = math.radians(sc.theta1_deg)
            sin_theta1 = math.sin(theta1_rad)
            sin_theta2 = max(-0.98, min(0.98, (sc.height_abs_m - self.radar_height_m) / d))

            fb = 2.0 * slope * d / SPEED_OF_LIGHT
            fast_sig = np.exp(1j * 2.0 * np.pi * fb * tau)  # (P,)

            for vrx, (tx_idx, rx_idx) in enumerate(_VIRTUAL_COORDS[:num_vrx]):
                t_slow = frame_time_s + m_idx * tc + tx_idx * (tc / 2.0)  # (M,)
                disp = sc.radial_vel_mps * t_slow
                if sc.micro_amp_m > 0.0 and sc.micro_freq_hz > 0.0:
                    disp = disp + sc.micro_amp_m * np.sin(
                        2.0 * np.pi * sc.micro_freq_hz * t_slow + sc.phase_offset
                    )
                spatial_phase = np.pi * (rx_idx * sin_theta1 + tx_idx * sin_theta2)
                slow_sig = sc.amplitude * np.exp(
                    1j * (4.0 * np.pi * disp / lam + spatial_phase)
                )  # (M,)
                cube[vrx] += np.outer(slow_sig, fast_sig).astype(np.complex64)

        noise = (
            self._rng.normal(0.0, self.noise_std, size=cube.shape)
            + 1j * self._rng.normal(0.0, self.noise_std, size=cube.shape)
        ).astype(np.complex64)
        return cube + noise

    def _human_scatterers(
        self,
        d_m: float,
        theta1_deg: float,
        top_height_m: float,
        radial_vel_mps: float,
        is_moving: bool,
        slight_motion: bool,
    ) -> List[Scatterer]:
        """Build multi-part human torso + head + limb scatterer cluster."""
        # Stationary living human has breathing/micro-sway staying within ±Δv (~0.077 m/s)
        # so after static clutter subtraction, energy sits cleanly on ±Δv (Fig. 15(2)-(5)).
        if not is_moving:
            micro_amp = 0.0085 if slight_motion else 0.005
            micro_freq = 0.60 if slight_motion else 0.35
            return [
                Scatterer(
                    range_m=d_m,
                    theta1_deg=theta1_deg,
                    height_abs_m=top_height_m,
                    radial_vel_mps=0.028 if slight_motion else 0.024,
                    amplitude=0.95,
                    micro_amp_m=micro_amp,
                    micro_freq_hz=micro_freq,
                    phase_offset=0.4,
                ),
                Scatterer(
                    range_m=d_m + 0.04,
                    theta1_deg=theta1_deg + 0.5,
                    height_abs_m=max(0.4, top_height_m - 0.18),
                    radial_vel_mps=-0.024 if slight_motion else -0.020,
                    amplitude=0.75,
                    micro_amp_m=micro_amp * 0.8,
                    micro_freq_hz=micro_freq * 1.1,
                    phase_offset=1.6,
                ),
            ]

        # Moving human: dominant torso peak at radial_vel + coherent limb scatterers nearby
        return [
            Scatterer(
                range_m=d_m,
                theta1_deg=theta1_deg,
                height_abs_m=top_height_m,
                radial_vel_mps=radial_vel_mps,
                amplitude=1.35,
            ),
            Scatterer(
                range_m=d_m + 0.05,
                theta1_deg=theta1_deg,
                height_abs_m=max(0.5, top_height_m - 0.35),
                radial_vel_mps=radial_vel_mps * 0.82,
                amplitude=0.75,
            ),
            Scatterer(
                range_m=max(0.4, d_m - 0.06),
                theta1_deg=theta1_deg,
                height_abs_m=max(0.4, top_height_m - 0.55),
                radial_vel_mps=radial_vel_mps * 1.18,
                amplitude=0.45,
            ),
        ]

    def _build_scenario_frame(self, frame_idx: int) -> Tuple[List[Scatterer], Dict]:
        t = frame_idx / self.radar_params.frame_rate_hz
        scatterers = list(self._static_clutter)

        if self.scenario == "room_sequence_fig19":
            if self.loop:
                t_seq = t % self._fig19_total_s
            else:
                t_seq = min(t, self._fig19_total_s - 1e-4)

            elapsed = 0.0
            active_seg = self._fig19_segments[-1]
            local_u = 1.0
            for seg in self._fig19_segments:
                if t_seq < elapsed + seg.duration_s:
                    active_seg = seg
                    local_u = (t_seq - elapsed) / seg.duration_s
                    break
                elapsed += seg.duration_s

            x = _lerp(active_seg.xy_start[0], active_seg.xy_end[0], local_u)
            y = _lerp(active_seg.xy_start[1], active_seg.xy_end[1], local_u)
            d_m, theta_deg = _xy_to_polar(x, y)

            vx = (active_seg.xy_end[0] - active_seg.xy_start[0]) / active_seg.duration_s
            vy = (active_seg.xy_end[1] - active_seg.xy_start[1]) / active_seg.duration_s
            is_moving = math.hypot(vx, vy) > 0.05
            v_radial = (x * vx + y * vy) / max(d_m, 1e-6)
            if is_moving and abs(v_radial) < 0.25:
                # Ensure perceptible gait radial component when walking obliquely
                v_radial = math.copysign(0.45, v_radial if v_radial != 0 else 1.0)

            scatterers.extend(
                self._human_scatterers(
                    d_m=d_m,
                    theta1_deg=theta_deg,
                    top_height_m=active_seg.height_m,
                    radial_vel_mps=v_radial,
                    is_moving=is_moving,
                    slight_motion=active_seg.slight_motion,
                )
            )
            gt = {
                "scenario": self.scenario,
                "state": active_seg.state,
                "zone": active_seg.zone,
                "d0_m": d_m,
                "theta1_deg": theta_deg,
                "height_m": active_seg.height_m,
                "radial_vel_mps": v_radial if is_moving else 0.0,
                "is_clutter": False,
                "target_present": True,
            }
            return scatterers, gt

        if self.scenario == "tangential_walking":
            # Walk tangentially at constant radius d=2.4 m from -45 deg to +45 deg
            # Radial velocity = 0.0 m/s, angular rate = 3.0 deg/frame (>= 1 * delta_theta)
            cycle = (frame_idx % 60) / 30.0
            u = cycle if cycle <= 1.0 else 2.0 - cycle
            theta_deg = _lerp(-45.0, 45.0, u)
            d_m = 2.40
            # Pure tangential trajectory still includes tiny chest micro-motion (~0.03 m/s)
            # so target stays visible above clutter threshold while |v| <= delta_v
            scatterers.extend(
                self._human_scatterers(
                    d_m=d_m,
                    theta1_deg=theta_deg,
                    top_height_m=1.65,
                    radial_vel_mps=0.03,
                    is_moving=False,
                    slight_motion=False,
                )
            )
            gt = {
                "scenario": self.scenario,
                "state": "Walking",
                "zone": "open_space",
                "d0_m": d_m,
                "theta1_deg": theta_deg,
                "height_m": 1.65,
                "radial_vel_mps": 0.0,
                "is_clutter": False,
                "target_present": True,
            }
            return scatterers, gt

        if self.scenario in ("case1_empty_chair", "case7_fan_off"):
            gt = {
                "scenario": self.scenario,
                "state": "No target",
                "zone": "chair",
                "d0_m": 2.65,
                "theta1_deg": -18.0,
                "height_m": 0.0,
                "radial_vel_mps": 0.0,
                "is_clutter": False,
                "target_present": False,
            }
            return scatterers, gt

        if self.scenario in ("case2_sitting_still", "case3_sitting_slight_motion"):
            slight = self.scenario == "case3_sitting_slight_motion"
            scatterers.extend(
                self._human_scatterers(
                    d_m=2.65,
                    theta1_deg=-18.0,
                    top_height_m=1.15,
                    radial_vel_mps=0.0,
                    is_moving=False,
                    slight_motion=slight,
                )
            )
            gt = {
                "scenario": self.scenario,
                "state": "Sitting",
                "zone": "chair",
                "d0_m": 2.65,
                "theta1_deg": -18.0,
                "height_m": 1.15,
                "radial_vel_mps": 0.0,
                "is_clutter": False,
                "target_present": True,
            }
            return scatterers, gt

        if self.scenario in ("case4_standing_still", "case5_standing_slight_motion"):
            slight = self.scenario == "case5_standing_slight_motion"
            scatterers.extend(
                self._human_scatterers(
                    d_m=1.95,
                    theta1_deg=-8.0,
                    top_height_m=1.66,
                    radial_vel_mps=0.0,
                    is_moving=False,
                    slight_motion=slight,
                )
            )
            gt = {
                "scenario": self.scenario,
                "state": "Standing",
                "zone": "open_space",
                "d0_m": 1.95,
                "theta1_deg": -8.0,
                "height_m": 1.66,
                "radial_vel_mps": 0.0,
                "is_clutter": False,
                "target_present": True,
            }
            return scatterers, gt

        if self.scenario == "case6_walking":
            # Oscillate back and forth radially between 1.5 m and 3.5 m at ~0.85 m/s
            period = 4.8
            phase = (t % period) / period
            if phase < 0.5:
                u = phase * 2.0
                d_m = _lerp(1.5, 3.5, u)
                v_rad = 0.85
            else:
                u = (phase - 0.5) * 2.0
                d_m = _lerp(3.5, 1.5, u)
                v_rad = -0.85
            scatterers.extend(
                self._human_scatterers(
                    d_m=d_m,
                    theta1_deg=4.0,
                    top_height_m=1.66,
                    radial_vel_mps=v_rad,
                    is_moving=True,
                    slight_motion=False,
                )
            )
            gt = {
                "scenario": self.scenario,
                "state": "Walking",
                "zone": "open_space",
                "d0_m": d_m,
                "theta1_deg": 4.0,
                "height_m": 1.66,
                "radial_vel_mps": v_rad,
                "is_clutter": False,
                "target_present": True,
            }
            return scatterers, gt

        # case8_fan_on: spinning fan blades creating broadband symmetric multi-peak Doppler clutter
        fan_velocities = [
            -2.10, -1.72, -1.34, -0.95, -0.58, -0.24,
            0.22, 0.56, 0.94, 1.32, 1.70, 2.08,
        ]
        for idx, fv in enumerate(fan_velocities):
            amp = 0.72 + 0.18 * math.sin(idx * 1.3 + t * 4.0)
            scatterers.append(
                Scatterer(
                    range_m=2.65 + 0.02 * math.sin(idx),
                    theta1_deg=-18.0,
                    height_abs_m=0.88,
                    radial_vel_mps=fv,
                    amplitude=amp,
                )
            )
        gt = {
            "scenario": self.scenario,
            "state": "No target",
            "zone": "chair",
            "d0_m": 2.65,
            "theta1_deg": -18.0,
            "height_m": 0.88,
            "radial_vel_mps": 0.0,
            "is_clutter": True,
            "target_present": False,
        }
        return scatterers, gt

    def read_frame(self) -> Optional[RadarFrame]:
        if not self.loop and self.scenario == "room_sequence_fig19":
            total_frames = int(round(self._fig19_total_s * self.radar_params.frame_rate_hz))
            if self._frame_idx >= total_frames:
                return None

        idx = self._frame_idx
        t = idx / self.radar_params.frame_rate_hz
        scatterers, gt = self._build_scenario_frame(idx)
        cube = self._synthesize_cube(scatterers, t)
        self._frame_idx += 1
        return RadarFrame(
            frame_index=idx,
            timestamp=t,
            mode="simulator",
            iq_cube=cube,
            ground_truth=gt,
        )
