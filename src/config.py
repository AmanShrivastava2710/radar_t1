"""Configuration models and loaders for AWR1843BOOST chirp cfg and room profile."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

SPEED_OF_LIGHT = 299_792_458.0


@dataclass
class RadarParams:
    """Physical and chirp timing parameters parsed from a TI mmWave .cfg file."""

    start_freq_ghz: float = 77.0
    idle_time_us: float = 154.0
    adc_start_time_us: float = 6.0
    ramp_end_time_us: float = 42.0
    freq_slope_mhz_us: float = 62.5
    num_adc_samples: int = 128
    dig_out_sample_rate_ksps: float = 4000.0
    num_chirps_per_frame: int = 64  # loops per frame (M)
    frame_periodicity_ms: float = 100.0
    rx_channel_mask: int = 15
    tx_channel_mask: int = 3
    num_rx: int = 4
    num_tx: int = 2
    tx_order: List[int] = field(default_factory=lambda: [0, 1])

    @property
    def adc_sampling_duration_us(self) -> float:
        return (self.num_adc_samples / self.dig_out_sample_rate_ksps) * 1e3

    @property
    def bandwidth_hz(self) -> float:
        return self.freq_slope_mhz_us * 1e12 * (self.adc_sampling_duration_us * 1e-6)

    @property
    def center_freq_hz(self) -> float:
        return self.start_freq_ghz * 1e9 + self.bandwidth_hz / 2.0

    @property
    def wavelength_m(self) -> float:
        return SPEED_OF_LIGHT / self.center_freq_hz

    @property
    def range_resolution_m(self) -> float:
        return SPEED_OF_LIGHT / (2.0 * self.bandwidth_hz)

    @property
    def num_range_bins_fft(self) -> int:
        # Power-of-two FFT size matching num_adc_samples
        n = 1
        while n < self.num_adc_samples:
            n *= 2
        return n

    @property
    def num_range_bins(self) -> int:
        # 64 bins cover ~4.8 m (matching paper's 4.736 m indoor range)
        return min(self.num_range_bins_fft, max(1, self.num_adc_samples // 2))

    @property
    def max_range_m(self) -> float:
        return self.num_range_bins * self.range_resolution_m

    @property
    def single_chirp_duration_s(self) -> float:
        return (self.idle_time_us + self.ramp_end_time_us) * 1e-6

    @property
    def slow_time_period_s(self) -> float:
        return self.num_tx * self.single_chirp_duration_s

    @property
    def max_velocity_mps(self) -> float:
        return self.wavelength_m / (4.0 * self.slow_time_period_s)

    @property
    def velocity_resolution_mps(self) -> float:
        return self.wavelength_m / (2.0 * self.num_chirps_per_frame * self.slow_time_period_s)

    @property
    def frame_rate_hz(self) -> float:
        return 1000.0 / self.frame_periodicity_ms

    @property
    def num_virtual_rx(self) -> int:
        return self.num_tx * self.num_rx

    @property
    def sample_rate_hz(self) -> float:
        return self.dig_out_sample_rate_ksps * 1e3

    @property
    def slope_hz_per_s(self) -> float:
        return self.freq_slope_mhz_us * 1e12


@dataclass
class DSPConfig:
    height_m: float = 1.2
    max_range_m: float = 4.8
    min_valid_range_m: float = 0.25
    window: str = "hann"
    angle_step_deg: float = 2.0
    use_exact_phase_shift: bool = True
    use_4rx_azimuth: bool = False
    tdm_doppler_comp: bool = True
    range_window_L: int = 3
    velocity_window_H: int = 20


@dataclass
class SubjectConfig:
    height_cm: float = 170.0
    chair_height_cm: float = 45.0

    @property
    def height_threshold_m(self) -> float:
        """Paper Section IV-E: T_height = H_chair + 0.53 * H_subject."""
        return (self.chair_height_cm + 0.53 * self.height_cm) / 100.0


@dataclass
class ClassifierConfig:
    smoothing_window: int = 5
    angle_change_threshold_deg: float = 2.0
    velocity_threshold_scale: float = 1.05
    min_peak_snr_db: float = 9.0
    min_peak_amplitude: float = 0.05
    clutter_spread_ratio_threshold: float = 0.25
    clutter_peak_count_threshold: int = 6


@dataclass
class RoomGeometry:
    width_m: float = 5.8
    depth_m: float = 4.5


@dataclass
class PolarZone:
    d_min: float
    d_max: float
    theta_min: float
    theta_max: float

    def contains(self, d_m: float, theta_deg: float) -> bool:
        return (
            self.d_min <= d_m <= self.d_max
            and self.theta_min <= theta_deg <= self.theta_max
        )


@dataclass
class RoomProfile:
    radar: DSPConfig = field(default_factory=DSPConfig)
    subject: SubjectConfig = field(default_factory=SubjectConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    room: RoomGeometry = field(default_factory=RoomGeometry)
    furniture_zones: Dict[str, PolarZone] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "radar": asdict(self.radar),
            "subject": asdict(self.subject),
            "classifier": asdict(self.classifier),
            "room": asdict(self.room),
            "furniture_zones": {
                name: asdict(zone) for name, zone in self.furniture_zones.items()
            },
        }


def _popcount(mask: int) -> int:
    return bin(mask).count("1")


def parse_awr1843_cfg(path: str | Path) -> RadarParams:
    """Parse a TI mmWave SDK .cfg file into RadarParams."""
    cfg_path = Path(path)
    params = RadarParams()
    chirp_tx_masks: List[Tuple[int, int, int]] = []

    with cfg_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("%"):
                continue
            tokens = line.split()
            cmd = tokens[0]
            args = tokens[1:]

            if cmd == "channelCfg" and len(args) >= 2:
                params.rx_channel_mask = int(args[0])
                params.tx_channel_mask = int(args[1])
                params.num_rx = max(1, _popcount(params.rx_channel_mask))
                params.num_tx = max(1, _popcount(params.tx_channel_mask))
            elif cmd == "profileCfg" and len(args) >= 11:
                params.start_freq_ghz = float(args[1])
                params.idle_time_us = float(args[2])
                params.adc_start_time_us = float(args[3])
                params.ramp_end_time_us = float(args[4])
                params.freq_slope_mhz_us = float(args[7])
                params.num_adc_samples = int(args[9])
                params.dig_out_sample_rate_ksps = float(args[10])
            elif cmd == "chirpCfg" and len(args) >= 8:
                start_idx = int(args[0])
                end_idx = int(args[1])
                tx_mask = int(args[7])
                chirp_tx_masks.append((start_idx, end_idx, tx_mask))
            elif cmd == "frameCfg" and len(args) >= 5:
                chirp_start = int(args[0])
                chirp_end = int(args[1])
                params.num_chirps_per_frame = int(args[2])
                params.frame_periodicity_ms = float(args[4])
                chirps_per_loop = chirp_end - chirp_start + 1
                if chirps_per_loop > 0:
                    params.num_tx = chirps_per_loop

    if chirp_tx_masks:
        tx_order: List[int] = []
        for start_idx, end_idx, tx_mask in sorted(chirp_tx_masks, key=lambda item: item[0]):
            for _ in range(start_idx, end_idx + 1):
                if tx_mask & 1:
                    tx_order.append(0)
                elif tx_mask & 2:
                    tx_order.append(1)
                elif tx_mask & 4:
                    tx_order.append(2)
        if tx_order:
            params.tx_order = tx_order

    return params


def load_room_profile(path: str | Path) -> RoomProfile:
    """Load room geometry, furniture polar zones, subject, and DSP/classifier settings."""
    profile_path = Path(path)
    with profile_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    radar_cfg = DSPConfig(**raw.get("radar", {}))
    subject_cfg = SubjectConfig(**raw.get("subject", {}))
    classifier_cfg = ClassifierConfig(**raw.get("classifier", {}))
    room_cfg = RoomGeometry(**raw.get("room", {}))

    zones: Dict[str, PolarZone] = {}
    for name, zdata in (raw.get("furniture_zones") or {}).items():
        zones[str(name)] = PolarZone(
            d_min=float(zdata["d_min"]),
            d_max=float(zdata["d_max"]),
            theta_min=float(zdata["theta_min"]),
            theta_max=float(zdata["theta_max"]),
        )

    return RoomProfile(
        radar=radar_cfg,
        subject=subject_cfg,
        classifier=classifier_cfg,
        room=room_cfg,
        furniture_zones=zones,
    )


def save_room_profile(profile: RoomProfile, path: str | Path) -> None:
    """Persist RoomProfile back to YAML."""
    profile_path = Path(path)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    with profile_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(profile.to_dict(), fh, sort_keys=False, default_flow_style=False)
