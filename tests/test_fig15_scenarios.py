"""Verification of all 8 velocity & clutter scenarios from Fig. 15 plus tangential walking."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import load_room_profile, parse_awr1843_cfg
from src.drivers.simulator import SyntheticRadarSimulator
from src.dsp.pipeline import RadarProcessingPipeline

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("scenario", "expected_state", "expected_vel_cls", "expected_clutter"),
    [
        ("case1_empty_chair", "No target", "N/A", False),
        ("case2_sitting_still", "Sitting", "Stationary", False),
        ("case3_sitting_slight_motion", "Sitting", "Stationary", False),
        ("case4_standing_still", "Standing", "Stationary", False),
        ("case5_standing_slight_motion", "Standing", "Stationary", False),
        ("case6_walking", "Walking", "Moving", False),
        ("case7_fan_off", "No target", "N/A", False),
        ("case8_fan_on", "No target", "N/A", True),
    ],
)
def test_fig15_eight_velocity_scenarios(
    scenario: str,
    expected_state: str,
    expected_vel_cls: str,
    expected_clutter: bool,
) -> None:
    params = parse_awr1843_cfg(ROOT / "configs" / "awr1843_indoor_motion.cfg")
    profile = load_room_profile(ROOT / "configs" / "room_profile.yaml")
    sim = SyntheticRadarSimulator(scenario=scenario, radar_params=params, loop=True)
    pipe = RadarProcessingPipeline(params, profile)
    sim.start()

    results = [pipe.process_frame(sim.read_frame()) for _ in range(25)]
    steady = results[5:]
    matches = sum(1 for r in steady if r.classification.smoothed_state == expected_state)
    assert matches / len(steady) >= 0.95
    assert all(r.classification.velocity_state == expected_vel_cls for r in steady)
    assert all(r.classification.is_clutter is expected_clutter for r in steady)


def test_tangential_walking_detected_via_angle_change() -> None:
    """When radial velocity ~ 0, |theta1(n) - theta1(n-1)| >= delta_theta flags Moving."""
    params = parse_awr1843_cfg(ROOT / "configs" / "awr1843_indoor_motion.cfg")
    profile = load_room_profile(ROOT / "configs" / "room_profile.yaml")
    sim = SyntheticRadarSimulator(scenario="tangential_walking", radar_params=params, loop=True)
    pipe = RadarProcessingPipeline(params, profile)
    sim.start()

    results = [pipe.process_frame(sim.read_frame()) for _ in range(25)]
    steady = results[5:]
    matches = sum(1 for r in steady if r.classification.smoothed_state == "Walking")
    assert matches / len(steady) >= 0.90
