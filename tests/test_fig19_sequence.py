"""Verification of the continuous 6-step Fig. 19 room sequence (>90% accuracy target)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from src.config import load_room_profile, parse_awr1843_cfg
from src.drivers.simulator import SyntheticRadarSimulator
from src.dsp.pipeline import RadarProcessingPipeline

ROOT = Path(__file__).resolve().parents[1]


def test_fig19_continuous_room_sequence_exceeds_90_percent() -> None:
    params = parse_awr1843_cfg(ROOT / "configs" / "awr1843_indoor_motion.cfg")
    profile = load_room_profile(ROOT / "configs" / "room_profile.yaml")
    sim = SyntheticRadarSimulator(scenario="room_sequence_fig19", radar_params=params, loop=False)
    pipe = RadarProcessingPipeline(params, profile)
    sim.start()

    total = 0
    correct = 0
    per_state_total: Counter[str] = Counter()
    per_state_correct: Counter[str] = Counter()

    while True:
        frame = sim.read_frame()
        if frame is None:
            break
        res = pipe.process_frame(frame)
        gt_state = frame.ground_truth["state"]
        pred_state = res.classification.smoothed_state
        total += 1
        per_state_total[gt_state] += 1
        if pred_state == gt_state:
            correct += 1
            per_state_correct[gt_state] += 1

    assert total == 510  # 51 seconds @ 10 Hz
    overall_acc = correct / total
    assert overall_acc > 0.90, f"Expected >90% accuracy, got {overall_acc:.3%}"

    for state in ("Coming in / out", "Walking", "Standing", "Sitting", "Lying"):
        state_acc = per_state_correct[state] / max(1, per_state_total[state])
        assert state_acc >= 0.80, f"State '{state}' accuracy too low: {state_acc:.3%}"
