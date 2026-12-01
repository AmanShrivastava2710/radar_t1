"""Three-stage threshold-comparison motion classifier (Section IV-E, Figs. 12-14, Table 1)."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Optional

from src.config import RoomProfile


@dataclass
class ClassificationResult:
    """Output of the three-stage threshold classifier for one frame."""

    raw_state: str
    smoothed_state: str
    velocity_state: str  # "Moving" | "Stationary" | "N/A"
    height_state: str  # "High posture" | "Low posture" | "N/A"
    zone: str  # "door" | "chair" | "bed" | "open_space"
    target_present: bool
    is_clutter: bool
    height_threshold_m: float
    velocity_threshold_mps: float


class MotionStateClassifier:
    """Threshold-comparison classifier combining velocity, height, and furniture polar zones."""

    def __init__(self, profile: RoomProfile) -> None:
        self.profile = profile
        self._prev_theta1_deg: Optional[float] = None
        self._last_valid_state: str = "Standing"
        self._history: Deque[str] = deque(
            maxlen=max(1, int(profile.classifier.smoothing_window))
        )

    def reset(self) -> None:
        self._prev_theta1_deg = None
        self._last_valid_state = "Standing"
        self._history.clear()

    def update_profile(self, profile: RoomProfile) -> None:
        old_win = self._history.maxlen
        new_win = max(1, int(profile.classifier.smoothing_window))
        self.profile = profile
        if new_win != old_win:
            self._history = deque(list(self._history)[-new_win:], maxlen=new_win)

    def match_zone(self, d0_m: float, theta1_deg: float) -> str:
        """Identify furniture zone from polar coordinates `(d0, theta1)` (Section IV-D)."""
        for name in ("door", "chair", "bed"):
            zone = self.profile.furniture_zones.get(name)
            if zone is not None and zone.contains(d0_m, theta1_deg):
                return name
        for name, zone in self.profile.furniture_zones.items():
            if zone.contains(d0_m, theta1_deg):
                return name
        return "open_space"

    def _apply_smoothing(self, raw_state: str) -> str:
        self._history.append(raw_state)
        counts = Counter(self._history)
        max_freq = max(counts.values())
        tied = {state for state, cnt in counts.items() if cnt == max_freq}
        if len(tied) == 1:
            return next(iter(tied))
        # Break ties in favor of the most recently observed state
        for state in reversed(self._history):
            if state in tied:
                return state
        return raw_state

    def classify(
        self,
        v_mps: float,
        h_m: float,
        d0_m: float,
        theta1_deg: float,
        velocity_resolution_mps: float,
        target_present: bool = True,
        is_clutter: bool = False,
    ) -> ClassificationResult:
        """Execute Stage 1 (Velocity), Stage 2 (Height), Stage 3 (Zone + Table 1) classification.

        Note on Stage 1 (Fig. 12): Per the flowchart in Fig. 12 and Section IV-E, a target is
        classified as Moving if `|v(n)| > Δv` OR `|θ1(n) - θ1(n-1)| >= Δθ` so that both radial
        motion and zero-radial-velocity tangential motion are recognized.
        """
        v_thresh = velocity_resolution_mps * self.profile.classifier.velocity_threshold_scale
        h_thresh = self.profile.subject.height_threshold_m
        zone = self.match_zone(d0_m, theta1_deg)

        if not target_present or is_clutter:
            raw_state = "No target"
            smoothed = self._apply_smoothing(raw_state)
            self._prev_theta1_deg = None
            return ClassificationResult(
                raw_state=raw_state,
                smoothed_state=smoothed,
                velocity_state="N/A",
                height_state="N/A",
                zone=zone,
                target_present=target_present,
                is_clutter=is_clutter,
                height_threshold_m=h_thresh,
                velocity_threshold_mps=v_thresh,
            )

        # Stage 1: Velocity classification (Fig. 12)
        radial_moving = abs(v_mps) > v_thresh
        tangential_moving = False
        if self._prev_theta1_deg is not None:
            tangential_moving = (
                abs(theta1_deg - self._prev_theta1_deg)
                >= self.profile.classifier.angle_change_threshold_deg
            )
        self._prev_theta1_deg = theta1_deg
        velocity_state = "Moving" if (radial_moving or tangential_moving) else "Stationary"

        # Stage 2: Height classification (Fig. 13)
        height_state = "High posture" if h_m > h_thresh else "Low posture"

        # Stage 3: Table 1 & Fig. 14 correlation mapping
        if height_state == "High posture" and velocity_state == "Moving":
            raw_state = "Coming in / out" if zone == "door" else "Walking"
        elif height_state == "High posture" and velocity_state == "Stationary":
            raw_state = "Standing"
        elif height_state == "Low posture" and velocity_state == "Stationary":
            if zone == "chair":
                raw_state = "Sitting"
            elif zone == "bed":
                raw_state = "Lying"
            else:
                # Blank Table 1 cells during brief transition between postures
                raw_state = self._last_valid_state
        else:
            # Low posture + Moving (e.g., sitting down / standing up transition)
            raw_state = "Walking"

        if raw_state != "No target":
            self._last_valid_state = raw_state

        smoothed = self._apply_smoothing(raw_state)
        return ClassificationResult(
            raw_state=raw_state,
            smoothed_state=smoothed,
            velocity_state=velocity_state,
            height_state=height_state,
            zone=zone,
            target_present=True,
            is_clutter=False,
            height_threshold_m=h_thresh,
            velocity_threshold_mps=v_thresh,
        )
