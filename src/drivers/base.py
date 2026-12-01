"""Base interfaces and data structures for radar acquisition drivers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class RadarFrame:
    """Single radar frame produced by raw I/Q, UART TLV, or simulator drivers."""

    frame_index: int
    timestamp: float
    mode: str  # "raw_iq" | "uart_tlv" | "simulator"
    iq_cube: Optional[np.ndarray] = None  # complex, shape (num_virtual_rx, M, P)
    rd_map_tlv: Optional[np.ndarray] = None  # float, shape (num_range_bins, num_doppler_bins)
    az_el_heatmap_tlv: Optional[np.ndarray] = None  # complex, shape (num_range_bins, num_virtual_rx)
    detected_points: Optional[List[Dict[str, float]]] = None
    ground_truth: Optional[Dict[str, Any]] = field(default=None)


class RadarDriver(ABC):
    """Abstract interface for radar data acquisition backends."""

    @abstractmethod
    def start(self) -> None:
        """Initialize hardware or simulator stream."""

    @abstractmethod
    def stop(self) -> None:
        """Close ports, sockets, or file handles cleanly."""

    @abstractmethod
    def read_frame(self) -> Optional[RadarFrame]:
        """Return the next RadarFrame or None when stream ends."""

    def __enter__(self) -> "RadarDriver":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
