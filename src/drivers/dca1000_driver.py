"""Backend A: DCA1000EVM raw LVDS I/Q ADC driver (binary file replay & UDP stream)."""

from __future__ import annotations

import socket
import struct
import time
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.config import RadarParams
from src.drivers.base import RadarDriver, RadarFrame

DCA1000_HEADER_SIZE = 10
DCA1000_DEFAULT_HOST = "192.168.33.30"
DCA1000_DEFAULT_PORT = 4098


def unpack_dca1000_raw_bytes(
    raw_bytes: bytes,
    num_adc_samples: int = 128,
    num_chirps_per_loop: int = 2,
    num_loops: int = 64,
    num_rx: int = 4,
    lvds_format: str = "iiqq",
    interleaved: bool = False,
) -> np.ndarray:
    """Unpack 16-bit complex LVDS bytes from DCA1000EVM into radar cubes.

    Returns complex64 array of shape:
        (num_frames, num_virtual_rx, num_loops, num_adc_samples)
    where num_virtual_rx = num_chirps_per_loop * num_rx (ordered TX1 RX1..4, TX2 RX1..4).
    """
    int16_per_frame = num_loops * num_chirps_per_loop * num_rx * num_adc_samples * 2
    bytes_per_frame = int16_per_frame * 2
    if bytes_per_frame <= 0:
        raise ValueError("Frame byte size must be positive.")

    num_frames = len(raw_bytes) // bytes_per_frame
    if num_frames == 0:
        return np.empty(
            (0, num_chirps_per_loop * num_rx, num_loops, num_adc_samples),
            dtype=np.complex64,
        )

    usable = raw_bytes[: num_frames * bytes_per_frame]
    raw_i16 = np.frombuffer(usable, dtype="<i2")

    fmt = lvds_format.lower()
    if fmt == "iiqq":
        if raw_i16.size % 4 != 0:
            raise ValueError("LVDS iiqq stream int16 count must be divisible by 4.")
        reshaped = raw_i16.reshape(-1, 4)
        imag = np.empty((reshaped.shape[0], 2), dtype=np.float32)
        real = np.empty((reshaped.shape[0], 2), dtype=np.float32)
        real[:, 0] = reshaped[:, 0]
        real[:, 1] = reshaped[:, 1]
        imag[:, 0] = reshaped[:, 2]
        imag[:, 1] = reshaped[:, 3]
        iq_flat = (real.ravel() + 1j * imag.ravel()).astype(np.complex64)
    elif fmt == "iqiq":
        reshaped = raw_i16.reshape(-1, 2)
        iq_flat = (reshaped[:, 0].astype(np.float32) + 1j * reshaped[:, 1].astype(np.float32)).astype(
            np.complex64
        )
    else:
        raise ValueError(f"Unsupported lvds_format '{lvds_format}'. Expected 'iiqq' or 'iqiq'.")

    if interleaved:
        # (frame, loop, tx, adc_sample, rx) -> (frame, tx, rx, loop, adc_sample)
        cubes = iq_flat.reshape(
            num_frames, num_loops, num_chirps_per_loop, num_adc_samples, num_rx
        )
        cubes = cubes.transpose(0, 2, 4, 1, 3)
    else:
        # Non-interleaved (adcbufCfg -1 0 1 1 1): (frame, loop, tx, rx, adc_sample)
        cubes = iq_flat.reshape(
            num_frames, num_loops, num_chirps_per_loop, num_rx, num_adc_samples
        )
        cubes = cubes.transpose(0, 2, 3, 1, 4)

    return np.ascontiguousarray(
        cubes.reshape(num_frames, num_chirps_per_loop * num_rx, num_loops, num_adc_samples)
    )


def pack_dca1000_raw_bytes(
    iq_frames: np.ndarray,
    lvds_format: str = "iiqq",
    interleaved: bool = False,
    num_tx: int = 2,
    num_rx: int = 4,
) -> bytes:
    """Pack complex radar cubes `(num_frames, num_virtual_rx, num_loops, num_adc_samples)`
    into 16-bit little-endian DCA1000 LVDS bytes (inverse of `unpack_dca1000_raw_bytes`).
    """
    if iq_frames.ndim == 3:
        iq_frames = iq_frames[np.newaxis, ...]
    num_frames, num_vrx, num_loops, num_adc = iq_frames.shape
    if num_vrx != num_tx * num_rx:
        raise ValueError(f"Expected {num_tx * num_rx} virtual RX channels, got {num_vrx}.")

    cubes = iq_frames.reshape(num_frames, num_tx, num_rx, num_loops, num_adc)
    if interleaved:
        ordered = cubes.transpose(0, 3, 1, 4, 2).ravel()
    else:
        ordered = cubes.transpose(0, 3, 1, 2, 4).ravel()

    real_i16 = np.rint(np.real(ordered)).astype("<i2")
    imag_i16 = np.rint(np.imag(ordered)).astype("<i2")

    fmt = lvds_format.lower()
    if fmt == "iiqq":
        if ordered.size % 2 != 0:
            raise ValueError("Sample count must be even for iiqq packing.")
        out = np.empty((ordered.size // 2, 4), dtype="<i2")
        out[:, 0] = real_i16[0::2]
        out[:, 1] = real_i16[1::2]
        out[:, 2] = imag_i16[0::2]
        out[:, 3] = imag_i16[1::2]
        return out.tobytes()
    if fmt == "iqiq":
        out = np.empty((ordered.size, 2), dtype="<i2")
        out[:, 0] = real_i16
        out[:, 1] = imag_i16
        return out.tobytes()
    raise ValueError(f"Unsupported lvds_format '{lvds_format}'. Expected 'iiqq' or 'iqiq'.")


def parse_dca1000_udp_packet(packet: bytes) -> Tuple[int, int, bytes]:
    """Decode a single DCA1000EVM UDP packet: `(seq_num, byte_count, payload)`."""
    if len(packet) <= DCA1000_HEADER_SIZE:
        raise ValueError("DCA1000 UDP packet shorter than 10-byte header.")
    seq_num = struct.unpack_from("<I", packet, 0)[0]
    byte_count = int.from_bytes(packet[4:10], byteorder="little", signed=False)
    return seq_num, byte_count, packet[DCA1000_HEADER_SIZE:]


def reassemble_dca1000_udp_packets(
    packets: Iterable[bytes],
    num_adc_samples: int = 128,
    num_chirps_per_loop: int = 2,
    num_loops: int = 64,
    num_rx: int = 4,
    lvds_format: str = "iiqq",
    interleaved: bool = False,
) -> np.ndarray:
    """Reassemble an ordered or partially dropped stream of DCA1000 UDP packets into frames."""
    bytes_per_frame = num_loops * num_chirps_per_loop * num_rx * num_adc_samples * 4
    decoded: List[Tuple[int, int, bytes]] = [parse_dca1000_udp_packet(pkt) for pkt in packets]
    if not decoded:
        return np.empty(
            (0, num_chirps_per_loop * num_rx, num_loops, num_adc_samples),
            dtype=np.complex64,
        )

    decoded.sort(key=lambda item: item[0])
    base_offset = decoded[0][1]
    max_end = max(offset - base_offset + len(payload) for _, offset, payload in decoded)
    total_frames = max_end // bytes_per_frame
    if total_frames == 0:
        return np.empty(
            (0, num_chirps_per_loop * num_rx, num_loops, num_adc_samples),
            dtype=np.complex64,
        )

    buf = bytearray(total_frames * bytes_per_frame)
    for _, offset, payload in decoded:
        rel = offset - base_offset
        if rel < 0 or rel >= len(buf):
            continue
        end = min(len(buf), rel + len(payload))
        buf[rel:end] = payload[: end - rel]

    return unpack_dca1000_raw_bytes(
        bytes(buf),
        num_adc_samples=num_adc_samples,
        num_chirps_per_loop=num_chirps_per_loop,
        num_loops=num_loops,
        num_rx=num_rx,
        lvds_format=lvds_format,
        interleaved=interleaved,
    )


class DCA1000FileDriver(RadarDriver):
    """Replay recorded DCA1000EVM raw ADC binary captures frame by frame."""

    def __init__(
        self,
        bin_path: str | Path,
        radar_params: Optional[RadarParams] = None,
        lvds_format: str = "iiqq",
        interleaved: bool = False,
        loop: bool = False,
    ) -> None:
        self.bin_path = Path(bin_path)
        self.radar_params = radar_params or RadarParams()
        self.lvds_format = lvds_format
        self.interleaved = interleaved
        self.loop = loop

        self._fh = None
        self._frame_idx = 0
        self._bytes_per_frame = (
            self.radar_params.num_chirps_per_frame
            * self.radar_params.num_tx
            * self.radar_params.num_rx
            * self.radar_params.num_adc_samples
            * 4
        )

    def start(self) -> None:
        self._fh = self.bin_path.open("rb")
        self._frame_idx = 0

    def stop(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def read_frame(self) -> Optional[RadarFrame]:
        if self._fh is None:
            self.start()
        assert self._fh is not None

        raw = self._fh.read(self._bytes_per_frame)
        if len(raw) < self._bytes_per_frame:
            if self.loop and self._frame_idx > 0:
                self._fh.seek(0)
                raw = self._fh.read(self._bytes_per_frame)
            if len(raw) < self._bytes_per_frame:
                return None

        cube = unpack_dca1000_raw_bytes(
            raw,
            num_adc_samples=self.radar_params.num_adc_samples,
            num_chirps_per_loop=self.radar_params.num_tx,
            num_loops=self.radar_params.num_chirps_per_frame,
            num_rx=self.radar_params.num_rx,
            lvds_format=self.lvds_format,
            interleaved=self.interleaved,
        )[0]

        idx = self._frame_idx
        self._frame_idx += 1
        return RadarFrame(
            frame_index=idx,
            timestamp=idx / self.radar_params.frame_rate_hz,
            mode="raw_iq",
            iq_cube=cube,
        )


class DCA1000UDPDriver(RadarDriver):
    """Real-time UDP capture driver for TI DCA1000EVM (192.168.33.30:4098)."""

    def __init__(
        self,
        host: str = DCA1000_DEFAULT_HOST,
        port: int = DCA1000_DEFAULT_PORT,
        radar_params: Optional[RadarParams] = None,
        lvds_format: str = "iiqq",
        interleaved: bool = False,
        timeout_s: float = 0.5,
    ) -> None:
        self.host = host
        self.port = port
        self.radar_params = radar_params or RadarParams()
        self.lvds_format = lvds_format
        self.interleaved = interleaved
        self.timeout_s = timeout_s

        self._sock: Optional[socket.socket] = None
        self._frame_idx = 0
        self._bytes_per_frame = (
            self.radar_params.num_chirps_per_frame
            * self.radar_params.num_tx
            * self.radar_params.num_rx
            * self.radar_params.num_adc_samples
            * 4
        )
        self._frame_buf = bytearray(self._bytes_per_frame)
        self._base_byte_count: Optional[int] = None
        self._written_in_frame = 0
        self._carry_packets: List[Tuple[int, bytes]] = []

    def start(self) -> None:
        if self._sock is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        sock.settimeout(self.timeout_s)
        sock.bind((self.host, self.port))
        self._sock = sock
        self._frame_idx = 0
        self._base_byte_count = None
        self._frame_buf = bytearray(self._bytes_per_frame)
        self._written_in_frame = 0
        self._carry_packets.clear()

    def stop(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def _consume_packet(self, byte_count: int, payload: bytes) -> Optional[np.ndarray]:
        if self._base_byte_count is None:
            self._base_byte_count = byte_count
        rel = byte_count - self._base_byte_count
        if rel < 0:
            return None

        if rel < self._bytes_per_frame:
            end = min(self._bytes_per_frame, rel + len(payload))
            self._frame_buf[rel:end] = payload[: end - rel]
            self._written_in_frame = max(self._written_in_frame, end)
            overflow_start = end - rel
            if overflow_start < len(payload):
                self._carry_packets.append(
                    (self._base_byte_count + self._bytes_per_frame, payload[overflow_start:])
                )
            if self._written_in_frame >= self._bytes_per_frame:
                return self._finalize_frame()
            return None

        # Packet belongs to next frame -> emit current frame (with zero-filled tail if needed)
        self._carry_packets.append((byte_count, payload))
        return self._finalize_frame()

    def _finalize_frame(self) -> np.ndarray:
        frame_bytes = bytes(self._frame_buf)
        assert self._base_byte_count is not None
        self._base_byte_count += self._bytes_per_frame
        self._frame_buf = bytearray(self._bytes_per_frame)
        self._written_in_frame = 0

        pending = self._carry_packets
        self._carry_packets = []
        for bc, pl in pending:
            rel = bc - self._base_byte_count
            if 0 <= rel < self._bytes_per_frame:
                end = min(self._bytes_per_frame, rel + len(pl))
                self._frame_buf[rel:end] = pl[: end - rel]
                self._written_in_frame = max(self._written_in_frame, end)

        return unpack_dca1000_raw_bytes(
            frame_bytes,
            num_adc_samples=self.radar_params.num_adc_samples,
            num_chirps_per_loop=self.radar_params.num_tx,
            num_loops=self.radar_params.num_chirps_per_frame,
            num_rx=self.radar_params.num_rx,
            lvds_format=self.lvds_format,
            interleaved=self.interleaved,
        )[0]

    def read_frame(self) -> Optional[RadarFrame]:
        if self._sock is None:
            self.start()
        assert self._sock is not None

        deadline = time.monotonic() + max(self.timeout_s, 0.25)
        while time.monotonic() < deadline:
            try:
                pkt, _ = self._sock.recvfrom(2048)
            except socket.timeout:
                return None
            if len(pkt) <= DCA1000_HEADER_SIZE:
                continue
            _, byte_count, payload = parse_dca1000_udp_packet(pkt)
            cube = self._consume_packet(byte_count, payload)
            if cube is not None:
                idx = self._frame_idx
                self._frame_idx += 1
                return RadarFrame(
                    frame_index=idx,
                    timestamp=time.monotonic(),
                    mode="raw_iq",
                    iq_cube=cube,
                )
        return None
