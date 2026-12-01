"""Backend B: Standalone TI AWR1843BOOST USB-UART CLI & TLV Data Parser."""

from __future__ import annotations

import logging
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import serial

from src.config import RadarParams
from src.drivers.base import RadarDriver, RadarFrame

logger = logging.getLogger(__name__)
CLI_PROMPT = "mmwDemo:/>"

MMWAVE_MAGIC_WORD = b"\x02\x01\x04\x03\x06\x05\x08\x07"
HEADER_STRUCT = struct.Struct("<8s8I")
TLV_HEADER_STRUCT = struct.Struct("<2I")

TLV_DETECTED_POINTS = 1
TLV_RANGE_PROFILE = 2
TLV_NOISE_PROFILE = 3
TLV_AZIMUT_STATIC_HEAT_MAP = 4
TLV_RANGE_DOPPLER_HEAT_MAP = 5
TLV_STATS = 6
TLV_DETECTED_POINTS_SIDE_INFO = 7
TLV_AZIMUTH_ELEVATION_STATIC_HEAT_MAP = 8


def build_uart_packet(
    frame_number: int,
    detected_points: Optional[Sequence[Dict[str, float]]] = None,
    rd_heatmap: Optional[np.ndarray] = None,
    az_el_heatmap: Optional[np.ndarray] = None,
    az_heatmap: Optional[np.ndarray] = None,
    rd_is_fftshifted: bool = False,
) -> bytes:
    """Serialize radar outputs into a TI mmWave SDK 3.x UART TLV packet (for testing/replay)."""
    tlvs: List[bytes] = []
    pts = list(detected_points or [])

    if pts:
        pt_payload = b"".join(
            struct.pack(
                "<4f",
                float(p.get("x", 0.0)),
                float(p.get("y", 0.0)),
                float(p.get("z", 0.0)),
                float(p.get("v", p.get("doppler", 0.0))),
            )
            for p in pts
        )
        tlvs.append(TLV_HEADER_STRUCT.pack(TLV_DETECTED_POINTS, len(pt_payload)) + pt_payload)

        if any("snr" in p or "noise" in p for p in pts):
            side_payload = b"".join(
                struct.pack(
                    "<2h",
                    int(round(float(p.get("snr", 15.0)) * 10.0)),
                    int(round(float(p.get("noise", 5.0)) * 10.0)),
                )
                for p in pts
            )
            tlvs.append(
                TLV_HEADER_STRUCT.pack(TLV_DETECTED_POINTS_SIDE_INFO, len(side_payload))
                + side_payload
            )

    if rd_heatmap is not None:
        rd_arr = np.asarray(rd_heatmap)
        if rd_is_fftshifted:
            rd_arr = np.fft.ifftshift(rd_arr, axes=1)
        rd_u16 = np.clip(np.rint(rd_arr), 0, 65535).astype("<u2")
        rd_payload = rd_u16.tobytes()
        tlvs.append(
            TLV_HEADER_STRUCT.pack(TLV_RANGE_DOPPLER_HEAT_MAP, len(rd_payload)) + rd_payload
        )

    if az_el_heatmap is not None:
        az_arr = np.asarray(az_el_heatmap, dtype=np.complex64).ravel()
        cmplx = np.empty((az_arr.size, 2), dtype="<i2")
        cmplx[:, 0] = np.rint(np.imag(az_arr)).astype("<i2")
        cmplx[:, 1] = np.rint(np.real(az_arr)).astype("<i2")
        az_payload = cmplx.tobytes()
        tlvs.append(
            TLV_HEADER_STRUCT.pack(TLV_AZIMUTH_ELEVATION_STATIC_HEAT_MAP, len(az_payload))
            + az_payload
        )

    if az_heatmap is not None:
        az_arr = np.asarray(az_heatmap, dtype=np.complex64).ravel()
        cmplx = np.empty((az_arr.size, 2), dtype="<i2")
        cmplx[:, 0] = np.rint(np.imag(az_arr)).astype("<i2")
        cmplx[:, 1] = np.rint(np.real(az_arr)).astype("<i2")
        az_payload = cmplx.tobytes()
        tlvs.append(
            TLV_HEADER_STRUCT.pack(TLV_AZIMUT_STATIC_HEAT_MAP, len(az_payload)) + az_payload
        )

    body = b"".join(tlvs)
    total_len = HEADER_STRUCT.size + len(body)
    # TI packets are padded to 32-byte multiples
    pad_len = (-total_len) % 32
    total_len += pad_len
    header = HEADER_STRUCT.pack(
        MMWAVE_MAGIC_WORD,
        0x03060000,
        total_len,
        0xA1843,
        frame_number,
        frame_number * 100_000,
        len(pts),
        len(tlvs),
        0,
    )
    return header + body + (b"\x00" * pad_len)


def parse_uart_packet(
    buffer: bytes,
    num_range_bins: int = 64,
    num_doppler_bins: int = 64,
    num_virtual_rx: int = 8,
    rd_is_fftshifted: bool = False,
) -> Tuple[Optional[RadarFrame], bytes]:
    """Scan `buffer` for the next valid mmWave SDK UART packet.

    Returns `(frame_or_none, remaining_buffer)`.
    """
    magic_idx = buffer.find(MMWAVE_MAGIC_WORD)
    if magic_idx < 0:
        keep = min(len(buffer), len(MMWAVE_MAGIC_WORD) - 1)
        return None, buffer[-keep:] if keep else b""

    if magic_idx > 0:
        buffer = buffer[magic_idx:]

    if len(buffer) < HEADER_STRUCT.size:
        return None, buffer

    (
        _magic,
        _version,
        total_packet_len,
        _platform,
        frame_number,
        _cpu_cycles,
        num_detected_obj,
        num_tlvs,
        _subframe_num,
    ) = HEADER_STRUCT.unpack_from(buffer, 0)

    if total_packet_len < HEADER_STRUCT.size or total_packet_len > 256_000:
        # Corrupt header -> advance past magic word and keep searching
        return None, buffer[len(MMWAVE_MAGIC_WORD) :]

    if len(buffer) < total_packet_len:
        return None, buffer

    packet = buffer[:total_packet_len]
    remaining = buffer[total_packet_len:]

    offset = HEADER_STRUCT.size
    detected_points: List[Dict[str, float]] = []
    side_info: List[Tuple[float, float]] = []
    rd_map_tlv: Optional[np.ndarray] = None
    az_el_heatmap_tlv: Optional[np.ndarray] = None

    for _ in range(num_tlvs):
        if offset + TLV_HEADER_STRUCT.size > total_packet_len:
            break
        tlv_type, tlv_len = TLV_HEADER_STRUCT.unpack_from(packet, offset)
        offset += TLV_HEADER_STRUCT.size
        if tlv_len > total_packet_len - offset:
            break
        payload = packet[offset : offset + tlv_len]
        offset += tlv_len

        if tlv_type == TLV_DETECTED_POINTS:
            count = min(num_detected_obj, len(payload) // 16)
            for i in range(count):
                x, y, z, doppler = struct.unpack_from("<4f", payload, i * 16)
                detected_points.append(
                    {"x": float(x), "y": float(y), "z": float(z), "v": float(doppler)}
                )

        elif tlv_type == TLV_DETECTED_POINTS_SIDE_INFO:
            count = len(payload) // 4
            for i in range(count):
                snr_raw, noise_raw = struct.unpack_from("<2h", payload, i * 4)
                side_info.append((snr_raw / 10.0, noise_raw / 10.0))

        elif tlv_type == TLV_RANGE_DOPPLER_HEAT_MAP:
            arr = np.frombuffer(payload, dtype="<u2")
            if arr.size >= num_range_bins * num_doppler_bins:
                inferred_r = arr.size // num_doppler_bins
                mat = arr[: inferred_r * num_doppler_bins].reshape(inferred_r, num_doppler_bins)
                mat = mat[:num_range_bins, :].astype(np.float32)
                if not rd_is_fftshifted:
                    mat = np.fft.fftshift(mat, axes=1)
                rd_map_tlv = mat

        elif tlv_type in (TLV_AZIMUTH_ELEVATION_STATIC_HEAT_MAP, TLV_AZIMUT_STATIC_HEAT_MAP):
            i16 = np.frombuffer(payload, dtype="<i2")
            if i16.size % 2 == 0:
                pairs = i16.reshape(-1, 2)
                # TI mmWave SDK cmplx16ImRe_t stores imag first, real second
                cmplx = (pairs[:, 1].astype(np.float32) + 1j * pairs[:, 0].astype(np.float32)).astype(
                    np.complex64
                )
                vrx = num_virtual_rx if tlv_type == TLV_AZIMUTH_ELEVATION_STATIC_HEAT_MAP else 4
                if cmplx.size >= num_range_bins * vrx:
                    inferred_r = cmplx.size // vrx
                    az_el_heatmap_tlv = cmplx[: inferred_r * vrx].reshape(inferred_r, vrx)[
                        :num_range_bins, :
                    ]

    for idx, (snr, noise) in enumerate(side_info):
        if idx < len(detected_points):
            detected_points[idx]["snr"] = snr
            detected_points[idx]["noise"] = noise

    frame = RadarFrame(
        frame_index=int(frame_number),
        timestamp=time.monotonic(),
        mode="uart_tlv",
        rd_map_tlv=rd_map_tlv,
        az_el_heatmap_tlv=az_el_heatmap_tlv,
        detected_points=detected_points,
    )
    return frame, remaining


class AWR1843UARTDriver(RadarDriver):
    """Standalone USB-UART driver for TI AWR1843BOOST (/dev/ttyACM0 & /dev/ttyACM1)."""

    def __init__(
        self,
        cli_port: str = "/dev/ttyACM0",
        data_port: str = "/dev/ttyACM1",
        cfg_path: str | Path = "configs/awr1843_indoor_motion.cfg",
        radar_params: Optional[RadarParams] = None,
        cli_baud: int = 115200,
        data_baud: int = 921600,
        timeout_s: float = 0.5,
    ) -> None:
        self.cli_port_name = cli_port
        self.data_port_name = data_port
        self.cfg_path = Path(cfg_path)
        self.radar_params = radar_params or RadarParams()
        self.cli_baud = cli_baud
        self.data_baud = data_baud
        self.timeout_s = timeout_s

        self._cli_serial: Optional[serial.Serial] = None
        self._data_serial: Optional[serial.Serial] = None
        self._buffer = b""

    def _read_until_prompt(self, timeout_s: float = 2.0) -> str:
        """Read CLI UART output until the `mmwDemo:/>` prompt or timeout."""
        assert self._cli_serial is not None
        chunks: List[str] = []
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            waiting = getattr(self._cli_serial, "in_waiting", 0)
            if waiting > 0:
                data = self._cli_serial.read(waiting)
            else:
                data = self._cli_serial.read(1)
            if data:
                text = data.decode("ascii", errors="replace")
                chunks.append(text)
                joined = "".join(chunks)
                if CLI_PROMPT in joined:
                    return joined
            else:
                time.sleep(0.005)
        return "".join(chunks)

    def _send_cli_command(self, cmd: str, timeout_s: float = 2.0) -> str:
        """Write one CLI command and wait synchronously for the prompt."""
        assert self._cli_serial is not None
        self._cli_serial.write((cmd + "\n").encode("ascii"))
        flush_fn = getattr(self._cli_serial, "flush", None)
        if callable(flush_fn):
            flush_fn()
        return self._read_until_prompt(timeout_s=timeout_s)

    @staticmethod
    def _reply_has_error(reply: str) -> bool:
        return (
            "Error" in reply
            or "not recognized" in reply
            or "is not valid" in reply
        )

    def send_config(self) -> List[str]:
        """Transmit `.cfg` commands synchronously over CLI UART and verify every reply."""
        assert self._cli_serial is not None
        reset_in = getattr(self._cli_serial, "reset_input_buffer", None)
        if callable(reset_in):
            reset_in()
        reset_out = getattr(self._cli_serial, "reset_output_buffer", None)
        if callable(reset_out):
            reset_out()
        drain = getattr(self._cli_serial, "read_all", None)
        if callable(drain):
            drain()

        # Non-fatal SDK version probe for diagnostics
        print(f"[AWR1843] Connecting to CLI {self.cli_port_name}...", flush=True)
        ver_reply = self._send_cli_command("version", timeout_s=0.8)
        if ver_reply and not self._reply_has_error(ver_reply):
            logger.info("AWR1843 firmware version:\n%s", ver_reply.strip())
            print(f"[AWR1843] {ver_reply.strip().splitlines()[0]}", flush=True)

        responses: List[str] = []
        sent_first_cmd = False
        with self.cfg_path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("%"):
                    continue

                cmd_timeout = 1.0 if not sent_first_cmd else 2.0
                reply = self._send_cli_command(line, timeout_s=cmd_timeout)
                responses.append(reply)

                if not sent_first_cmd:
                    sent_first_cmd = True
                    if not ver_reply.strip() and not reply.strip():
                        raise RuntimeError(
                            f"No response from AWR1843BOOST on {self.cli_port_name}. "
                            "Press the NRST reset button (or power-cycle the EVM) and retry."
                        )
                    print(f"[AWR1843] Flashing {self.cfg_path.name}...", flush=True)

                if line.startswith("sensorStop") and "Ignored: Sensor is already stopped" in reply:
                    continue

                if line.startswith("calibData") and "not recognized" in reply:
                    logger.warning("AWR1843 firmware does not recognize calibData; continuing.")
                    continue

                if line.startswith("guiMonitor") and self._reply_has_error(reply):
                    tokens = line.split()
                    if len(tokens) >= 6 and tokens[5] == "2":
                        logger.warning(
                            "AWR1843 rejected guiMonitor Az-El heatmap flag (2); retrying with Azimuth-only (1)."
                        )
                        tokens[5] = "1"
                        fallback_line = " ".join(tokens)
                        fallback_reply = self._send_cli_command(fallback_line, timeout_s=2.0)
                        responses.append(fallback_reply)
                        if self._reply_has_error(fallback_reply):
                            raise RuntimeError(
                                f"AWR1843 CLI rejected '{fallback_line}': {fallback_reply}"
                            )
                        continue

                if self._reply_has_error(reply):
                    raise RuntimeError(f"AWR1843 CLI rejected '{line}': {reply}")
        print("[AWR1843] Configuration accepted; sensor running.", flush=True)
        return responses

    def start(self) -> None:
        if self._cli_serial is not None and self._data_serial is not None:
            return
        self._cli_serial = serial.Serial(
            self.cli_port_name, baudrate=self.cli_baud, timeout=0.05
        )
        self._data_serial = serial.Serial(
            self.data_port_name, baudrate=self.data_baud, timeout=self.timeout_s
        )
        self._buffer = b""
        try:
            self.send_config()
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        if self._cli_serial is not None:
            try:
                self._cli_serial.write(b"sensorStop\n")
                time.sleep(0.05)
            except Exception:
                pass
            self._cli_serial.close()
            self._cli_serial = None
        if self._data_serial is not None:
            self._data_serial.close()
            self._data_serial = None

    def read_frame(self) -> Optional[RadarFrame]:
        if self._data_serial is None:
            self.start()
        assert self._data_serial is not None

        deadline = time.monotonic() + max(self.timeout_s, 0.25)
        while time.monotonic() < deadline:
            waiting = self._data_serial.in_waiting
            chunk = self._data_serial.read(max(waiting, 512))
            if chunk:
                self._buffer += chunk
                frame, self._buffer = parse_uart_packet(
                    self._buffer,
                    num_range_bins=self.radar_params.num_range_bins,
                    num_doppler_bins=self.radar_params.num_chirps_per_frame,
                    num_virtual_rx=self.radar_params.num_virtual_rx,
                )
                if frame is not None:
                    return frame
        return None
