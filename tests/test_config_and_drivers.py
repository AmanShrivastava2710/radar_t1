"""Tests for configuration parsing, DCA1000 LVDS/UDP unpacking, and UART TLV parsing."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from src.config import load_room_profile, parse_awr1843_cfg, save_room_profile
from src.drivers.dca1000_driver import (
    DCA1000FileDriver,
    pack_dca1000_raw_bytes,
    reassemble_dca1000_udp_packets,
    unpack_dca1000_raw_bytes,
)
from src.drivers.uart_driver import AWR1843UARTDriver, build_uart_packet, parse_uart_packet
from src.dsp.pipeline import RadarProcessingPipeline

ROOT = Path(__file__).resolve().parents[1]


def test_awr1843_cfg_matches_77ghz_paper_specs() -> None:
    params = parse_awr1843_cfg(ROOT / "configs" / "awr1843_indoor_motion.cfg")
    assert params.start_freq_ghz == 77.0
    assert np.isclose(params.bandwidth_hz, 2.0e9, rtol=1e-3)
    assert np.isclose(params.range_resolution_m, 0.075, atol=0.002)
    assert np.isclose(params.max_range_m, 4.8, atol=0.05)
    assert np.isclose(params.velocity_resolution_mps, 0.077, atol=0.002)
    assert np.isclose(params.max_velocity_mps, 2.45, atol=0.02)
    assert params.frame_rate_hz == 10.0
    assert params.num_adc_samples == 128
    assert params.num_chirps_per_frame == 64
    assert params.num_virtual_rx == 8


def test_room_profile_load_and_roundtrip(tmp_path: Path) -> None:
    profile = load_room_profile(ROOT / "configs" / "room_profile.yaml")
    assert profile.radar.height_m == 1.2
    assert np.isclose(profile.subject.height_threshold_m, 1.351, atol=1e-4)
    assert set(profile.furniture_zones.keys()) == {"door", "chair", "bed"}

    out = tmp_path / "profile.yaml"
    save_room_profile(profile, out)
    reloaded = load_room_profile(out)
    assert reloaded.to_dict() == profile.to_dict()


def test_dca1000_pack_unpack_and_file_replay(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    real = rng.integers(-500, 500, size=(2, 8, 64, 128), dtype=np.int16)
    imag = rng.integers(-500, 500, size=(2, 8, 64, 128), dtype=np.int16)
    cubes = (real + 1j * imag).astype(np.complex64)

    for fmt in ("iiqq", "iqiq"):
        for interleaved in (False, True):
            raw = pack_dca1000_raw_bytes(cubes, lvds_format=fmt, interleaved=interleaved)
            unpacked = unpack_dca1000_raw_bytes(raw, lvds_format=fmt, interleaved=interleaved)
            assert unpacked.shape == cubes.shape
            assert np.allclose(unpacked, cubes, atol=1e-5)

    bin_path = tmp_path / "capture.bin"
    bin_path.write_bytes(pack_dca1000_raw_bytes(cubes, lvds_format="iiqq", interleaved=False))

    params = parse_awr1843_cfg(ROOT / "configs" / "awr1843_indoor_motion.cfg")
    with DCA1000FileDriver(bin_path, radar_params=params, loop=False) as drv:
        f0 = drv.read_frame()
        f1 = drv.read_frame()
        f2 = drv.read_frame()
    assert f0 is not None and f1 is not None and f2 is None
    assert f0.mode == "raw_iq"
    assert np.allclose(f0.iq_cube, cubes[0])
    assert np.allclose(f1.iq_cube, cubes[1])


def test_dca1000_udp_reassembly_with_packet_drop() -> None:
    rng = np.random.default_rng(9)
    cube = (
        rng.integers(-200, 200, size=(1, 8, 64, 128))
        + 1j * rng.integers(-200, 200, size=(1, 8, 64, 128))
    ).astype(np.complex64)
    raw = pack_dca1000_raw_bytes(cube, lvds_format="iiqq")

    chunk_size = 1456
    packets = []
    seq = 1
    for offset in range(0, len(raw), chunk_size):
        chunk = raw[offset : offset + chunk_size]
        header = struct.pack("<I", seq) + offset.to_bytes(6, "little")
        packets.append(header + chunk)
        seq += 1

    # Drop one middle packet and verify remaining packets still decode cleanly
    dropped = packets[:5] + packets[6:]
    frames = reassemble_dca1000_udp_packets(dropped)
    assert frames.shape == (1, 8, 64, 128)
    assert np.count_nonzero(frames) > 0


def test_uart_tlv_parser_and_pipeline_integration() -> None:
    params = parse_awr1843_cfg(ROOT / "configs" / "awr1843_indoor_motion.cfg")
    profile = load_room_profile(ROOT / "configs" / "room_profile.yaml")
    pipe = RadarProcessingPipeline(params, profile)

    # Simulate a walking target at (d=2.2 m, theta1=5 deg, height=1.65 m, v=0.85 m/s)
    d = 2.2
    theta1 = np.deg2rad(5.0)
    theta2 = np.arcsin((1.65 - profile.radar.height_m) / d)
    x = d * np.sin(theta1)
    y = d * np.cos(theta1)
    z = d * np.sin(theta2)

    rd_map = np.full((64, 64), 10.0, dtype=np.float32)
    r_bin = int(round(d / params.range_resolution_m))
    v_axis = np.fft.fftshift(np.fft.fftfreq(64, 1.0)) * (2.0 * params.max_velocity_mps)
    v_bin = int(np.argmin(np.abs(v_axis - 0.85)))
    rd_map[r_bin, v_bin] = 600.0

    az_el = np.zeros((64, 8), dtype=np.complex64)
    for k in range(8):
        tx_i, rx_i = k // 4, k % 4
        phase = np.pi * (rx_i * np.sin(theta1) + tx_i * np.sin(theta2))
        az_el[r_bin, k] = 400.0 * np.exp(1j * phase)

    pkt = build_uart_packet(
        frame_number=12,
        detected_points=[{"x": x, "y": y, "z": z, "v": 0.85, "snr": 24.0, "noise": 4.0}],
        rd_heatmap=rd_map,
        az_el_heatmap=az_el,
        rd_is_fftshifted=True,
    )
    # Prepend junk bytes to test magic-word resync
    frame, rem = parse_uart_packet(b"\xff\x00\xab" + pkt)
    assert frame is not None
    assert rem == b""
    assert frame.frame_index == 12
    assert frame.rd_map_tlv is not None
    assert frame.az_el_heatmap_tlv is not None
    assert len(frame.detected_points) == 1

    res = pipe.process_frame(frame)
    assert res.classification.smoothed_state == "Walking"
    assert abs(res.d0_m - d) < 0.15
    assert abs(res.micro_doppler.v_est_mps - 0.85) < 0.15


def test_cfg_contains_mandatory_lvds_and_calib_commands() -> None:
    lines = [
        ln.strip()
        for ln in (ROOT / "configs" / "awr1843_indoor_motion.cfg").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("%")
    ]
    assert "lvdsStreamCfg -1 0 0 0" in lines
    assert "calibData 0 0 0" in lines
    assert lines.index("lvdsStreamCfg -1 0 0 0") < lines.index("sensorStart")
    assert lines.index("calibData 0 0 0") < lines.index("sensorStart")


class _MockCLISerial:
    def __init__(self, responders: dict[str, str]) -> None:
        self.responders = responders
        self.sent: list[str] = []
        self._rx_buf = bytearray()

    @property
    def in_waiting(self) -> int:
        return len(self._rx_buf)

    def reset_input_buffer(self) -> None:
        self._rx_buf.clear()

    def reset_output_buffer(self) -> None:
        pass

    def read_all(self) -> bytes:
        out = bytes(self._rx_buf)
        self._rx_buf.clear()
        return out

    def write(self, data: bytes) -> int:
        cmd = data.decode("ascii").strip()
        self.sent.append(cmd)
        reply = self.responders.get(cmd, f"{cmd}\nDone\nmmwDemo:/>\n")
        self._rx_buf.extend(reply.encode("ascii"))
        return len(data)

    def read(self, size: int = 1) -> bytes:
        chunk = bytes(self._rx_buf[:size])
        del self._rx_buf[:size]
        return chunk

    def flush(self) -> None:
        pass


def test_uart_driver_prompt_synchronized_handshake(tmp_path: Path) -> None:
    cfg = ROOT / "configs" / "awr1843_indoor_motion.cfg"
    drv = AWR1843UARTDriver(cfg_path=cfg)
    mock_cli = _MockCLISerial(
        responders={
            "version": "Platform: xWR18xx\nmmWave SDK Version: 03.06.00.00\nmmwDemo:/>\n",
            "sensorStop": "sensorStop\nIgnored: Sensor is already stopped\nDone\nmmwDemo:/>\n",
            "guiMonitor -1 1 0 0 2 0 1": "guiMonitor -1 1 0 0 2 0 1\nError: Invalid arg\nmmwDemo:/>\n",
            "calibData 0 0 0": "'calibData' is not recognized as a CLI command\nmmwDemo:/>\n",
        }
    )
    drv._cli_serial = mock_cli
    replies = drv.send_config()

    assert mock_cli.sent[0] == "version"
    assert "guiMonitor -1 1 0 0 1 0 1" in mock_cli.sent
    assert mock_cli.sent[-1] == "sensorStart"
    assert any("Done" in r for r in replies)

    # Mandatory command rejection must raise RuntimeError
    bad_cfg = tmp_path / "bad.cfg"
    bad_cfg.write_text("sensorStop\nprofileCfg 0 77\nsensorStart\n", encoding="utf-8")
    drv_bad = AWR1843UARTDriver(cfg_path=bad_cfg)
    drv_bad._cli_serial = _MockCLISerial(
        responders={
            "profileCfg 0 77": "profileCfg 0 77\nError -1\nmmwDemo:/>\n",
        }
    )
    with pytest.raises(RuntimeError, match="profileCfg 0 77"):
        drv_bad.send_config()


def test_uart_driver_fails_fast_on_unresponsive_board() -> None:
    class _SilentSerial:
        in_waiting = 0

        def write(self, data: bytes) -> int:
            return len(data)

        def read(self, size: int = 1) -> bytes:
            return b""

        def flush(self) -> None:
            pass

    drv = AWR1843UARTDriver(cfg_path=ROOT / "configs" / "awr1843_indoor_motion.cfg")
    drv._cli_serial = _SilentSerial()
    with pytest.raises(RuntimeError, match="NRST"):
        drv.send_config()

