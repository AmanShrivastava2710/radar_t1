"""FastAPI REST, Zone Calibration persistence, and WebSocket streaming tests."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from src.app.server import create_app
from src.config import load_room_profile

ROOT = Path(__file__).resolve().parents[1]


def test_api_endpoints_calibration_and_websocket(tmp_path: Path) -> None:
    tmp_profile = tmp_path / "room_profile.yaml"
    shutil.copy(ROOT / "configs" / "room_profile.yaml", tmp_profile)

    app = create_app(
        cfg_path=ROOT / "configs" / "awr1843_indoor_motion.cfg",
        profile_path=tmp_profile,
        initial_mode="simulator",
        initial_scenario="case2_sitting_still",
    )

    with TestClient(app) as client:
        # 1. Dashboard HTML & health
        html_resp = client.get("/")
        assert html_resp.status_code == 200
        assert "TI AWR1843BOOST" in html_resp.text

        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["source"] == "simulator"

        # 2. Config endpoint
        cfg = client.get("/api/config").json()
        assert cfg["radar_params"]["start_freq_ghz"] == 77.0
        assert len(cfg["scenarios"]) == 10

        # 3. Switch scenario
        sw = client.post(
            "/api/source",
            json={"mode": "simulator", "scenario": "case6_walking"},
        )
        assert sw.status_code == 200
        assert sw.json()["scenario"] == "case6_walking"

        # 4. Calibrate Furniture Zone using current target coordinates & persist to YAML
        cal = client.post(
            "/api/calibrate_zone",
            json={"zone": "chair", "d_margin_m": 0.5, "theta_margin_deg": 12.0},
        )
        assert cal.status_code == 200
        cal_data = cal.json()
        assert cal_data["status"] == "calibrated"
        assert cal_data["zone"] == "chair"

        reloaded = load_room_profile(tmp_profile)
        assert reloaded.furniture_zones["chair"].d_min == cal_data["bounds"]["d_min"]
        assert reloaded.furniture_zones["chair"].theta_max == cal_data["bounds"]["theta_max"]

        # 5. Subject & DSP config update
        upd = client.post(
            "/api/config/subject",
            json={"height_cm": 175.0, "chair_height_cm": 48.0, "use_4rx_azimuth": True},
        )
        assert upd.status_code == 200
        assert upd.json()["room_profile"]["subject"]["height_cm"] == 175.0
        assert upd.json()["room_profile"]["radar"]["use_4rx_azimuth"] is True

        # 6. WebSocket streaming payload validation
        with client.websocket_connect("/ws/radar") as ws:
            msg = ws.receive_json()
            for key in (
                "frame_index",
                "d0_m",
                "theta1_deg",
                "theta2_deg",
                "v_mps",
                "h_m",
                "classification",
                "rd_uint8",
                "mu_rd_box",
                "mds_full",
                "hs_column",
                "axes",
                "trail",
                "events",
                "room_profile",
            ):
                assert key in msg
            assert len(msg["rd_uint8"]) == 64
            assert len(msg["rd_uint8"][0]) == 64
            assert len(msg["mds_full"]) == 64
            assert len(msg["hs_column"]) == 61
