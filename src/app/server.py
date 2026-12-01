"""FastAPI + WebSocket server for real-time 77 GHz TI AWR1843BOOST motion recognition."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import (
    PolarZone,
    RadarParams,
    RoomProfile,
    load_room_profile,
    parse_awr1843_cfg,
    save_room_profile,
)
from src.drivers.base import RadarDriver
from src.drivers.dca1000_driver import DCA1000FileDriver, DCA1000UDPDriver
from src.drivers.simulator import SyntheticRadarSimulator
from src.drivers.uart_driver import AWR1843UARTDriver
from src.dsp.pipeline import FrameAnalysisResult, RadarProcessingPipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CFG_PATH = PROJECT_ROOT / "configs" / "awr1843_indoor_motion.cfg"
DEFAULT_PROFILE_PATH = PROJECT_ROOT / "configs" / "room_profile.yaml"
STATIC_DIR = Path(__file__).resolve().parent / "static"


class SubjectConfigUpdate(BaseModel):
    height_cm: Optional[float] = Field(default=None, ge=80.0, le=230.0)
    chair_height_cm: Optional[float] = Field(default=None, ge=15.0, le=90.0)
    radar_height_m: Optional[float] = Field(default=None, ge=0.2, le=2.5)
    smoothing_window: Optional[int] = Field(default=None, ge=1, le=25)
    use_exact_phase_shift: Optional[bool] = None
    use_4rx_azimuth: Optional[bool] = None
    tdm_doppler_comp: Optional[bool] = None


class CalibrateZoneRequest(BaseModel):
    zone: str = Field(pattern="^(door|chair|bed)$")
    d_margin_m: float = Field(default=0.6, ge=0.15, le=2.0)
    theta_margin_deg: float = Field(default=14.0, ge=3.0, le=45.0)
    d0_m: Optional[float] = Field(default=None, ge=0.2, le=5.0)
    theta1_deg: Optional[float] = Field(default=None, ge=-90.0, le=90.0)


class SourceSwitchRequest(BaseModel):
    mode: str = Field(default="simulator", pattern="^(simulator|uart|dca1000_file|dca1000_udp)$")
    scenario: str = "room_sequence_fig19"
    bin_path: Optional[str] = None
    cli_port: str = "/dev/ttyACM0"
    data_port: str = "/dev/ttyACM1"
    udp_host: str = "192.168.33.30"
    udp_port: int = 4098


def _quantize_rd_uint8(rd_mag: np.ndarray) -> List[List[int]]:
    """Convert RD magnitude map into compact 0..255 log-compressed grid for fast WS rendering."""
    log_rd = 20.0 * np.log10(np.maximum(rd_mag, 1e-4))
    vmin = -65.0
    vmax = max(float(np.max(log_rd)), -15.0)
    scaled = np.clip((log_rd - vmin) / max(vmax - vmin, 1.0), 0.0, 1.0)
    return np.rint(scaled * 255.0).astype(np.uint8).tolist()


class RadarEngineManager:
    """Owns the active driver, DSP pipeline, rolling telemetry, and WebSocket broadcast."""

    def __init__(
        self,
        cfg_path: Path,
        profile_path: Path,
        initial_mode: str = "simulator",
        initial_scenario: str = "room_sequence_fig19",
    ) -> None:
        self.cfg_path = cfg_path
        self.profile_path = profile_path
        self.radar_params: RadarParams = parse_awr1843_cfg(cfg_path)
        self.profile: RoomProfile = load_room_profile(profile_path)
        self.pipeline = RadarProcessingPipeline(self.radar_params, self.profile)

        self.mode = initial_mode
        self.scenario = initial_scenario
        self.driver: RadarDriver = self._build_driver(mode=initial_mode, scenario=initial_scenario)

        self.clients: Set[WebSocket] = set()
        self.latest_payload: Optional[Dict[str, Any]] = None
        self.latest_result: Optional[FrameAnalysisResult] = None
        self.trail: Deque[Dict[str, float]] = deque(maxlen=40)
        self.events: Deque[Dict[str, Any]] = deque(maxlen=40)
        self._last_logged_state: Optional[str] = None
        self._lock = asyncio.Lock()
        self._task: Optional[asyncio.Task] = None
        self._running = False

    def _build_driver(self, mode: str, scenario: str = "room_sequence_fig19", **kwargs) -> RadarDriver:
        if mode == "simulator":
            return SyntheticRadarSimulator(
                scenario=scenario,
                radar_params=self.radar_params,
                radar_height_m=self.profile.radar.height_m,
                loop=True,
            )
        if mode == "uart":
            return AWR1843UARTDriver(
                cli_port=kwargs.get("cli_port", "/dev/ttyACM0"),
                data_port=kwargs.get("data_port", "/dev/ttyACM1"),
                cfg_path=self.cfg_path,
                radar_params=self.radar_params,
            )
        if mode == "dca1000_file":
            bin_path = kwargs.get("bin_path")
            if not bin_path:
                raise ValueError("bin_path is required for dca1000_file mode")
            return DCA1000FileDriver(
                bin_path=bin_path,
                radar_params=self.radar_params,
                loop=True,
            )
        if mode == "dca1000_udp":
            return DCA1000UDPDriver(
                host=kwargs.get("udp_host", "192.168.33.30"),
                port=int(kwargs.get("udp_port", 4098)),
                radar_params=self.radar_params,
            )
        raise ValueError(f"Unsupported mode: {mode}")

    def _build_payload(self, res: FrameAnalysisResult) -> Dict[str, Any]:
        cls_res = res.classification
        if cls_res.target_present and not cls_res.is_clutter:
            self.trail.append({"d0_m": round(res.d0_m, 3), "theta1_deg": round(res.theta1_deg, 2)})

        if cls_res.smoothed_state != self._last_logged_state:
            self._last_logged_state = cls_res.smoothed_state
            self.events.appendleft(
                {
                    "frame_index": res.frame_index,
                    "timestamp": round(res.timestamp, 2),
                    "state": cls_res.smoothed_state,
                    "zone": cls_res.zone,
                    "d0_m": round(res.d0_m, 2),
                    "theta1_deg": round(res.theta1_deg, 1),
                }
            )

        d_low, d_high = res.micro_doppler.d_slice
        v_low, v_high = res.micro_doppler.v_slice
        mu_box = {
            "d_min_m": round(float(res.range_axis[d_low]), 3),
            "d_max_m": round(float(res.range_axis[max(0, d_high - 1)]), 3),
            "v_min_mps": round(float(res.velocity_axis[v_low]), 3),
            "v_max_mps": round(float(res.velocity_axis[max(0, v_high - 1)]), 3),
        }

        return {
            "frame_index": res.frame_index,
            "timestamp": round(res.timestamp, 2),
            "mode": res.mode,
            "source": self.mode,
            "scenario": self.scenario if self.mode == "simulator" else self.mode,
            "d0_m": round(res.d0_m, 3),
            "theta1_deg": round(res.theta1_deg, 2),
            "theta2_deg": round(res.theta2_deg, 2),
            "v_mps": round(res.micro_doppler.v_est_mps, 3),
            "h_m": round(res.height_signature.h_est_m, 3),
            "classification": {
                "raw_state": cls_res.raw_state,
                "smoothed_state": cls_res.smoothed_state,
                "velocity_state": cls_res.velocity_state,
                "height_state": cls_res.height_state,
                "zone": cls_res.zone,
                "target_present": cls_res.target_present,
                "is_clutter": cls_res.is_clutter,
                "height_threshold_m": round(cls_res.height_threshold_m, 3),
                "velocity_threshold_mps": round(cls_res.velocity_threshold_mps, 4),
            },
            "ground_truth": res.ground_truth,
            "rd_uint8": _quantize_rd_uint8(res.rd_mag),
            "mu_rd_box": mu_box,
            "mds_full": [round(float(x), 4) for x in res.micro_doppler.mds_full],
            "hs_column": [round(float(x), 4) for x in res.height_signature.hs_column],
            "axes": {
                "d_min": float(res.range_axis[0]),
                "d_max": float(res.range_axis[-1]),
                "v_min": float(res.velocity_axis[0]),
                "v_max": float(res.velocity_axis[-1]),
                "h_min": float(res.height_signature.height_axis_m[0]),
                "h_max": float(res.height_signature.height_axis_m[-1]),
                "dv": round(float(self.radar_params.velocity_resolution_mps), 4),
            },
            "trail": list(self.trail),
            "events": list(self.events),
            "room_profile": self.profile.to_dict(),
        }

    def step_once_sync(self) -> Optional[Dict[str, Any]]:
        frame = self.driver.read_frame()
        if frame is None:
            return None
        res = self.pipeline.process_frame(frame)
        self.latest_result = res
        payload = self._build_payload(res)
        self.latest_payload = payload
        return payload

    async def start_background(self) -> None:
        self._running = True
        await asyncio.to_thread(self.driver.start)
        # Prime an immediate first frame for offline/simulator drivers; live hardware
        # streams asynchronously in _producer_loop without stalling startup.
        if self.mode in ("simulator", "dca1000_file"):
            self.step_once_sync()
        self._task = asyncio.create_task(self._producer_loop())

    async def stop_background(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self.driver.stop()

    async def _producer_loop(self) -> None:
        interval = 1.0 / max(1.0, self.radar_params.frame_rate_hz)
        while self._running:
            t0 = asyncio.get_running_loop().time()
            async with self._lock:
                payload = await asyncio.to_thread(self.step_once_sync)
            if payload is not None and self.clients:
                msg = json.dumps(payload)
                stale: List[WebSocket] = []
                for ws in list(self.clients):
                    try:
                        await ws.send_text(msg)
                    except Exception:
                        stale.append(ws)
                for ws in stale:
                    self.clients.discard(ws)

            elapsed = asyncio.get_running_loop().time() - t0
            await asyncio.sleep(max(0.01, interval - elapsed))

    async def switch_source(self, req: SourceSwitchRequest) -> Dict[str, Any]:
        async with self._lock:
            new_driver = self._build_driver(
                mode=req.mode,
                scenario=req.scenario,
                bin_path=req.bin_path,
                cli_port=req.cli_port,
                data_port=req.data_port,
                udp_host=req.udp_host,
                udp_port=req.udp_port,
            )
            self.driver.stop()
            self.driver = new_driver
            self.mode = req.mode
            self.scenario = req.scenario
            self.pipeline.reset()
            self.trail.clear()
            self.events.clear()
            self._last_logged_state = None
            self.driver.start()
            payload = self.step_once_sync()
        return {"status": "switched", "mode": self.mode, "scenario": self.scenario, "frame": payload}

    async def update_subject_config(self, req: SubjectConfigUpdate) -> RoomProfile:
        async with self._lock:
            if req.height_cm is not None:
                self.profile.subject.height_cm = req.height_cm
            if req.chair_height_cm is not None:
                self.profile.subject.chair_height_cm = req.chair_height_cm
            if req.radar_height_m is not None:
                self.profile.radar.height_m = req.radar_height_m
                if isinstance(self.driver, SyntheticRadarSimulator):
                    self.driver.radar_height_m = req.radar_height_m
            if req.smoothing_window is not None:
                self.profile.classifier.smoothing_window = req.smoothing_window
            if req.use_exact_phase_shift is not None:
                self.profile.radar.use_exact_phase_shift = req.use_exact_phase_shift
            if req.use_4rx_azimuth is not None:
                self.profile.radar.use_4rx_azimuth = req.use_4rx_azimuth
            if req.tdm_doppler_comp is not None:
                self.profile.radar.tdm_doppler_comp = req.tdm_doppler_comp

            self.pipeline.update_profile(self.profile)
            save_room_profile(self.profile, self.profile_path)
            return self.profile

    async def calibrate_zone(self, req: CalibrateZoneRequest) -> Dict[str, Any]:
        async with self._lock:
            if req.d0_m is not None and req.theta1_deg is not None:
                d0_m = req.d0_m
                theta1_deg = req.theta1_deg
            elif self.latest_result is not None:
                d0_m = self.latest_result.d0_m
                theta1_deg = self.latest_result.theta1_deg
            else:
                raise HTTPException(
                    status_code=400,
                    detail="No radar frame available yet to capture target coordinates.",
                )

            d_min = round(max(0.2, d0_m - req.d_margin_m), 3)
            d_max = round(min(self.radar_params.max_range_m, d0_m + req.d_margin_m), 3)
            theta_min = round(max(-90.0, theta1_deg - req.theta_margin_deg), 2)
            theta_max = round(min(90.0, theta1_deg + req.theta_margin_deg), 2)

            zone_obj = PolarZone(
                d_min=d_min,
                d_max=d_max,
                theta_min=theta_min,
                theta_max=theta_max,
            )
            self.profile.furniture_zones[req.zone] = zone_obj
            self.pipeline.update_profile(self.profile)
            save_room_profile(self.profile, self.profile_path)

            return {
                "status": "calibrated",
                "zone": req.zone,
                "captured": {"d0_m": round(d0_m, 3), "theta1_deg": round(theta1_deg, 2)},
                "bounds": {
                    "d_min": d_min,
                    "d_max": d_max,
                    "theta_min": theta_min,
                    "theta_max": theta_max,
                },
                "room_profile": self.profile.to_dict(),
            }


def create_app(
    cfg_path: Optional[Path] = None,
    profile_path: Optional[Path] = None,
    initial_mode: Optional[str] = None,
    initial_scenario: Optional[str] = None,
) -> FastAPI:
    resolved_cfg = Path(cfg_path or os.environ.get("RADAR_CFG_PATH", DEFAULT_CFG_PATH))
    resolved_profile = Path(
        profile_path or os.environ.get("RADAR_PROFILE_PATH", DEFAULT_PROFILE_PATH)
    )
    resolved_mode = initial_mode or os.environ.get("RADAR_SOURCE", "simulator")
    resolved_scenario = initial_scenario or os.environ.get(
        "RADAR_SCENARIO", "room_sequence_fig19"
    )

    manager = RadarEngineManager(
        cfg_path=resolved_cfg,
        profile_path=resolved_profile,
        initial_mode=resolved_mode,
        initial_scenario=resolved_scenario,
    )

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        await manager.start_background()
        try:
            yield
        finally:
            await manager.stop_background()

    app = FastAPI(
        title="AWR1843BOOST Real-Time Indoor Motion Recognition",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.manager = manager
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "source": manager.mode,
            "scenario": manager.scenario,
            "frame_index": manager.latest_payload["frame_index"] if manager.latest_payload else -1,
            "clients": len(manager.clients),
        }

    @app.get("/api/config")
    async def get_config() -> Dict[str, Any]:
        p = manager.radar_params
        return {
            "radar_params": {
                "start_freq_ghz": p.start_freq_ghz,
                "bandwidth_ghz": round(p.bandwidth_hz / 1e9, 3),
                "range_resolution_m": round(p.range_resolution_m, 4),
                "max_range_m": round(p.max_range_m, 3),
                "velocity_resolution_mps": round(p.velocity_resolution_mps, 4),
                "max_velocity_mps": round(p.max_velocity_mps, 3),
                "frame_rate_hz": p.frame_rate_hz,
                "num_adc_samples": p.num_adc_samples,
                "num_chirps_per_frame": p.num_chirps_per_frame,
                "num_virtual_rx": p.num_virtual_rx,
            },
            "room_profile": manager.profile.to_dict(),
            "scenarios": list(SyntheticRadarSimulator.AVAILABLE_SCENARIOS),
        }

    @app.post("/api/config/subject")
    async def update_subject(req: SubjectConfigUpdate) -> Dict[str, Any]:
        updated = await manager.update_subject_config(req)
        return {"status": "updated", "room_profile": updated.to_dict()}

    @app.post("/api/calibrate_zone")
    async def calibrate_zone(req: CalibrateZoneRequest) -> Dict[str, Any]:
        return await manager.calibrate_zone(req)

    @app.post("/api/source")
    async def switch_source(req: SourceSwitchRequest) -> Dict[str, Any]:
        try:
            return await manager.switch_source(req)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.websocket("/ws/radar")
    async def ws_radar(websocket: WebSocket) -> None:
        await websocket.accept()
        manager.clients.add(websocket)
        try:
            if manager.latest_payload is not None:
                await websocket.send_text(json.dumps(manager.latest_payload))
            while True:
                # Keep socket open and allow ping/keepalive text messages
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            manager.clients.discard(websocket)

    return app


app = create_app()
