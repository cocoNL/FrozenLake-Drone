"""100% offline local HTTP + SSE Ground Control Station backend for FrozenLake-Drone."""

from __future__ import annotations

from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any
from urllib.parse import unquote, urlparse

from frozenlake_drone.core import (
    ActionStatus,
    ArenaConfig,
    BoundaryPolicy,
    EpisodeOutcome,
    ExecutionMode,
    GridMap,
    HEADING_PRESETS,
    RewardConfig,
    list_available_maps,
    repo_root,
)
from frozenlake_drone.drone import FaultSpec, MockDroneController
from frozenlake_drone.mission import MissionRunner
from frozenlake_drone.rl import (
    ModelBundle,
    ModelCompatibilityError,
    TabularPolicy,
    TrainingConfig,
    list_model_bundles,
    load_model_bundle,
    recommended_training_config,
    train_tabular_agent,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


class GCSController:
    """Thread-safe mission session manager backing the REST + SSE UI endpoints."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.root = project_root or repo_root()
        self.models_dir = self.root / "models"
        self.maps_dir = self.root / "configs" / "maps"
        self.episodes_dir = self.root / "outputs" / "ui_runs"
        self.episodes_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._subscribers: list[queue.Queue[str]] = []

        self.arena = ArenaConfig.load(self.root / "configs" / "arena_default.json")
        self.runner: MissionRunner | None = None
        self.mock_controller: MockDroneController | None = None
        self.running_auto: bool = False
        self.step_interval_sec: float = 0.65
        self.pending_fault: dict[str, Any] | None = None
        self.last_saved_episode: str | None = None
        self.compatibility_warnings: list[str] = []
        self._load_params: dict[str, Any] = {}

        self._auto_stop = threading.Event()
        self._auto_thread: threading.Thread | None = None

        # Pre-load default 4x4 deterministic demo if maps/models exist
        try:
            self.load_mission(
                {
                    "map_name": "4x4_standard",
                    "model_id": "auto",
                    "mode": "deterministic",
                    "boundary_policy": "stay_in_place",
                    "seed": 42,
                    "step_interval_sec": 0.65,
                }
            )
        except Exception:
            pass

    def subscribe(self) -> queue.Queue[str]:
        q: queue.Queue[str] = queue.Queue(maxsize=64)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[str]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _broadcast_state(self) -> None:
        payload = json.dumps(self.get_state(), ensure_ascii=False)
        with self._lock:
            dead: list[queue.Queue[str]] = []
            for q in self._subscribers:
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    try:
                        q.get_nowait()
                        q.put_nowait(payload)
                    except Exception:
                        dead.append(q)
            for q in dead:
                if q in self._subscribers:
                    self._subscribers.remove(q)

    def get_catalog(self) -> dict[str, Any]:
        maps_list = []
        for m in list_available_maps(self.maps_dir):
            d = m.to_dict()
            d["rows"] = m.rows
            d["cols"] = m.cols
            d["hash"] = m.compute_hash()
            d["shortest_safe_path_length"] = m.shortest_safe_path_length()
            maps_list.append(d)

        models_list = []
        for b in list_model_bundles(self.models_dir):
            meta = dict(b.metadata)
            # Keep payload snappy by omitting full learning_curve from catalog listing
            train_copy = dict(meta.get("training") or {})
            train_copy.pop("learning_curve", None)
            meta["training"] = train_copy
            models_list.append(meta)

        saved_eps = []
        for ep_file in sorted(self.episodes_dir.glob("*.json"), reverse=True)[:50]:
            try:
                ep = json.loads(ep_file.read_text(encoding="utf-8"))
                saved_eps.append(
                    {
                        "filename": ep_file.name,
                        "episode_id": ep.get("episode_id", ep_file.stem),
                        "map_name": ep.get("map_name", ""),
                        "mode": ep.get("mode", ""),
                        "outcome": ep.get("outcome", ""),
                        "total_steps": ep.get("total_steps", 0),
                        "slip_count": ep.get("slip_count", 0),
                    }
                )
            except Exception:
                continue

        return {
            "maps": maps_list,
            "models": models_list,
            "arena": self.arena.to_dict(),
            "heading_presets": list(HEADING_PRESETS.keys()),
            "saved_episodes": saved_eps,
        }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running_auto": self.running_auto,
                "step_interval_sec": self.step_interval_sec,
                "snapshot": self.runner.get_snapshot() if self.runner is not None else None,
                "pending_fault": self.pending_fault,
                "last_saved_episode": self.last_saved_episode,
                "compatibility_warnings": list(self.compatibility_warnings),
            }

    def _stop_auto_loop(self) -> None:
        self._auto_stop.set()
        self.running_auto = False
        t = self._auto_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.5)
        self._auto_thread = None

    def _pick_auto_model(
        self,
        grid_map: GridMap,
        mode: ExecutionMode,
        boundary_policy: BoundaryPolicy,
    ) -> ModelBundle | None:
        bundles = list_model_bundles(self.models_dir)
        map_hash = grid_map.compute_hash()
        algo_rank = {"q_learning": 0, "double_q": 1, "sarsa": 2, "value_iteration": 3}

        exact = [
            b
            for b in bundles
            if b.map_hash == map_hash and b.mode == mode and b.boundary_policy == boundary_policy
        ]
        if exact:
            exact.sort(key=lambda b: algo_rank.get(b.algorithm, 99))
            return exact[0]

        same_grid = [
            b
            for b in bundles
            if b.metadata.get("map", {}).get("grid") == grid_map.grid
            and b.mode == mode
            and b.boundary_policy == boundary_policy
        ]
        if same_grid:
            same_grid.sort(key=lambda b: algo_rank.get(b.algorithm, 99))
            return same_grid[0]
        return None

    def load_mission(self, params: dict[str, Any]) -> dict[str, Any]:
        self._stop_auto_loop()
        with self._lock:
            map_name = str(params.get("map_name", "4x4_standard"))
            mode = ExecutionMode(str(params.get("mode", "deterministic")))
            bp = BoundaryPolicy(str(params.get("boundary_policy", "stay_in_place")))
            model_id = str(params.get("model_id", "auto"))
            seed_raw = params.get("seed", 42)
            seed = int(seed_raw) if seed_raw is not None and str(seed_raw) != "" else 42
            step_interval = float(params.get("step_interval_sec", self.step_interval_sec))
            self.step_interval_sec = max(0.05, min(5.0, step_interval))
            heading_preset = str(params.get("heading_preset", self.arena.heading_preset))
            apriltag_enabled = bool(params.get("apriltag_enabled", False))
            strict_compat = bool(params.get("strict_compatibility", False))

            grid_map = GridMap.load(self.maps_dir / f"map_{map_name}.json") if (self.maps_dir / f"map_{map_name}.json").is_file() else GridMap.load(map_name)

            arena_dict = self.arena.to_dict()
            arena_dict["heading_preset"] = heading_preset
            arena_dict["apriltag"]["enabled"] = apriltag_enabled
            arena_cfg = ArenaConfig.from_dict(arena_dict)

            # For mock AprilTag testing if user explicitly enables AprilTag on a map without tags,
            # provide clean synthetic demo tag IDs (100 + state_idx) ONLY in mock mode without modifying disk file.
            effective_map = grid_map
            if apriltag_enabled and not grid_map.tag_map:
                synth_tags = {100 + s: grid_map.state_to_pos(s) for s in range(grid_map.num_states)}
                effective_map = GridMap(
                    name=grid_map.name,
                    display_name=grid_map.display_name,
                    description=grid_map.description,
                    grid=list(grid_map.grid),
                    cell_weights=grid_map.cell_weights,
                    tag_map=synth_tags,
                    notes=grid_map.notes,
                )

            warnings: list[str] = []
            bundle: ModelBundle | None = None
            if model_id in ("", "auto"):
                bundle = self._pick_auto_model(effective_map, mode, bp)
            else:
                bundle = load_model_bundle(model_id, self.models_dir)
                warnings = bundle.validate_compatibility(
                    effective_map,
                    mode=mode,
                    boundary_policy=bp,
                    strict_mode=strict_compat,
                )

            if bundle is not None:
                policy = bundle.policy
                resolved_model_id = bundle.model_id
                reward_cfg = bundle.reward_config
            else:
                # Custom user-edited map without pre-saved model: train a fast Q-Learning model on-the-fly!
                rc = RewardConfig(
                    goal_reward=1.0,
                    hole_penalty=-0.5 if effective_map.cell_weights else 0.0,
                    step_cost=0.02 if effective_map.cell_weights else 0.0,
                    use_cell_weights=bool(effective_map.cell_weights),
                )
                cfg = recommended_training_config(effective_map, mode, algorithm="q_learning", seed=42, reward_config=rc)
                # Cap inline UI auto-train so UI remains responsive
                cfg = TrainingConfig(**{**cfg.to_dict(), "episodes": min(cfg.episodes, 25000)})
                tr = train_tabular_agent(effective_map, mode, bp, rc, cfg)
                policy = TabularPolicy(tr.q_table, algorithm="q_learning")
                resolved_model_id = f"inline_qlearning_{effective_map.name}_{mode.value}"
                reward_cfg = rc
                warnings.append(f"该地图暂无预训练模型，已在本地 CPU 自动训练临时 Q-Learning 模型（{tr.training_time_sec:.2f}s）。")

            mock_ctrl = MockDroneController(
                arena_config=arena_cfg,
                grid_map=effective_map,
                step_delay_sec=0.0,
            )
            self.mock_controller = mock_ctrl
            self.compatibility_warnings = warnings
            self.pending_fault = None
            self.last_saved_episode = None
            self._load_params = {
                "map_name": map_name,
                "model_id": model_id,
                "mode": mode.value,
                "boundary_policy": bp.value,
                "seed": seed,
                "step_interval_sec": self.step_interval_sec,
                "heading_preset": heading_preset,
                "apriltag_enabled": apriltag_enabled,
                "strict_compatibility": strict_compat,
            }

            self.runner = MissionRunner(
                grid_map=effective_map,
                policy=policy,
                controller=mock_ctrl,
                arena_config=arena_cfg,
                mode=mode,
                boundary_policy=bp,
                reward_config=reward_cfg,
                seed=seed,
                model_id=resolved_model_id,
                on_event=lambda _evt, _snap: self._broadcast_state(),
            )
            self.runner.trajectory = [[effective_map.start_pos[0], effective_map.start_pos[1]]]
        self._broadcast_state()
        return self.get_state()

    def start_auto(self, step_interval_sec: float | None = None) -> dict[str, Any]:
        with self._lock:
            if self.runner is None:
                raise RuntimeError("请先加载地图与模型。")
            if step_interval_sec is not None:
                self.step_interval_sec = max(0.05, min(5.0, float(step_interval_sec)))
            if self.runner.outcome in (
                EpisodeOutcome.GOAL,
                EpisodeOutcome.HOLE,
                EpisodeOutcome.TIMEOUT,
                EpisodeOutcome.ABORTED,
            ):
                # Auto-reset cleanly if already finished
                self.load_mission(self._load_params)
            assert self.runner is not None
            if not self.runner.initialized:
                res = self.runner.start()
                if res.status != ActionStatus.SUCCESS:
                    self._broadcast_state()
                    return self.get_state()
            if self.runner.outcome is EpisodeOutcome.PAUSED:
                self._broadcast_state()
                return self.get_state()
            if self.running_auto:
                return self.get_state()

            self._auto_stop.clear()
            self.running_auto = True
            self._auto_thread = threading.Thread(target=self._auto_loop, name="gcs-auto-step", daemon=True)
            self._auto_thread.start()
        self._broadcast_state()
        return self.get_state()

    def _auto_loop(self) -> None:
        while not self._auto_stop.is_set():
            with self._lock:
                runner = self.runner
                if runner is None or runner.outcome is not EpisodeOutcome.RUNNING:
                    self.running_auto = False
                    break
                try:
                    runner.step_once()
                    self.pending_fault = None
                except Exception:
                    self.running_auto = False
                    break
                if runner.outcome is not EpisodeOutcome.RUNNING:
                    self.running_auto = False
                    break
                delay = self.step_interval_sec
            if self._auto_stop.wait(timeout=delay):
                break
        with self._lock:
            self.running_auto = False
        self._broadcast_state()

    def pause_auto(self) -> dict[str, Any]:
        self._stop_auto_loop()
        self._broadcast_state()
        return self.get_state()

    def step_once(self) -> dict[str, Any]:
        self._stop_auto_loop()
        with self._lock:
            if self.runner is None:
                raise RuntimeError("请先加载地图与模型。")
            if not self.runner.initialized:
                res = self.runner.start()
                if res.status != ActionStatus.SUCCESS:
                    self._broadcast_state()
                    return self.get_state()
            if self.runner.outcome is EpisodeOutcome.RUNNING:
                self.runner.step_once()
                self.pending_fault = None
        self._broadcast_state()
        return self.get_state()

    def reset_mission(self, seed: int | None = None) -> dict[str, Any]:
        self._stop_auto_loop()
        with self._lock:
            if self.runner is not None and (self.runner.in_air or self.runner.connected):
                self.runner.abort_and_land("重置任务前自动降落")
            params = dict(self._load_params or {"map_name": "4x4_standard", "model_id": "auto", "mode": "deterministic"})
            if seed is not None:
                params["seed"] = int(seed)
        return self.load_mission(params)

    def abort_mission(self, reason: str = "操作员在地面站触发紧急降落并中止") -> dict[str, Any]:
        self._stop_auto_loop()
        with self._lock:
            if self.runner is None:
                raise RuntimeError("当前无活动任务。")
            self.runner.abort_and_land(reason)
        self._broadcast_state()
        return self.get_state()

    def confirm_position(self, row: int, col: int, note: str = "") -> dict[str, Any]:
        self._stop_auto_loop()
        with self._lock:
            if self.runner is None:
                raise RuntimeError("当前无活动任务。")
            self.runner.confirm_position(int(row), int(col), note=note)
        self._broadcast_state()
        return self.get_state()

    def inject_fault(self, fault_type: str, custom_tag_id: int | None = None) -> dict[str, Any]:
        with self._lock:
            if self.mock_controller is None or self.runner is None:
                raise RuntimeError("当前无模拟设备会话。")
            if fault_type == "clear":
                self.mock_controller.clear_faults()
                self.pending_fault = None
            else:
                if fault_type == "apriltag_mismatch":
                    # Ensure AprilTag verifier is active on this mock session so mismatch pauses as designed
                    if not self.runner.grid_map.tag_map:
                        self.runner.grid_map.tag_map = {
                            100 + s: self.runner.grid_map.state_to_pos(s)
                            for s in range(self.runner.grid_map.num_states)
                        }
                        self.mock_controller._pos_to_tag = {
                            pos: tid for tid, pos in self.runner.grid_map.tag_map.items()
                        }
                    self.runner.arena.apriltag.enabled = True
                    self.runner.apriltag_verifier.config.enabled = True
                spec = FaultSpec(
                    fault_type=fault_type,
                    at_move_index=None,
                    custom_tag_id=int(custom_tag_id) if custom_tag_id is not None else None,
                )
                self.mock_controller.schedule_fault(spec)
                self.pending_fault = {
                    "fault_type": fault_type,
                    "message": f"已预约下一次动作触发模拟故障: {fault_type}",
                }
        self._broadcast_state()
        return self.get_state()

    def save_current_episode(self) -> dict[str, Any]:
        with self._lock:
            if self.runner is None:
                raise RuntimeError("当前无任务可导出。")
            ep_id = self.runner.episode_id or f"ep_{int(time.time())}"
            filename = f"{ep_id}.json"
            out_path = self.episodes_dir / filename
            self.runner.export_episode_json(out_path)
            self.last_saved_episode = str(out_path.relative_to(self.root))
        self._broadcast_state()
        return {"saved_path": self.last_saved_episode, "filename": filename, "state": self.get_state()}

    def get_saved_episode(self, filename: str) -> dict[str, Any]:
        if not SAFE_FILENAME_RE.match(filename) or not filename.endswith(".json"):
            raise ValueError("Invalid episode filename.")
        p = self.episodes_dir / filename
        if not p.is_file():
            raise FileNotFoundError(f"Episode file not found: {filename}")
        return json.loads(p.read_text(encoding="utf-8"))

    def save_custom_map(self, data: dict[str, Any]) -> dict[str, Any]:
        raw_name = str(data.get("name", "")).strip()
        if not raw_name or not re.match(r"^[A-Za-z0-9_\-]+$", raw_name):
            raise ValueError("地图名称仅支持字母、数字、下划线和短横线。")
        gmap = GridMap(
            name=raw_name,
            display_name=str(data.get("display_name") or raw_name),
            description=str(data.get("description") or "通过地面站地图编辑器创建的自定义冰湖地图"),
            grid=list(data["grid"]),
            cell_weights=data.get("cell_weights"),
            tag_map={int(k): (int(v[0]), int(v[1])) for k, v in (data.get("tag_map") or {}).items()},
        )
        shortest = gmap.shortest_safe_path_length()
        if shortest is None:
            raise ValueError("该地图起点 S 到终点 G 之间没有可行安全路径，请移除部分冰洞后重试。")
        out_path = self.maps_dir / f"map_{raw_name}.json"
        gmap.save(out_path)
        return {"map": gmap.to_dict(), "shortest_safe_path_length": shortest, "saved_path": str(out_path)}


def make_handler(controller: GCSController) -> type[BaseHTTPRequestHandler]:
    class GCSRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep console clean during demos and tests

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path) -> None:
            if not path.is_file():
                self._send_json({"error": "File not found"}, HTTPStatus.NOT_FOUND)
                return
            content = path.read_bytes()
            ctype, _ = mimetypes.guess_type(str(path))
            if not ctype:
                ctype = "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype = f"{ctype}; charset=utf-8"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(content)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                self._send_file(STATIC_DIR / "index.html")
                return
            if path.startswith("/static/"):
                rel = unquote(path[len("/static/"):])
                if "/" in rel or "\\" in rel or ".." in rel:
                    self._send_json({"error": "Invalid static path"}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_file(STATIC_DIR / rel)
                return
            if path == "/api/catalog":
                self._send_json(controller.get_catalog())
                return
            if path == "/api/state":
                self._send_json(controller.get_state())
                return
            if path.startswith("/api/episodes/"):
                fname = unquote(path[len("/api/episodes/"):])
                try:
                    self._send_json(controller.get_saved_episode(fname))
                except FileNotFoundError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/events":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q = controller.subscribe()
                try:
                    initial = json.dumps(controller.get_state(), ensure_ascii=False)
                    self.wfile.write(f"event: state\ndata: {initial}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    while True:
                        try:
                            msg = q.get(timeout=15.0)
                            self.wfile.write(f"event: state\ndata: {msg}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass
                finally:
                    controller.unsubscribe(q)
                return

            self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
                if path == "/api/mission/load":
                    self._send_json(controller.load_mission(body))
                elif path == "/api/mission/start":
                    self._send_json(controller.start_auto(body.get("step_interval_sec")))
                elif path == "/api/mission/pause":
                    self._send_json(controller.pause_auto())
                elif path == "/api/mission/step":
                    self._send_json(controller.step_once())
                elif path == "/api/mission/reset":
                    self._send_json(controller.reset_mission(body.get("seed")))
                elif path == "/api/mission/abort":
                    self._send_json(controller.abort_mission(str(body.get("reason") or "操作员中止任务")))
                elif path == "/api/mission/confirm_position":
                    self._send_json(
                        controller.confirm_position(
                            int(body["row"]),
                            int(body["col"]),
                            note=str(body.get("note") or ""),
                        )
                    )
                elif path == "/api/mission/inject_fault":
                    self._send_json(
                        controller.inject_fault(
                            str(body.get("fault_type", "clear")),
                            custom_tag_id=body.get("custom_tag_id"),
                        )
                    )
                elif path == "/api/mission/save_episode":
                    self._send_json(controller.save_current_episode())
                elif path == "/api/maps/save":
                    self._send_json(controller.save_custom_map(body))
                else:
                    self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError, FileNotFoundError, RuntimeError, ModelCompatibilityError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": f"服务器内部错误: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return GCSRequestHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    project_root: Path | None = None,
) -> tuple[ThreadingHTTPServer, GCSController]:
    """Create a configured ThreadingHTTPServer (usable in CLI and automated tests)."""
    controller = GCSController(project_root=project_root)
    server = ThreadingHTTPServer((host, port), make_handler(controller))
    server.daemon_threads = True
    return server, controller
