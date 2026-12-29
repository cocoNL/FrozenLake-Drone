"""Unified command-line interface for FrozenLake-Drone."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import webbrowser

from frozenlake_drone.core import (
    ArenaConfig,
    BoundaryPolicy,
    ExecutionMode,
    GridMap,
    RewardConfig,
    list_available_maps,
    repo_root,
)
from frozenlake_drone.drone import FH0CSerialDroneController, MockDroneController
from frozenlake_drone.mission import MissionRunner
from frozenlake_drone.rl import (
    TabularPolicy,
    TrainingConfig,
    evaluate_policy,
    export_evaluation_results,
    list_model_bundles,
    load_model_bundle,
    recommended_training_config,
    save_model_bundle,
    train_tabular_agent,
)
from frozenlake_drone.ui import create_server


def _cmd_train(args: argparse.Namespace) -> int:
    grid_map = GridMap.load(args.map)
    mode = ExecutionMode(args.mode)
    bp = BoundaryPolicy(args.boundary_policy)
    rc = RewardConfig(
        goal_reward=args.goal_reward,
        hole_penalty=args.hole_penalty,
        step_cost=args.step_cost,
        use_cell_weights=args.use_cell_weights,
    )
    cfg = recommended_training_config(grid_map, mode, algorithm=args.algorithm, seed=args.seed, reward_config=rc)
    overrides = cfg.to_dict()
    if args.episodes is not None:
        overrides["episodes"] = int(args.episodes)
    if args.alpha is not None:
        overrides["alpha"] = float(args.alpha)
    if args.gamma is not None:
        overrides["gamma"] = float(args.gamma)
    cfg = TrainingConfig.from_dict(overrides)

    result = train_tabular_agent(grid_map, mode, bp, rc, cfg)
    policy = TabularPolicy(result.q_table, algorithm=result.algorithm)
    n_eval = args.eval_episodes if args.eval_episodes is not None else (20 if mode is ExecutionMode.DETERMINISTIC else 500)
    summary, _ = evaluate_policy(
        policy=policy,
        grid_map=grid_map,
        mode=mode,
        boundary_policy=bp,
        reward_config=rc,
        num_episodes=n_eval,
        eval_seed=args.eval_seed,
        model_id=args.model_id or f"{args.algorithm}_{grid_map.name}_{mode.value}",
        training_time_sec=result.training_time_sec,
    )
    model_id = args.model_id or f"{args.algorithm}_{grid_map.name}_{mode.value}"
    out_dir = Path(args.output_dir) if args.output_dir else (repo_root() / "models")
    bundle = save_model_bundle(out_dir, model_id, grid_map, mode, bp, rc, result, summary.to_dict())
    print(json.dumps({"model_id": bundle.model_id, "bundle_dir": str(bundle.bundle_dir), "evaluation": summary.to_dict()}, ensure_ascii=False, indent=2))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    bundle = load_model_bundle(args.model)
    grid_map = GridMap.load(args.map) if args.map else GridMap.load(bundle.map_name)
    mode = ExecutionMode(args.mode) if args.mode else bundle.mode
    bp = BoundaryPolicy(args.boundary_policy) if args.boundary_policy else bundle.boundary_policy
    warnings = bundle.validate_compatibility(grid_map, mode=mode, boundary_policy=bp, strict_mode=not args.allow_mismatch)
    for w in warnings:
        print(f"[WARNING] {w}", file=sys.stderr)

    summary, rows = evaluate_policy(
        policy=bundle.policy,
        grid_map=grid_map,
        mode=mode,
        boundary_policy=bp,
        reward_config=bundle.reward_config,
        num_episodes=args.episodes,
        eval_seed=args.seed,
        model_id=bundle.model_id,
        training_time_sec=bundle.metadata.get("training", {}).get("training_time_sec"),
    )
    print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
    if args.export_dir:
        prefix = args.export_prefix or f"{bundle.model_id}_{mode.value}"
        csv_p, json_p = export_evaluation_results(args.export_dir, prefix, summary, rows)
        print(f"Exported CSV:  {csv_p}")
        print(f"Exported JSON: {json_p}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    bundle = load_model_bundle(args.model)
    grid_map = GridMap.load(args.map) if args.map else GridMap.load(bundle.map_name)
    arena = ArenaConfig.load(args.arena) if args.arena else ArenaConfig.load()
    mode = ExecutionMode(args.mode) if args.mode else bundle.mode
    bp = BoundaryPolicy(args.boundary_policy) if args.boundary_policy else bundle.boundary_policy

    if args.backend == "real":
        if not arena.calibrated or not args.port or args.port != arena.serial.port or args.allow_mismatch:
            print("实机需要标定配置、匹配的串口和严格模型检查，建议使用 experiments/flight_bridge.py。", file=sys.stderr)
            return 2
        if not args.confirm_real_flight:
            print(
                "[SAFETY BLOCK] 启用真实串口控制必须同时显式传入 --confirm-real-flight，"
                "且须先由 B/C 确认场地、电量、无线对频与紧急停桨准备就绪。",
                file=sys.stderr,
            )
            return 2
        if args.port:
            arena.serial.port = args.port
        controller = FH0CSerialDroneController(arena_config=arena, allow_real_serial=True)
    else:
        controller = MockDroneController(
            arena_config=arena,
            grid_map=grid_map,
            step_delay_sec=args.step_delay,
        )

    runner = MissionRunner.from_model_bundle(
        bundle=bundle,
        controller=controller,
        grid_map=grid_map,
        arena_config=arena,
        mode=mode,
        boundary_policy=bp,
        seed=args.seed,
        strict_compatibility=not args.allow_mismatch,
    )
    ep = runner.run_to_completion()
    if args.backend == "real" and runner.in_air and runner.connected:
        runner.abort_and_land("命令行无人工恢复界面，停止移动并请求降落")
        ep = runner.build_episode_record()
    print(
        f"Mission {ep.episode_id} | map={ep.map_name} mode={ep.mode} bp={ep.boundary_policy} "
        f"backend={ep.backend} outcome={ep.outcome} steps={ep.total_steps} slips={ep.slip_count} "
        f"boundary_blocks={ep.boundary_block_count} reward={ep.total_reward}"
    )
    for st in ep.steps:
        slip_tag = " [SLIP]" if st.slipped else ""
        blk_tag = " [BOUNDARY-HOLD]" if st.boundary_blocked else ""
        print(
            f"  step {st.step_index:02d}: {tuple(st.prev_pos)} -> {tuple(st.next_pos)} | "
            f"intend={st.intended_action_name:5s} exec={st.executed_action_name:5s} "
            f"body={st.body_direction:7s} proto={str(st.protocol_dir):>4s} | "
            f"status={st.action_status} src={st.position_source}{slip_tag}{blk_tag}"
        )
    if args.export_json:
        saved = runner.export_episode_json(args.export_json)
        print(f"Saved episode JSON to: {saved}")
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    server, _ctrl = create_server(host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}/"
    print(f"FrozenLake-Drone 离线地面站已启动: {url}")
    print("当前后端: MockDroneController（离线模拟安全模式，未占用任何串口）")
    print("按 Ctrl+C 停止服务。")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭地面站服务...")
    finally:
        server.shutdown()
        server.server_close()
    return 0


def _cmd_list(_args: argparse.Namespace) -> int:
    print("=== 可用地图 (configs/maps) ===")
    for m in list_available_maps():
        print(f"  - {m.name:18s} ({m.rows}x{m.cols}) shortest={m.shortest_safe_path_length()} hash={m.compute_hash()} | {m.display_name}")
    print("\n=== 已保存模型 (models/) ===")
    for b in list_model_bundles():
        ev = b.metadata.get("evaluation") or {}
        succ = ev.get("success_rate")
        succ_s = f"{succ * 100:.1f}%" if isinstance(succ, (int, float)) else "N/A"
        print(f"  - {b.model_id:32s} algo={b.algorithm:15s} map={b.map_name:14s} mode={b.mode.value:13s} bp={b.boundary_policy.value:18s} succ={succ_s}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frozenlake-drone",
        description="无人机飞越冰湖强化学习训练、评测、离线模拟与地面站可视化工具集",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="列出所有可用地图和已训练模型")
    p_list.set_defaults(func=_cmd_list)

    p_train = sub.add_parser("train", help="在本地 CPU 训练并保存 RL 模型")
    p_train.add_argument("--map", default="4x4_standard", help="地图名称或 JSON 路径")
    p_train.add_argument("--mode", choices=["deterministic", "stochastic"], default="deterministic")
    p_train.add_argument("--algorithm", choices=["q_learning", "sarsa", "double_q", "value_iteration"], default="q_learning")
    p_train.add_argument("--boundary-policy", choices=["stay_in_place", "resample_in_bounds"], default="stay_in_place")
    p_train.add_argument("--episodes", type=int, default=None)
    p_train.add_argument("--alpha", type=float, default=None)
    p_train.add_argument("--gamma", type=float, default=None)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--eval-episodes", type=int, default=None)
    p_train.add_argument("--eval-seed", type=int, default=2026)
    p_train.add_argument("--goal-reward", type=float, default=1.0)
    p_train.add_argument("--hole-penalty", type=float, default=0.0)
    p_train.add_argument("--step-cost", type=float, default=0.0)
    p_train.add_argument("--use-cell-weights", action="store_true")
    p_train.add_argument("--model-id", default=None)
    p_train.add_argument("--output-dir", default=None)
    p_train.set_defaults(func=_cmd_train)

    p_eval = sub.add_parser("eval", help="批量独立评测已保存模型并导出 CSV/JSON（供 D 分析）")
    p_eval.add_argument("--model", required=True, help="模型 ID 或目录路径")
    p_eval.add_argument("--map", default=None, help="可选覆盖测试地图（默认使用训练地图）")
    p_eval.add_argument("--mode", choices=["deterministic", "stochastic"], default=None)
    p_eval.add_argument("--boundary-policy", choices=["stay_in_place", "resample_in_bounds"], default=None)
    p_eval.add_argument("--episodes", type=int, default=500)
    p_eval.add_argument("--seed", type=int, default=3000)
    p_eval.add_argument("--allow-mismatch", action="store_true", help="允许跨模式/跨边界对比评测")
    p_eval.add_argument("--export-dir", default=None, help="导出 CSV/JSON 目录")
    p_eval.add_argument("--export-prefix", default=None, help="导出文件前缀")
    p_eval.set_defaults(func=_cmd_eval)

    p_demo = sub.add_parser("demo", help="使用统一闭环控制链路执行单轮任务（默认离线 Mock）")
    p_demo.add_argument("--model", required=True, help="模型 ID 或目录路径")
    p_demo.add_argument("--map", default=None)
    p_demo.add_argument("--arena", default=None)
    p_demo.add_argument("--mode", choices=["deterministic", "stochastic"], default=None)
    p_demo.add_argument("--boundary-policy", choices=["stay_in_place", "resample_in_bounds"], default=None)
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--step-delay", type=float, default=0.0)
    p_demo.add_argument("--backend", choices=["mock", "real"], default="mock")
    p_demo.add_argument("--port", default=None, help="真实串口号（仅 --backend real 且带确认开关时使用）")
    p_demo.add_argument("--confirm-real-flight", action="store_true", help="明确确认已到实验室现场并批准真机串口控制")
    p_demo.add_argument("--allow-mismatch", action="store_true")
    p_demo.add_argument("--export-json", default=None)
    p_demo.set_defaults(func=_cmd_demo)

    p_ui = sub.add_parser("ui", help="启动 100% 离线实时可视化地面站界面")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--no-browser", action="store_true")
    p_ui.set_defaults(func=_cmd_ui)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
