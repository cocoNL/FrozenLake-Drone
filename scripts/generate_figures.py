"""Generate high-resolution report & slide figures from verified models and benchmark results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from frozenlake_drone.core import GridMap, MapAction, repo_root
from frozenlake_drone.rl import load_model_bundle

# Configure Chinese font fallback cleanly on Windows / Linux / macOS
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_learning_curves(models_dir: Path, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=180)
    panels = [
        ("4x4 Deterministic", ["qlearning_4x4_det", "sarsa_4x4_det"]),
        ("4x4 Stochastic (stay_in_place)", ["qlearning_4x4_stoch", "sarsa_4x4_stoch", "doubleq_4x4_stoch"]),
        ("8x8 Deterministic", ["qlearning_8x8_det", "sarsa_8x8_det"]),
        ("8x8 Stochastic (stay_in_place)", ["qlearning_8x8_stoch", "sarsa_8x8_stoch", "doubleq_8x8_stoch"]),
    ]
    colors = {"q_learning": "#0284c7", "sarsa": "#ea580c", "double_q": "#16a34a"}
    labels = {"q_learning": "Q-Learning", "sarsa": "SARSA", "double_q": "Double Q-Learning"}

    for ax, (title, model_ids) in zip(axes.flat, panels):
        for mid in model_ids:
            try:
                bundle = load_model_bundle(mid, models_dir)
            except FileNotFoundError:
                continue
            curve = bundle.metadata["training"]["learning_curve"]
            xs = [pt["episode"] for pt in curve]
            ys = [pt["success_rate"] * 100.0 for pt in curve]
            algo = bundle.algorithm
            ax.plot(xs, ys, label=labels.get(algo, algo), color=colors.get(algo, "#334155"), linewidth=2.0)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("训练回合数 (Episode)")
        ax.set_ylabel("窗口成功率 (%)")
        ax.set_ylim(-3, 105)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", frameon=True)

    fig.suptitle("FrozenLake 不同规模与模式下的训练收敛曲线（离线 CPU 实测）", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path)
    plt.close(fig)


def plot_algorithm_and_cross_comparison(summary_path: Path, out_path: Path) -> None:
    rows = json.loads(summary_path.read_text(encoding="utf-8"))
    by_label = {r["eval_label"]: r for r in rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=180)

    # Panel 1: Stochastic 4x4 & 8x8 algorithm outcome breakdown (Goal / Hole / Timeout)
    groups = [
        ("4x4\nQ-Learn", "qlearning_4x4_stoch"),
        ("4x4\nSARSA", "sarsa_4x4_stoch"),
        ("4x4\nDouble-Q", "doubleq_4x4_stoch"),
        ("4x4\nVI最优", "vi_4x4_stoch"),
        ("8x8\nQ-Learn", "qlearning_8x8_stoch"),
        ("8x8\nSARSA", "sarsa_8x8_stoch"),
        ("8x8\nDouble-Q", "doubleq_8x8_stoch"),
        ("8x8\nVI最优", "vi_8x8_stoch"),
    ]
    x = np.arange(len(groups))
    goals = [by_label[k]["success_rate"] * 100 for _, k in groups if k in by_label]
    holes = [by_label[k]["hole_rate"] * 100 for _, k in groups if k in by_label]
    tos = [by_label[k]["timeout_rate"] * 100 for _, k in groups if k in by_label]
    names = [n for n, k in groups if k in by_label]
    x = np.arange(len(names))

    ax1.bar(x, goals, label="到达目标 (Goal)", color="#10b981")
    ax1.bar(x, holes, bottom=goals, label="掉入冰洞 (Hole)", color="#ef4444")
    ax1.bar(x, tos, bottom=np.array(goals) + np.array(holes), label="超时截断 (Timeout)", color="#f59e0b")
    for idx, g in enumerate(goals):
        ax1.text(idx, g / 2, f"{g:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.5)
    ax1.set_ylabel("占比 (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("随机模式（500 独立回合）各算法结局构成对比", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel 2: Cross-transfer & boundary-rule impact
    cross_items = [
        ("4x4确定策略\n直接跑随机", "cross_det4_in_stoch4", "#dc2626"),
        ("4x4随机策略\n(Stay规则)", "qlearning_4x4_stoch", "#0284c7"),
        ("4x4随机策略\n(Resample规则)", "qlearning_4x4_stoch_resample", "#7c3aed"),
        ("4x4跨边界\nStay→Resample", "cross_stay4_in_resample4", "#d97706"),
        ("8x8确定策略\n直接跑随机", "cross_det8_in_stoch8", "#b91c1c"),
        ("8x8随机策略\n(Stay规则)", "qlearning_8x8_stoch", "#0369a1"),
    ]
    c_names = [n for n, k, _ in cross_items if k in by_label]
    c_vals = [by_label[k]["success_rate"] * 100 for _, k, _ in cross_items if k in by_label]
    c_cols = [c for _, k, c in cross_items if k in by_label]
    cx = np.arange(len(c_names))
    bars = ax2.bar(cx, c_vals, color=c_cols, width=0.58)
    for b, val in zip(bars, c_vals):
        ax2.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(cx)
    ax2.set_xticklabels(c_names, fontsize=8.5)
    ax2.set_ylabel("独立测试成功率 (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("模式失配与边界规则一致性对成功率的影响", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_policy_heatmaps(models_dir: Path, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 11.5), dpi=180)
    specs = [
        ("4x4 Deterministic · Q-Learning", "qlearning_4x4_det"),
        ("4x4 Stochastic · Q-Learning (防滑避险策略)", "qlearning_4x4_stoch"),
        ("8x8 Deterministic · 标准稀疏奖励 Q-Learning", "qlearning_8x8_det"),
        ("8x8 Deterministic · 加权最短安全路径 Q-Learning", "qlearning_8x8_weighted_det"),
    ]
    arrow_dx = {0: -0.32, 1: 0.0, 2: 0.32, 3: 0.0}
    arrow_dy = {0: 0.0, 1: 0.32, 2: 0.0, 3: -0.32}

    for ax, (title, mid) in zip(axes.flat, specs):
        bundle = load_model_bundle(mid, models_dir)
        gmap = GridMap.load(bundle.map_name)
        vals = bundle.policy.state_values().reshape(gmap.rows, gmap.cols)
        greedy = bundle.policy.greedy_action_map()

        vmin = float(np.min(vals))
        vmax = float(np.max(vals))
        if abs(vmax - vmin) < 1e-9:
            vmax = vmin + 1.0
        cmap = plt.get_cmap("YlGnBu")
        ax.imshow(vals, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")

        for r in range(gmap.rows):
            for c in range(gmap.cols):
                ch = gmap.cell_at(r, c)
                s = gmap.pos_to_state(r, c)
                if ch == "H":
                    ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#1e293b", alpha=0.95))
                    ax.text(c, r, "H", ha="center", va="center", color="#f87171", fontsize=11, fontweight="bold")
                elif ch == "G":
                    ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#059669", alpha=0.95))
                    ax.text(c, r, "G", ha="center", va="center", color="white", fontsize=12, fontweight="bold")
                else:
                    norm_v = (float(vals[r, c]) - vmin) / (vmax - vmin)
                    rgba = cmap(norm_v)
                    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    arrow_color = "#f8fafc" if lum < 0.52 else "#0f172a"
                    a = greedy[s]
                    ax.arrow(
                        c - arrow_dx[a] * 0.35,
                        r - arrow_dy[a] * 0.35,
                        arrow_dx[a] * 0.7,
                        arrow_dy[a] * 0.7,
                        head_width=0.18,
                        head_length=0.16,
                        fc=arrow_color,
                        ec=arrow_color,
                        linewidth=1.6,
                    )
                    if ch == "S":
                        ax.text(
                            c - 0.36,
                            r - 0.36,
                            "S",
                            color="#facc15" if lum < 0.52 else "#dc2626",
                            fontsize=10,
                            fontweight="bold",
                        )

        # Trace deterministic greedy rollout trajectory for deterministic maps
        if bundle.mode.value == "deterministic":
            r, c = gmap.start_pos
            path_r, path_c = [r], [c]
            seen = {(r, c)}
            for _ in range(gmap.num_states * 2):
                a = MapAction(greedy[gmap.pos_to_state(r, c)])
                dr, dc = a.delta
                nr, nc = r + dr, c + dc
                if not gmap.in_bounds(nr, nc):
                    break
                r, c = nr, nc
                path_r.append(r)
                path_c.append(c)
                if gmap.cell_at(r, c) in ("G", "H") or (r, c) in seen:
                    break
                seen.add((r, c))
            ax.plot(path_c, path_r, color="#fb7185", linewidth=3.0, alpha=0.92, marker="o", markersize=4.5)

        ax.set_xticks(range(gmap.cols))
        ax.set_yticks(range(gmap.rows))
        ax.set_xticks(np.arange(-0.5, gmap.cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, gmap.rows, 1), minor=True)
        ax.grid(which="minor", color="#cbd5e1", linewidth=0.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_title(title, fontsize=11, fontweight="bold")

    fig.suptitle("Q-Learning 状态价值热力图与贪心策略对比（红线为确定性规划轨迹）", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    root = repo_root()
    models_dir = root / "models"
    summary_path = root / "data" / "benchmarks" / "benchmark_summary.json"
    fig_dir = root / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_learning_curves(models_dir, fig_dir / "learning_curves.png")
    if summary_path.is_file():
        plot_algorithm_and_cross_comparison(summary_path, fig_dir / "algorithm_and_cross_comparison.png")
    plot_policy_heatmaps(models_dir, fig_dir / "policy_heatmaps.png")
    print(f"Generated figures in {fig_dir}")


if __name__ == "__main__":
    main()
