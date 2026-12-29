# FrozenLake-Drone｜无人机飞越冰湖强化学习控制系统

[加权冰湖与预算规划实验](experiments/README.md) · [实验报告](experiments/实验报告.pdf) · [五组仿真回看](experiments/results/platform_sdk/energy/play.html)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

中山大学智能工程学院 · 智能机器人实验（第 16～17 周大作业）
负责人（项目搭建 / 算法与训练 / 可视化与集成）：**曹淇涵（A）** · 协作分工见组内分工计划（B 飞行控制 / C 场地与视频 / D 实验与报告）。

> **安全提示**：本项目及全部自动化测试默认使用离线模拟设备（`MockDroneController`），**绝不自动打开任何真实串口或下发真机控制指令**。启用真实 FH0C 串口控制必须到实验室由 B/C 确认安全条件后显式传入 `--backend real --confirm-real-flight`。

---

## 一、最快启动并查看两种模式演示

### 1. 环境准备（任选其一，支持 Windows / Linux / macOS，Python >= 3.10）

```powershell
# 方式 A：直接复现（推荐 uv 或标准 venv）
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-deps -e .

# 方式 B：使用 Conda（与课程《环境的安装和配置.pdf》一致，建议使用 Python 3.10~3.12）
conda create -n frozenlake python=3.12 -y
conda activate frozenlake
pip install -r requirements.txt
pip install --no-deps -e .
```

### 2. 一键启动 100% 离线实时可视化地面站（推荐演示入口）

```powershell
python -m frozenlake_drone ui
```

启动后自动打开 `http://127.0.0.1:8765/`（纯本地静态资源，**零外部 CDN**，断网环境下完全可用）：

- **查看 Deterministic 演示**：左上选择地图 `4x4_standard` 或 `8x8_standard`（以及加权安全路径 `8x8_weighted`），模式选 `Deterministic`，模型选 `auto`，点击 **加载配置 → ▶ 开始演示**。
- **查看 Stochastic 演示**：模式切换为 `Stochastic`，模型选 `auto`，点击 **加载配置 → ▶ 开始演示**。右侧大字看板实时展示 **策略意图 (Intended) vs 实际转移 (Actual)**、机身/协议方向编号、**随机偏移重规划横幅**、**触界原地悬停提示** 及 4 动作实时 Q 值条形图。点击 **🎲 随机换种子** 可连续展示随机模式下的成功与掉洞案例。
- **同框实拍优化**：按快捷键 **`H`** 或点击顶部 **录像大字模式** 切换全屏高对比度 HUD；切换 **飞手视角 `(0,0)左下`** 与地面垫物理方位一一对应。
- **异常安全闭环演示**：展开左侧 **离线异常注入测试** 抽屉，可随时预约 `timeout` / `failed_mid_flight` / `apriltag_mismatch`，验证位置不确定时自动暂停并弹出人工确认/安全降落面板。

### 3. 命令行快速跑通 4 组核心组合（无需浏览器）

```powershell
python -m frozenlake_drone list
python -m frozenlake_drone demo --model qlearning_4x4_det --seed 42
python -m frozenlake_drone demo --model qlearning_4x4_stoch --seed 42
python -m frozenlake_drone demo --model qlearning_8x8_det --seed 42
python -m frozenlake_drone demo --model qlearning_8x8_stoch --seed 42
```

---

## 二、项目目录结构与组员交接索引

```text
FrozenLake-Drone/
├── configs/
│   ├── arena_default.json            # 场地与飞行校准参数（B/C 现场校准后更新）
│   └── maps/                         # 4x4/8x8 标准地图与加权安全路径地图（C 维护）
├── src/frozenlake_drone/
│   ├── core/                         # 坐标/动作/协议类型、地图校验、统一单点随机转移核 TransitionKernel
│   ├── rl/                           # Q-Learning / SARSA / Double-Q / Value Iteration、模型保存与兼容性校验、批量评测
│   ├── drone/                        # DroneController 抽象接口、MockDroneController、修复版 FH0C 串口协议与驱动
│   ├── mission/                      # MissionRunner（CLI/UI/仿真/真机共用唯一闭环控制引擎）
│   ├── ui/                           # 零外网依赖本地 HTTP+SSE 服务端与 Retina Canvas 离线地面站前端
│   └── cli.py                        # 统一命令行入口（list / train / eval / demo / ui）
├── models/                           # 已验证的 18 组轻量 Q 表与元数据（可直接加载演示或供 D 评测）
├── data/benchmarks/                  # 离线对比实验汇总 CSV/JSON、每回合明细与示例轨迹
├── examples/b_controller_example.py  # B 同学控制模块接入与 FakeSerialTransport 离线测试示例
├── scripts/                          # 一键全量复现脚本（train_all.py / run_benchmarks.py / generate_figures.py）
├── docs/
│   ├── interface_for_B.md            # 【交接给 B】控制接口约定、FH0C 协议审计、联调与校准清单
│   ├── arena_guide_for_C.md          # 【交接给 C】地图 JSON 规范、坐标系/朝向对照、同框录屏指南
│   ├── experiment_guide_for_D.md     # 【交接给 D】批量评测入口、CSV/JSON 字段字典与对比实验脚本
│   ├── report_algorithm_and_software.md  # 【交接给 D 统稿】A 负责的算法原理、软件设计与运行说明章节
│   └── figures/                      # 已生成的训练曲线、算法对比与策略热力图（高分 PNG）
└── tests/                            # 全套离线单元测试与 HTTP 集成测试（pytest）
```

---

## 三、从头复现训练、批量评测与测试

```powershell
# 1. 运行全套离线单元测试与接口集成测试（严禁占用真实串口）
pytest -v

# 2. 从头重新训练全部 18 组模型（CPU 耗时约 1 分钟，固定随机种子完全可复现）
python scripts/train_all.py

# 3. 批量运行 500 回合独立对比实验并导出 CSV/JSON（供 D 分析）
python scripts/run_benchmarks.py

# 4. 生成报告与演示用高清图表（输出到 docs/figures/）
python scripts/generate_figures.py

# 5. 运行 B 同学离线控制接口示例
python examples/b_controller_example.py
```

单模型训练与独立评测 CLI 示例：

```powershell
python -m frozenlake_drone train --map 4x4_standard --mode stochastic --algorithm q_learning --seed 42 --model-id my_q4_stoch
python -m frozenlake_drone eval --model qlearning_4x4_stoch --episodes 500 --seed 3000 --export-dir data/benchmarks/custom_eval
```

---

## 四、团队 Git 分支与 Pull Request 协作规范

1. **`main` 分支始终保持可离线运行且 `pytest -v` 全部通过**，实机飞行期间使用稳定版本，现场改动在轮次结束后再合入。
2. 各成员从 `main` 切功能分支开发，完成后提 Pull Request 合并：
   - B（飞行控制）：`feat/b-real-drone-calibration`（优先在 `src/frozenlake_drone/drone/` 与 `configs/arena_default.json` 迭代）
   - C（场地与配置）：`feat/c-arena-maps`（更新 `configs/maps/*.json` 与 `configs/arena_default.json`）
   - D（实验与报告）：`feat/d-analysis-and-report`（扩展 `scripts/`、`data/benchmarks/` 与 `docs/`）
3. **PR 合并前验收清单**：
   - 运行 `pytest -v` 全部通过（无真机依赖，不触碰真实串口）；
   - 不提交 `.venv/`、`__pycache__/`、临时抓包大日志、密钥凭据或课程原始 PPT/视频文件；
   - 若修改地图或控制参数，附上模拟演示验证记录或现场实测记录表。

---

## 五、许可证（License）

本项目采用 **MIT + NO CLAUDE License（`MITNC-1.0` / `LicenseRef-MITNC-1.0`）**，详见根目录 [LICENSE](LICENSE) 文件。

