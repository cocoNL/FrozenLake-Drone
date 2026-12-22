# 实验报告草稿：强化学习算法原理、软件系统设计与离线验证（A · 曹淇涵部分）

> **致统稿人（D）**：本文档基于已实现代码与本机离线实测结果编写，可直接整合为总实验报告的「算法原理」「软件架构与关键设计」「离线仿真实验结果与分析」及「代码运行说明」章节。文中涉及真实无人机飞行误差、场地校准参数与实拍表现的部分均已显式标注 **[待实验室真机实测补充]**，未做任何虚构。

---

## 一、问题建模与强化学习算法原理

### 1.1 FrozenLake 马尔可夫决策过程（MDP）建模
将无人机飞越冰湖任务建模为离散有限马尔可夫决策过程 $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$：

- **状态空间 $\mathcal{S}$**：由 $H \times W$ 网格坐标 $(r, c)$ 映射为离散状态编号 $s = r \cdot W + c$。其中标准 4×4 场地包含 16 个状态（4 个冰洞 `H`），标准 8×8 场地包含 64 个状态（10 个冰洞 `H`）。
- **动作空间 $\mathcal{A}$**：与 Gym / Gymnasium `FrozenLake-v1` 保持一致的 4 个离散网格动作：`0=LEFT`、`1=DOWN`、`2=RIGHT`、`3=UP`。
- **状态转移核 $P(s' \mid s, a)$**：
  - **Deterministic 模式**：执行动作 $a_{\text{exec}} = a$（概率为 1）。
  - **Stochastic 模式**：受风力/冰面打滑扰动，实际执行动作从 $\{ (a-1)\bmod 4,\; a,\; (a+1)\bmod 4 \}$ 中等概率（各 $1/3$）采样。
- **奖励函数 $R(s, a, s')$**：
  - 标准稀疏奖励：到达目标格 `G` 得 $+1$，其余每步（包括安全冰 `F` 与冰洞 `H`）为 $0$，折扣因子 $\gamma = 0.99$。
  - **扩展加权安全路径奖励**（对应课件第 37 页进阶要求）：为紧邻冰洞的格点设置更高通行权重 $w(r,c) > 1$，并引入微小步长代价 $c_{\text{step}}$，使进入安全格 $(r,c)$ 的即时奖励为 $-c_{\text{step}} \cdot w(r,c)$、掉洞惩罚为 $-0.5$、到达目标为 $+1.0$，引导策略在保持最短步数的同时自动远离冰洞边缘。

### 1.2 核心算法与对比算法设计
为深入分析不同算法在确定性与强随机冰湖中的优缺点，本项目在同一统一转移核上实现了四类求解器：

1. **Q-Learning（课程基础算法，Off-policy TD 控制）**：
   $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \Big[ R_{t+1} + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \Big]$$
   配合线性衰减的 $\epsilon$-greedy 探索（$1.0 \to 0.02$）与指数衰减学习率 $\alpha$，并在探索期对相等 Q 值采用随机打破平局，显著加快 8×8 稀疏奖励环境下的首次到达探索速度。
2. **SARSA（On-policy TD 控制）**：使用实际采样的下一步动作 $Q(s_{t+1}, a_{t+1})$ 构造 TD 目标，策略评估直接包含探索动作的风险，可用于对比 Off-policy 与 On-policy 在高风险随机冰面上的表现差异。
3. **Double Q-Learning（双 Q 表去偏控制）**：维护 $Q_A$ 与 $Q_B$ 两张 Q 表，以 $0.5$ 概率随机交替更新，用一张表选最优动作、另一张表估计价值，缓解单表 $\max$ 算子在随机转移噪声下的正向过高估计（Overestimation Bias）。
4. **Value Iteration（精确动态规划理论基准）**：直接利用 `TransitionKernel` 的精确转移概率表进行贝尔曼最优迭代直至 $\Delta < 10^{-10}$，得到当前 MDP 下的**理论最优策略上限**，用于定量衡量无模型强化学习算法的收敛差距。

---

## 二、关键工程问题与软件架构设计

### 2.1 系统总体架构
软件仓库采用分层解耦架构，确保训练、离线评估、模拟演示、可视化地面站与未来真机控制共用同一套决策与状态更新核心：

```text
configs/ (地图 JSON + 场地校准参数)
    │
    ▼
core/ (MapAction/BodyDirection/ProtocolMoveDir 解耦 + 单点随机 TransitionKernel)
    ├──► rl/ (Q-Learning / SARSA / Double-Q / Value Iteration + 模型校验 + 批量评测)
    └──► mission/MissionRunner (唯一闭环执行引擎：策略查表 → 单点转移 → 控制执行 → 位置追踪)
            ├──► drone/MockDroneController (默认离线模拟器，支持确定性故障注入)
            ├──► drone/FH0CSerialDroneController (修复版 FH0C V6 串口驱动，显式真机门禁)
            └──► ui/ (零外网依赖本地 HTTP+SSE 服务端 + Retina Canvas 地面站前端)
```

### 2.2 解决的核心技术难题

1. **单点随机化与边界规则一致性（避免双重打滑与训练/实飞失配）**
   - **问题**：课程第十六周说明文档的示例在应用层用 `choice()` 产生随机偏移并做越界重采样，若再把动作送入 `is_slippery=True` 的 Gym 环境会导致**双重随机化**；此外，越界重采样（`resample_in_bounds`）与 Gym 默认触界原地停留（`stay_in_place`）对应不同的转移矩阵 $P(s'|s,a)$。
   - **解决**：全系统仅在 `TransitionKernel.sample_transition()` **唯一一处**产生随机偏移。默认采用与 Gymnasium `FrozenLake-v1` 100% 数学等价的 `stay_in_place` 规则（已通过全状态-动作 $P$ 矩阵逐项单元测试），当随机偏移指向场地外时产生位移 $\Delta=(0,0)$，控制层下发原地悬停 `HOLD` 而不发送任何越界移动指令，既忠实于标准 MDP 又绝对安全。同时完整支持 `resample_in_bounds` 作为可配置选项，并将 `boundary_policy` 与 `map_hash` 写入模型 `metadata.json`，加载时强制校验一致性。

2. **三套方向编号严格隔离与场地镜像视角适配**
   - 严格区分 **Gym 地图动作编号**（`0=左, 1=下, 2=右, 3=上`）、**无人机机身方向**（白臂为前：`FORWARD/BACK/LEFT/RIGHT/HOLD`）和 **FH0C 串口协议 `CMD=0x05` 方向字节**（`1=前, 2=后, 3=左, 4=右`），通过可配置的 `heading_preset` 映射表显式转换。
   - 针对课程说明文档/示例视频中“机头沿 `row` 递增前飞、右侧沿 `col` 递增右飞”与标准俯视图之间的镜像差异，在地面站提供 **Gym 标准视图 `(0,0)左上` ↔ 实机飞手视角 `(0,0)左下`** 一键切换，方便现场核对真机运动。

3. **第十五周串口协议代码缺陷审计与位置不确定安全暂停机制**
   - 修复了第十五周原版 `CommandConstructor.py` 与 `SerialThread.py` 中 17 个未实现方法、缺失 `vision_mode(3)`、`ThreadLocal.exit_queue` 误为类属性共享、`join_cmd` 忽略 `CmdType` 导致畸形起飞帧、重启后 `order_count` 与飞控碰撞、无遥测新鲜度判定及直接运行自动起飞等全部隐患。
   - **实机位置推算与异常处理**：明确指令编号 `order_count` 回传仅代表飞控收包 ACK，不直接等同于位移完成。正常执行后按已确认动作推算网格位置并显式标注为 **估计位置（轨迹推算）**；同时预留可开关的 `AprilTagVerifier`（默认关闭，待现场验证标签家族与映射后再启用）。一旦发生 **超时（`TIMEOUT`）、飞行中失败（`FAILED`）或 AprilTag 位置冲突**，`MissionRunner` 立即置位 `PAUSED` 并锁定后续自主指令，要求操作员现场目视核对后手动确认位置或触发安全降落，杜绝盲飞。

4. **面向课堂演示与同框录像的 100% 离线地面站界面**
   - 针对课程示例视频中窗口偏小、白底在手机拍摄下严重过曝、不显示历史轨迹且看不出随机打滑等问题，采用零外部 CDN 的本地 Web + HiDPI Canvas 架构，默认深色高对比主题（支持切换投影仪亮色主题与全屏录像大字模式），实时绘制完整飞行轨迹（正常步实线、随机偏移橙色虚线、触界回弹环）、意图/实际动作大字看板、4 动作 Q 值条形图、可选策略箭头与状态价值热力图，并支持历史轨迹回放与可视化地图编辑。

---

## 三、离线 CPU 训练与对比实验结果

以下全部数据均在本机 CPU 上使用 `scripts/train_all.py` 与 `scripts/run_benchmarks.py` 实测获得（随机模式每组 500 独立回合，`eval_seed=3000`；确定性模式每组 50 回合；步数上限 4×4 为 100 步、8×8 为 256 步）。

### 3.1 核心模型与多算法离线对比表

| 实验标签 | 算法 | 地图 | 模式 | 边界规则 | 训练耗时(s) | 到达目标 (%) | 掉入冰洞 (%) | 超时 (%) | 步数均值（仅成功） | 步数均值（全回合） | 平均奖励 |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qlearning_4x4_det` | Q-Learning | 4×4 标准 | Deterministic | `stay_in_place` | 0.05 | **100.0%** | 0.0% | 0.0% | **6.00** | 6.00 | 1.000 |
| `qlearning_4x4_stoch` | Q-Learning | 4×4 标准 | Stochastic | `stay_in_place` | 1.72 | **74.0%** | 15.4% | 10.6% | 38.60 | 45.13 | 0.740 |
| `sarsa_4x4_stoch` | SARSA | 4×4 标准 | Stochastic | `stay_in_place` | 1.49 | 72.8% | 20.2% | 7.0% | 37.48 | 42.08 | 0.728 |
| `doubleq_4x4_stoch` | Double-Q | 4×4 标准 | Stochastic | `stay_in_place` | 2.66 | **74.0%** | 15.4% | 10.6% | 38.60 | 45.13 | 0.740 |
| `vi_4x4_stoch` | Value Iter (最优上限) | 4×4 标准 | Stochastic | `stay_in_place` | 0.07 | 74.0% | 15.6% | 10.4% | 38.58 | 44.99 | 0.740 |
| `qlearning_4x4_stoch_resample` | Q-Learning | 4×4 标准 | Stochastic | `resample_in_bounds` | 1.03 | **81.0%** | 17.4% | 1.6% | 28.09 | 29.26 | 0.810 |
| `vi_4x4_stoch_resample` | Value Iter (最优上限) | 4×4 标准 | Stochastic | `resample_in_bounds` | 0.05 | 81.0% | 17.4% | 1.6% | 28.09 | 29.26 | 0.810 |
| `qlearning_8x8_det` | Q-Learning | 8×8 标准 | Deterministic | `stay_in_place` | 0.79 | **100.0%** | 0.0% | 0.0% | **14.00** | 14.00 | 1.000 |
| `qlearning_8x8_weighted_det` | Q-Learning (加权) | 8×8 加权 | Deterministic | `stay_in_place` | 1.15 | **100.0%** | 0.0% | 0.0% | **14.00** | 14.00 | 0.787 |
| `qlearning_8x8_stoch` | Q-Learning | 8×8 标准 | Stochastic | `stay_in_place` | 13.64 | **90.4%** | 8.4% | 1.2% | 84.15 | 85.20 | 0.904 |
| `sarsa_8x8_stoch` | SARSA | 8×8 标准 | Stochastic | `stay_in_place` | 14.89 | 77.2% | 22.8% | 0.0% | 79.76 | 78.77 | 0.772 |
| `doubleq_8x8_stoch` | Double-Q | 8×8 标准 | Stochastic | `stay_in_place` | 21.28 | 86.0% | 13.4% | 0.6% | 84.29 | 84.87 | 0.860 |
| `vi_8x8_stoch` | Value Iter (最优上限) | 8×8 标准 | Stochastic | `stay_in_place` | 0.40 | 90.4% | 8.4% | 1.2% | 83.81 | 84.91 | 0.904 |
| `cross_det4_in_stoch4` | Q-Learning (跨模式) | 4×4 标准 | Det→Stoch | `stay_in_place` | — | **4.2%** | **95.8%** | 0.0% | 11.43 | 5.43 | 0.042 |
| `cross_det8_in_stoch8` | Q-Learning (跨模式) | 8×8 标准 | Det→Stoch | `stay_in_place` | — | **0.2%** | **99.8%** | 0.0% | 92.00 | 18.38 | 0.002 |

![训练收敛曲线](figures/learning_curves.png)
![随机模式算法结局与模式失配对比](figures/algorithm_and_cross_comparison.png)
![状态价值热力图与贪心策略对比](figures/policy_heatmaps.png)

### 3.2 关键实验现象与算法优缺点分析

1. **收敛质量达到动态规划理论最优**：在 4×4 与 8×8 的确定性与随机性全部 4 组标准场景中，经过学习率与探索率退火调优后的 Q-Learning 均收敛至与精确动态规划（Value Iteration）**完全一致的成功率**（4×4 随机 74.0%、8×8 随机 90.4%、4×4 确定 6 步、8×8 确定 14 步）。
2. **随机模式“反直觉避险策略”的机理**：由状态价值热力图可见，4×4 随机模式下策略在 `(0,0)` 与 `(1,0)` 附近反而优先选择 `LEFT`（贴着左侧安全墙），在 `(0,1)~(0,3)` 选择 `UP`（贴着顶墙），利用垂直打滑特性将垂直分量投影到墙体安全区，从而避免直接向右侧冰洞 `(1,1)` 滑落。若直接把确定性策略搬到随机环境，成功率暴跌至 **4.2%（4×4）** 与 **0.2%（8×8）**，几乎必然掉洞。
3. **边界规则差异的定量影响**：相比标准 `stay_in_place`（4×4 随机成功率 74.0%、超时 10.6%、平均触界停留 18.15 次），课程 PDF 风格 `resample_in_bounds` 消除了原地撞墙耗时，使成功率升至 **81.0%**、超时降至 **1.6%**、成功步数均值由 38.60 步缩短至 **28.09 步**。工程中必须在训练、评测与实机飞行三环节保持边界规则严格一致。
4. **加权安全路径对真机飞行的实用价值**：在 8×8 确定性地图上，无权重稀疏奖励 Q-Learning 虽然同样走了 14 步最短路径，但轨迹穿越中间冰洞密集通道（紧擦多个锥桶边缘）；引入冰洞邻接风险权重后，策略保持 14 步最优长度的同时自动改走右上外围开阔安全走廊，大幅降低了真实四旋翼横向漂移撞桶风险。
5. **表格型 Q-Learning 的局限与改进方向**：
   - **优点**：实现简洁、无需环境转移模型（Model-free）、在小规模离散网格上 CPU 数秒即可收敛到近乎最优，且策略透明可解释（可直接审查每格 Q 值与箭头）。
   - **局限**：状态空间随网格尺寸呈平方增长，且稀疏奖励在大地图（8×8 随机）中早期随机游走几乎无法触及目标，需要大量回合（80,000 回合）才能传播价值信号；此外表格法无法直接利用无人机连续位置/速度/姿态等高维观测。
   - **改进方向**：结合课程进阶内容，可在更大或连续状态空间中引入奖励塑形（如势能 Shaping）、Double DQN / 优先经验回放（PER）或将离散规划器与底层闭环光流/AprilTag 位置控制器分层结合。

### 3.3 尚待实验室真机实测补充的内容
- **[待实验室真机实测补充]** 实际场地单格距离、巡航速度、步间稳定时长与单步/累计定位漂移测量表（由 B、C 实测，D 整理）。
- **[待实验室真机实测补充]** 实机 Deterministic 与 Stochastic 两种模式飞越冰湖的实际成功率、轨迹误差对比及一镜到底实拍截图。
- **[待实验室真机实测补充]** 现场地垫 AprilTag 标签家族识别稳定性测试及是否开启标签校验的最终结论。

---

## 四、代码复现与运行说明（可直接附入报告附录）

1. **环境安装**：Python 3.10～3.12（本机验证版本 Python 3.12.4），在仓库根目录 `FrozenLake-Drone/` 执行：
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   pip install --no-deps -e .
   ```
2. **启动离线实时可视化地面站（演示 Deterministic 与 Stochastic）**：
   ```powershell
   python -m frozenlake_drone ui
   ```
3. **复跑全部训练、批量对比评测、图表生成与单元测试**：
   ```powershell
   pytest -v
   python scripts/train_all.py
   python scripts/run_benchmarks.py
   python scripts/generate_figures.py
   ```
4. **真机模式启动（仅限实验室由飞控负责人 B 确认环境安全后执行）**：
   ```powershell
   python -m frozenlake_drone demo --model qlearning_4x4_det --backend real --port COM5 --confirm-real-flight
   ```
