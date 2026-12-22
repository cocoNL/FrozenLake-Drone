# 交付给 D（批量对比实验、数据分析与报告汇总）的使用指南

> **文档目的**：第一套完整模型、离线批量评测入口、标准化 CSV/JSON 数据集及高清图表已全部就绪，D 同学可立即开展统计分析、补充消融实验与报告统稿，无需等待实机联调结束。

---

## 一、已就绪的数据与产物位置

1. **已验证模型目录**：`models/`（共 18 组模型，每组含 `q_table.npz` 与完整 provenance `metadata.json`）：
   - 核心 4 组 Q-Learning：`qlearning_4x4_det`, `qlearning_4x4_stoch`, `qlearning_8x8_det`, `qlearning_8x8_stoch`
   - 精确动态规划理论上限（Value Iteration）：`vi_4x4_det`, `vi_4x4_stoch`, `vi_8x8_det`, `vi_8x8_stoch`
   - 算法对比组（SARSA / Double Q-Learning）：`sarsa_4x4_det`, `sarsa_4x4_stoch`, `doubleq_4x4_stoch`, `sarsa_8x8_det`, `sarsa_8x8_stoch`, `doubleq_8x8_stoch`
   - 边界规则对比组（课程 PDF `resample_in_bounds`）：`qlearning_4x4_stoch_resample`, `vi_4x4_stoch_resample`
   - 加权最短安全路径扩展组：`qlearning_4x4_weighted_det`, `qlearning_8x8_weighted_det`
2. **批量对比实验汇总表**：
   - `data/benchmarks/benchmark_summary.csv`（Excel / Pandas / Origin 可直接打开，UTF-8 BOM 编码无中文乱码）
   - `data/benchmarks/benchmark_summary.json`
   - `data/benchmarks/episodes/<eval_label>_episodes.csv`（每组 500 独立回合逐回合明细，**完整保留全部成功、掉洞和超时失败案例**）
   - `data/benchmarks/sample_episodes/*.json`（含确定性、随机性成功与随机性掉洞失败的完整逐步骤 JSON 样例）
3. **报告图表与 A 负责的草稿章节**：
   - 图表：`docs/figures/learning_curves.png`、`docs/figures/algorithm_and_cross_comparison.png`、`docs/figures/policy_heatmaps.png`
   - 草稿章节：`docs/report_algorithm_and_software.md`（可直接整合进总报告）

---

## 二、批量评测与自定义实验命令

### 1. 一键复跑全部 22 组标准 + 跨模式/跨边界对比实验
```powershell
python scripts/run_benchmarks.py
python scripts/generate_figures.py
```

### 2. 对任意模型跑自定义回合数/随机种子的独立评测并导出 CSV
```powershell
# 示例：用新随机种子 9999 对 4x4 随机 Q-Learning 跑 1000 独立回合
python -m frozenlake_drone eval `
  --model qlearning_4x4_stoch `
  --episodes 1000 `
  --seed 9999 `
  --export-dir data/benchmarks/d_extra `
  --export-prefix q4_stoch_1000

# 示例：跨模式失配评测（把确定性策略放到随机环境里测试，需显式加 --allow-mismatch）
python -m frozenlake_drone eval `
  --model qlearning_4x4_det `
  --mode stochastic `
  --allow-mismatch `
  --episodes 500 `
  --seed 4000 `
  --export-dir data/benchmarks/d_extra `
  --export-prefix det4_in_stoch4
```

### 3. 训练自定义超参数消融实验（如不同学习率 α、折扣因子 γ、回合数、随机种子）
```powershell
python -m frozenlake_drone train `
  --map 4x4_standard --mode stochastic --algorithm q_learning `
  --episodes 15000 --alpha 0.2 --gamma 0.95 --seed 123 `
  --model-id ablation_q4_g095 --output-dir outputs/scratch/ablation_models
```

---

## 三、CSV / JSON 数据字段字典（确保统计口径严谨一致）

### 1. 汇总表 `benchmark_summary.csv` 字段说明

| 字段名 | 类型 | 含义与统计口径 |
|---|---|---|
| `eval_label` | str | 实验标签（`native` 原生评测或 `cross_transfer` 跨模式/跨边界测试） |
| `algorithm` | str | 算法：`q_learning` / `sarsa` / `double_q` / `value_iteration` |
| `map_name` / `mode` / `boundary_policy` | str | 地图名、模式（`deterministic`/`stochastic`）、边界规则（`stay_in_place`/`resample_in_bounds`） |
| `num_episodes` / `eval_seed` | int | 独立评测回合数与起始随机种子（第 `i` 回合使用 `eval_seed + i`） |
| `goal_count` / `hole_count` / `timeout_count` | int | **严格三分类结局计数**：到达目标 / 掉入冰洞 / 达到步数上限超时（三者之和恒等于 `num_episodes`） |
| `success_rate` / `hole_rate` / `timeout_rate` | float | 对应比例（0~1） |
| `mean_reward` / `std_reward` | float | 全部回合累计奖励的均值与标准差 |
| `mean_steps_all` / `std_steps_all` | float | **口径 A（全回合）**：包含到达目标、掉洞早停与超时截断在内的所有回合步数统计 |
| `mean_steps_success_only` / `std_steps_success_only` | float \| null | **口径 B（仅成功回合）**：仅统计 `outcome == "goal"` 回合的步数均值/标准差（报告中务必注明统计口径！） |
| `min_steps_success_only` / `max_steps_success_only` | int \| null | 成功回合的最短/最长步数 |
| `mean_slips_all` | float | 每回合平均发生随机偏移的次数 |
| `mean_boundary_blocks_all` | float | 每回合平均触及边界原地悬停的次数（`resample_in_bounds` 下恒为 0） |
| `shortest_safe_path_length` | int | BFS 理论最短安全路径步数（4×4 为 6，8×8 为 14） |
| `training_time_sec` | float | 本机 CPU 实际训练耗时（秒） |

### 2. 逐回合明细表 `*_episodes.csv` 字段说明
每行对应 1 次独立测试回合，包含：`episode_idx, seed, map_name, mode, boundary_policy, algorithm, model_id, outcome (goal/hole/timeout), reached_goal, fell_in_hole, timed_out, steps, slip_count, boundary_block_count, resampled_count, total_reward, final_row, final_col, path_str`。

---

## 四、给 D 的高分分析切入点（紧扣评分标准第 4 项 20 分）

1. **为什么 Q-Learning 已经逼近理论天花板？** 将 Q-Learning 与 Exact Value Iteration（已知转移矩阵的动态规划最优解）并排对比：4×4 随机两者同为 **74.0%**，8×8 随机两者同为 **90.4%**，证明收敛质量接近理论最优。
2. **随机模式下为何必须区分 `steps_all` 与 `steps_success_only`？** 4×4 随机 Q-Learning 的成功回合均值 38.60 步、全回合均值 45.13 步（因为 10.6% 的超时回合均拉满 100 步）；而在跨模式测试 `cross_det4_in_stoch4` 中，`steps_all` 仅 5.43 步不是因为走得快，而是因为 95.8% 的回合前几步就掉进了冰洞！
3. **Off-policy (Q-Learning / Double-Q) vs On-policy (SARSA)**：8×8 随机下 SARSA 成功率（77.2%）低于 Q-Learning（90.4%）与 Double-Q（86.0%），直观揭示了固定探索率下 On-policy 策略在强随机环境中对探索噪声更敏感。
4. **边界规则一致性的工程意义**：实测对比了 Gym 标准 `stay_in_place`（4×4 随机 74.0%、超时 10.6%、成功均值 38.6 步）与课程 PDF `resample_in_bounds`（4×4 随机 81.0%、超时 1.6%、成功均值 28.1 步），并解释了单点随机化防止双重打滑的重要性。
5. **加权最短安全路径对比**：在 8×8 确定性地图上，标准稀疏奖励 Q-Learning 虽然也是 14 步，但路径贴近中间密集冰洞群；引入冰洞邻接风险权重后，仍保持 14 步最短长度，却自动选择外围无障碍安全走廊，显著降低真机横向漂移撞锥桶的风险。
6. **真机实测留白**：本阶段数据全部来自离线 CPU 仿真与 Mock 模拟器，进实验室后由 B/C/D 补测单步位移误差、累计漂移与真机实飞成功率，填入报告实机章节即可。
