# 交付给 B（飞行控制）的接口约定、协议审计与联调指南

> **文档目的**：让 B 同学可以**完全独立开发并测试真实 FH0C 无人机控制模块**，既可以直接基于我们已修复第十五周缺陷的 `FH0CSerialDroneController` 做现场标定，也可以实现自己的控制类并零改动接入主程序 `MissionRunner` 与地面站界面。

---

## 一、核心对接契约：`DroneController` 抽象接口

源码位置：[src/frozenlake_drone/drone/interface.py](../src/frozenlake_drone/drone/interface.py)
最小可运行接入示例：[examples/b_controller_example.py](../examples/b_controller_example.py)

任何实机或模拟控制模块只需继承 `DroneController` 并实现以下方法：

| 方法 | 参数 | 返回值 | 约定与安全要求 |
|---|---|---|---|
| `backend_name` (property) | — | `str` | 返回后端标识（如 `"fh0c_serial"` / `"b_custom_fh0c"`） |
| `connect()` | — | `CommandResult` | 建立串口/链路连接；**禁止在 `__init__` 自动打开串口或发起飞指令** |
| `preflight_check()` | — | `CommandResult` | 起飞前安全门控：校验遥测连续新鲜、电量 `>= 3.65V`、地面高度 `0~12 cm`，同步初始 `order_count` |
| `set_vision_mode(mode=3)` | `mode: int` | `CommandResult` | 仅在 `arena.apriltag.enabled=True` 时调用；`mode=3` 对应 AprilTag 检测 |
| `set_speed(speed_cm_s)` | `int \| None` | `CommandResult` | 设置平移速度（建议现场实测 `20~40 cm/s`，不超过 `50 cm/s`） |
| `takeoff(height_cm)` | `int \| None` | `CommandResult` | 起飞并等待离地稳定（参考值 `70 cm`，需高于锥桶 40~50 cm） |
| `move(direction, distance_cm)` | `BodyDirection`, `int \| None` | `CommandResult` | 执行单格机身平移；收到 `BodyDirection.HOLD` 时必须调用 `hold()`，**绝不下发越界移动指令** |
| `hold(duration_sec)` | `float \| None` | `CommandResult` | 原地悬停保持，返回 `ActionStatus.HELD_IN_PLACE` |
| `land()` | — | `CommandResult` | 安全垂直降落，须**幂等**（地面重复调用不报错） |
| `emergency_stop()` | — | `CommandResult` | 紧急中止/降落（注意软件中止无法替代遥控器硬件急停：左杆下拉到底 + 右键 0.5 s） |
| `disconnect()` | — | `None` | 关闭线程与串口资源，须幂等 |
| `get_telemetry()` | — | `TelemetrySnapshot \| None` | 返回最新 `Fh0cBase` 快照（含 `stale` 新鲜度标志、电量、光流坐标、回传 `order_count`） |
| `get_vision()` | — | `VisionSnapshot \| None` | 返回最新 `Fh0cVision` 快照（`apriltag_detected = bool(flag & 0x10)`、`tag_id`） |
| `sample_apriltag(window_sec, min_consistent)` | 可选窗口与一致次数 | `(tag_id \| None, count)` | 在稳定窗口内多次采样，仅连续一致检出才返回有效 `tag_id` |

### 关键语义：`CommandResult` 与“位置不确定必须暂停”

源码位置：[src/frozenlake_drone/core/types.py](../src/frozenlake_drone/core/types.py)

| `ActionStatus` | `position_uncertain` | 主程序 `MissionRunner` 的处理动作 |
|---|---|---|
| `SUCCESS` | `False` | 按已确认执行的单格动作推算新坐标（标明 `dead_reckoning` 估计位置）；若启用 AprilTag 再做核对 |
| `HELD_IN_PLACE` | `False` | 保持原格不动（用于随机触界安全悬停） |
| `TIMEOUT` | **`True`** | **立即暂停任务（`PAUSED`）并锁定后续自主移动**！界面弹出核对面板，由操作员现场目视确认真实格点后决定继续或安全降落 |
| `FAILED`（发送前拦截，如低电/未连接） | `False` | 暂停任务，保持原位置，等待处理或安全降落 |
| `FAILED`（飞行中途断开/异常） | **`True`** | **立即暂停任务**，标注位置不确定，严禁盲目继续移动 |
| `ABORTED` | `True` | 立即执行 `land()` 结束本轮，标记 `ABORTED` |

> **重要说明**：FH0C 遥测帧 `Fh0cBase.order_count` 回传与下发编号一致，**只证明飞控已收到该条指令**，**不能直接证明无人机已精确飞完 1 格并悬停稳定**！因此在 `FH0CSerialDroneController.move()` 中采用“等待 `order_count` 回传 ACK + 稳定延时 `step_settle_sec`（现场可结合光流位移判稳升级）”两阶段确认，并在结果与界面中明确标注位置来源为“估计位置（轨迹推算）”。

---

## 二、三套方向/动作编号的严格区分（最易踩坑！）

本项目在代码层通过独立枚举彻底解耦，**绝不直接透传动作号到串口**：

| 层级 | 类型与定义 | 左 | 下 | 右 | 上 |
|---|---|---|---|---|---|
| 1. Gym 地图动作编号 | `MapAction (IntEnum)` | `0 (LEFT)` | `1 (DOWN)` | `2 (RIGHT)` | `3 (UP)` |
| 2. 机身物理方向（白臂为前） | `BodyDirection`（默认 `course_pdf_pilot_view`） | `LEFT` | `FORWARD` | `RIGHT` | `BACK` |
| 3. FH0C `CMD=0x05` 协议字节 | `ProtocolMoveDir (IntEnum)` | **`3`** | **`1`** | **`4`** | **`2`** |

> **朝向预设**：`configs/arena_default.json` 中的 `heading_preset` 支持 5 种朝向预设：
> - `course_pdf_pilot_view`（默认，与第十六周 PDF 及示例视频一致：`DOWN→前, UP→后, RIGHT→右, LEFT→左`，对应地垫 `row=0` 靠近飞手、`row` 沿机头向前递增）；
> - `facing_up` / `facing_down` / `facing_right` / `facing_left`（4 种严格刚体旋转朝向，若现场按俯视图无镜像摆放地垫可直接切换）。

---

## 三、第十五周代码与第十六周文档核对及修复清单

我们的清洁重写版驱动 [fh0c_protocol.py](../src/frozenlake_drone/drone/fh0c_protocol.py) 与 [fh0c_controller.py](../src/frozenlake_drone/drone/fh0c_controller.py) 已修复往期代码中的全部已知问题，并与第十三周真机实飞抓包帧逐字节对齐（见 `tests/test_fh0c_protocol.py`）：

1. **补齐 17 个空方法 + 新增 `vision_mode(3)`**：按第十五周手册与第十六周说明文档完整实现 `CMD=0x00/0x01/0x02/0x05/0x09/0x0A/0x0B/0x0D/0x0E/0xFE`。
2. **修复 `SerialThread.py` 致命隐患**：
   - 删除直接运行就发 `takeoff(50)` 的 `__main__`；
   - 将原版误写为类属性的 `ThreadLocal.exit_queue` 改为独立实例级线程同步原语；
   - 修复属性名拼写错误 `thead_local_read` / `thead_local_write`；
   - 修复原版 `join_cmd` 忽略 `CmdType` 导致 `read_setting` 发出畸形起飞帧的风险；
   - 修复 `land()` 错误打印 `"take_off"`、`move()` 允许 `direction=0` 的校验漏洞。
3. **修复 `order_count` 重启碰撞与回绕**：序列号范围严格限制在 `1..126`（跳过 `0`），起飞前自检先读取飞控当前回传的 `Fh0cBase.order_count` 并同步递增，避免重启后首包被飞控当重复帧忽略。
4. **遥测断流与异常地面高度门控**：参考第十三周实测（出现过最长 2.58 s 遥测中断及地面 `-27 cm` 异常漂移），新增单调时钟时间戳 `received_at`、新鲜度阈值 `telemetry_stale_sec` 与起飞前高度/电量门控。
5. **AprilTag 降级原则**：`Fh0cVision`（`0xAA 0x0E 0x0E`，17 B）只上报 `flag`（`bit4 = 0x10`）与 `tag_id`，不透传像素偏差。默认 `apriltag.enabled = false`；现场确认机载 OpenMV 脚本、标签家族（注意 `TAG36H11` vs `TAG36H10`）与 `tag_map` 映射后再开启。

---

## 四、B 同学离线测试与实验室第一轮联调步骤

### 离线测试（现在即可在本机跑通）
```powershell
python examples/b_controller_example.py
pytest tests/test_fh0c_protocol.py -v
```

### 实验室第一轮真机联调顺序（必须逐项通过再进下一步）
1. **硬件与链路检查（不开桨）**：确认电池 `>= 3.7 V`、OpenFly 通信密码已非出厂默认、退出 OpenFly/PhantasyIsland 释放串口、记录设备管理器中的真实 `COMx` 口号。
2. **地面只读遥测与 `preflight_check`**：确认 `Fh0cBase` 稳定 100+ Hz、`vol >= 3.65 V`、地面高度 `0~12 cm`，顺手核对 OpenMV 是否能读到地垫 `tag_id`（仅记录，不强依赖）。
3. **单步标定（B 操作 + C 测量 + D 记录）**：实测 `takeoff(70)`、`speed(30)`、四方向单步 `move(dir, cell_size_cm)` 的真实位移、前冲滑行与横向漂移，同时核对机头朝向与 `heading_preset` 是否完全一致。
4. **更新 `configs/arena_default.json`**：填入实测的 `cell_size_cm`、`takeoff_height_cm`、`cruise_speed_cm_s`、`step_settle_sec`、`serial.port`、`heading_preset`，将 `"calibrated": true`。
5. **短路径与闭环实飞**：先跑 `4x4_standard` Deterministic（仅 6 步），再跑 `4x4_standard` Stochastic，确认轨迹与界面同步后再测试 `8x8_standard`。实飞启动命令示例：
   ```powershell
   python -m frozenlake_drone demo --model qlearning_4x4_det --backend real --port COM5 --confirm-real-flight
   ```
   > 若 B 同学已有自己验证过的底层控制代码，只需写一个轻量适配器继承 `DroneController` 并替换上述 `controller` 实例即可，**完全尊重并兼容 B 的实现**。
