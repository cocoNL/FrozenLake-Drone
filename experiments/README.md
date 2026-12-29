# 加权冰湖与预算规划实验

[公开版实验报告](实验报告.pdf) · [实验数据](results/platform_sdk/energy/sweep.csv) · [新增冰洞实验](results/platform_sdk/energy/closures.csv)

下载仓库后用浏览器打开 [五组飞行回看](results/platform_sdk/energy/play.html)。页面直接使用本地视频，支持按步跳转。GitHub 文件预览不会执行 HTML。

| 课程模拟器实录 | 侧滑率 | 种子 | 步数 | 累计代价 | 结果 |
|---|---:|---:|---:|---:|---|
| [加权 Q](results/platform_sdk/color_1228/c02_weighted_trace.mp4) |25%|2|24|90|到达|
| [固定 Q](results/platform_sdk/color_1228/c05_fixed50_trace.mp4) |50%|2|30|102|到达|
| [自适应](results/platform_sdk/color_1228/c03_adaptive_trace.mp4) |50%|2|24|90|到达|
| [预算 80](results/platform_sdk/energy/e02_trace.mp4) |50%|2|9|27|入洞|
| [预算 80](results/platform_sdk/energy/e80_trace.mp4) |50%|7|16|64|到达|

预算以入格代价计量。种子 7 是顺序筛选的成功样例。评估以概率递推和 30,000 次随机复核为准。地图上红色为逻辑冰洞，蓝、黄、橙格的代价分别为 1、3、5。

![预算曲线与重规划](results/platform_sdk/energy/stress.png)

## 离线复现

先按仓库根目录说明安装项目，然后在本目录运行以下命令。训练深度模型另需 PyTorch。课程 SDK 脚本仅在仿真平台的模拟模式中运行。

```shell
python -m pip install -r requirements.txt
python energy.py
python stress.py
python make_viewer.py
python verify_bridge.py
```

- energy.py 对照 2 种边界、7 档侧滑、10 档预算、5 种策略，并导出模拟脚本。
- stress.py 在两档侧滑下逐次把一个普通格改为冰洞，比较冻结策略和提前获知变化后的重规划。
- make_viewer.py 将片尾 OCR 的步数、终格和代价与轨迹 CSV 对照。窗口捕获使用 Windows 和 FFmpeg，轨迹通过机身图像定位。公开版提供完整标注视频、片尾截图与识别结果。重新采样或运行 extract_console.py 需要自行录制同名原片。
- verify_bridge.py 在模拟串口下测试配对任务和故障处理。实体飞行尚待实验室标定和验收。
- 在 PhantasyIslandV2 6.0.4 导入 [场景](platform/加权冰湖8x8.json)，复位到 (80,80) cm，确认模拟模式后加载视频同目录中去掉 _trace 后的同名 .py 文件。每轮前复位。

报告沿用课程项目的目录说明。公开仓库中 team/ 对应仓库根目录，其余实验文件位于 experiments/。本地提交包的其他视频、原片、个人信息及授权记录不随仓库发布。