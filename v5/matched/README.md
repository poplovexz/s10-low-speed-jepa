# S10 原厂与 V5 同条件仿真对照

[24 秒中文视频](comparison-zh.mp4) · [英文原片](../results/comparison.mp4) · [原始数据](matched.csv) · [随机种子与扰动范围](matched.toml) · [模型及环境校验](matched.json)

视频采用标准平地条件。左侧为原厂，右侧为 V5，依次演示前进、横移与转向。各段独立预热，画面显示 6 秒指令和 2 秒清零。中文标注取自各自的平地仿真记录，保留原片全部 600 帧的时间顺序。下方为第 8 至 16 秒的横移片段。

[![原厂与 V5 横移对照](lateral.gif)](comparison-zh.mp4)

## 60 组扰动试验

模型沿用 [409902d](https://github.com/poplovexz/s10-low-speed-jepa/tree/409902d0d05afc259eb9e2697726024755c5b481)。每组各执行三次独立的正向单轴指令。改变摩擦、机身质量与惯量、重心、阻尼和陀螺仪噪声，感知延迟 0、20、40 ms 各 20 组。两策略合计 360 场。

![三项指令在 60 组条件下的平均位移或转角](paired.png)

按 `id`、`axis`、`command` 配对。`factory` 为原厂策略，`candidate` 为 V5。图中为含起步的 6 秒净响应，取 `dx`、`dy`、`yaw`，从米和弧度换算为厘米和度。V5 三项净响应均为正的组数为 60/60，原厂为 0/60。原厂在所有组的正向转动测试中均反向。另按最后 5 秒均速 `vx`、`vy`、`wz` 计算，V5 的主轴均速在 180 对测试中均更接近目标。以上均为仿真观察。

## 轮胎接触与急减速

![逐轮侧滑和减速偏航](review.png)

左图来自[单轴横移的接触记录](../results/contact.csv)，右图来自[独立变速序列](../results/return.csv)中编号为 1 的时段。这两项使用各自的测试条件，均未计入上述 60 组。侧滑为承载时接触点累计绝对滑动距离，车身净位移另计。急减速后原厂几乎停止横移。V5 在 12 组中有 7 组偏航峰值高于原厂。需要实机复核。

## 复现

在仓库根目录按主文档安装依赖，选择一个尚未占用的输出文件名。

```bash
python verify.py --root assets --config experiment.toml --study v5/matched/matched.toml --out runs-match.csv --policy policy.onnx --kind stress --workers 8
```

下列命令使用归档 CSV 重绘图表和中文视频。绘图环境为 Python 3.12、Matplotlib 3.11.1 和 NumPy，视频需要 FFmpeg 的 drawtext、libx264、ffprobe 及 Noto Sans CJK SC 字体。运行前先切换到本目录。

```bash
cd v5/matched
mkdir -p runs-media
python figures.py --config ../../experiment.toml --study matched.toml --data matched.csv --media media.toml --results ../results --contact ../holdout.toml --sequence ../../return.toml --out runs-media
python subtitles.py --config ../../experiment.toml --media media.toml --results ../results --out runs-media
```
