# 山猫 S10 低速轮腿控制 · 实机协测申请

**本次复核请使用 [validation/policy.onnx](validation/policy.onnx)**，SHA-256 为 `3dd05718b510fe2584433083c1307224223c52e0a95fbce717d5b9ec3915eccd`。根目录及其他目录中的模型保留用于复现历史结果。

[复测报告与已知问题](validation/) · [构建与运行](validation/REPRODUCE.md) · [24 秒仿真视频](validation/axes.mp4) · [逐场数据](validation/deployment.csv) · [实测记录模板](validation/hardware/) · [社区申请帖](https://developer.deeprobotics.cn/community/t/1-s10-v5/396)

SDK 的 C++ 运行器在 x86 和 QEMU 模拟的 ARM64 上回放相同的 22 个工况，均通过内部运动判定。标准起步分别给定 +0.05 指令，模拟 ARM64 的前进、横移和转向均速为 +0.050055 m/s、+0.050076 m/s、+0.048448 rad/s。合成地形完成 41/48 场。

三种高度起步的 144 个关节项中，按发令全段 10 秒统计，扭矩均方根均未高于同场原厂。单看前两秒仍有 15 项偏高。横移减速中突然清零，240 条记录有 70 条超出内部 5° 偏航限值。**目前仅有仿真数据，尚无实机温升或验收结论。**

![三轴低速均速、全段净运动与清零后偏航](validation/results.png)
