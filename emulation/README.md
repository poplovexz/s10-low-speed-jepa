# 山猫 S10 实机协测前的跨平台复核

**提交建议仍指向 [calibrate/sync/policy.onnx](../calibrate/sync/policy.onnx)。** 已对照原厂模型复测厂商 C++ 运行器。三个方向的运动在标准条件下都能复现。真实步态、实机越障和关节温升还没有原厂与候选的成对记录。尤其需要核实右后髋外展关节转向时的温升。

[协测跟帖预览](协测申请预览.md) · [结果表](verified/results.csv) · [关节明细](verified/joints.csv) · [并排视频](../calibrate/sync/results/paired.mp4) · [实测表](../calibrate/sync/hardware) · [官方规则](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336)

![偏载、感知延迟与扭矩](results.png)

## 三种复核流程

每次只下发一个正向分量，前进与横移目标各为 0.05 m/s，转向目标为 0.05 rad/s。下表各列分开统计，避免把不同流程的最佳值组合成一次测试。

| 流程 | 发令 / 取均值 | 前进 m/s | 横移 m/s | 转向 rad/s | 关节扭矩均方根高于原厂 |
|---|---|---:|---:|---:|---:|
| [原仿真脚本](../calibrate/sync/results/screen.json)，初高 0.422 m，直接给定完整增益，静置 2 s | 10 s / 末 8 s | 0.05005 | 0.04971 | 0.05204 | 0/48 |
| [厂商 C++ 运行器](verified/results.csv)，ARM64 仿真，初高 0.500 m，含增益渐入的零指令共 5 s | 10 s / 末 8 s | 0.05005 | 0.05079 | 0.05250 | 4/48 |
| [对应视频时间窗的 ARM64 复核](verified/short.csv)，同样渐入 | 6 s / 末 5 s | 0.05010 | 0.05163 | 0.05441 | 仅做输出检查 |

原仿真脚本属于外部评测工具。第二、三行执行 SDK 的原版 S10PolicyRunner。ARM64 列使用 QEMU 用户态仿真，物理模型由 x86 主机运行。Cortex-A72 是模拟配置，未识别设备主控。所有测试离线进行，未启动 ROS、通信链路或实机。未验证设备端能否在 20 ms 内稳定完成控制周期。

## 数据如何解读

- **速度与方向。** 22 个有意挑选的工况，每个含原厂与候选、x86 与 ARM64 共四条轨迹。[88 条轨迹](records/traces)各自闭环演化。以发令时机体轴为参考，检查净位移或净转角与稳态均速。候选的两个平台各 22 项方向一致、19 项通过内部筛选，未触发高度或倾角限制。工况包括历史失败的复测及改变单个参数的重复试验，不能拿这个比例推算获奖概率。
- **低速边界。** 三个偏载横移工况含 4.84 至 5.44 kg 附加质量、偏置和惯性传感器噪声。逐个固定其余参数和随机种子，调整本体感知延迟。ARM64 的 0、20、40 ms 对应均速范围为 0.04333–0.04378、0.04139–0.04168、0.03938–0.03991 m/s。最后三项低于内部下限 0.04 m/s，仍有约 0.21 m 正向净位移。[延迟明细](verified/latency.csv)不代表设备真实时延。内部速度区间取目标的 80% 至 120%，平移最大绝对偏航取 5°，均未用作主办方验收标准。
- **平台差异。** [逐条件差值](verified/platforms.csv)中，候选有两项超过项目设定的 0.001 容差，都在同一个转向扰动场景，均速差分别为 0.00170 和 0.00273 rad/s。两平台对所有候选场景的筛选结论相同。这是闭环误差，包含轨迹逐步分离，不能单独归因于推理库。
- **局部发热风险。** [三种高度](verified/heights.csv)均采用相同的厂商渐入流程。初始机体高度取原始模型默认 0.500 m、车轮刚好接地约 0.429 m、原仿真脚本的 0.422 m。后两者各有 5 项高于原厂，涉及左前髋外展、右前轮和右后髋外展。每个高度含 3 条指令各 16 个关节。原仿真脚本的 0/48 结论只适用于那套条件，调整初始高度无法单独解释差异。对实机请比较相近初温、相同时长和载荷下的温升。
- **统计口径。** 按 1 ms 物理步记录的执行器扭矩平方先在 20 ms 控制周期内取均值，再按整个发令段求均方根。关节表的 start、steady、stop 分别是取均速前的起步、稳态及停车阶段差值。主列 difference 覆盖完整发令段。差值均为候选减原厂。原始 NPZ 内含指令、控制输出、机体速度、姿态、扭矩平方与策略 SHA-256。脚本检查权重、工况、每一帧指令和轨迹完整性。

[此前完整仿真和风险记录](../calibrate/README.md)包括障碍、地形、平顺性和失败样本。此前的图表及文字保留原有口径，申请以当前[复核预览](协测申请预览.md)为准。尚无[实机配对记录](../calibrate/sync/unmeasured/evidence.json)。

## 尝试过的调整

在更快的本地物理回放中筛选两个方向。以下为探索性试验，不把调参使用过的工况算作独立验证。

1. [站姿调整](selection/stance.csv)用 9 档站宽偏移和 3 档侧倾偏移，共 27 组，含原方案。原厂与各组分别测试三条指令，共 84 次。没有一组能把高于原厂的关节数降到 4 项以下。12 组出现平移偏航超限。[原始明细](records/stance/all.csv)
2. [横移补偿](selection/gain.csv)取 8 档增益、8 个固定条件，共 64 次。上调 4% 后，内部筛选从 5/8 提升到 7/8，仍有一场偏慢。同期 6 场接地峰值增大，全部试验的扭矩平方时间积分总和增加约 17.9%。这里按试验时长累计，含三场 60 秒试验，不能据此推算温升。[原始明细](records/gain.csv)

这两项调整均未并入协测策略。继续调整的依据应当包括实测时延、横移轨迹和逐关节温度，尤其要判明起步短暂偏高是否会造成持续升温。

## 离线复核步骤

解压完整包并从含 experiment.toml 的目录运行。使用 Ubuntu x86_64、Python 3.12 和[依赖版本](../requirements.txt)。校验归档原始记录与评测汇总无需调用 QEMU。基础材料另需 FFmpeg。若只复核增补材料可执行下面的第二行。

```bash
bash calibrate/verify.sh calibrate calibrate/sync accept/straight/policy.onnx
bash emulation/verify.sh emulation
```

从头运行需要[原厂 SDK](https://github.com/DeepRoboticsLab/sdk_deploy/tree/aebe93a7db39ecfec01af40ba269b8456b733d94) 的 Git 检出目录、GCC 与 AArch64 交叉编译器、binutils、qemu-user、ARM64 的 libc 和 libstdc++。使用的编译器均为 GCC 13.3，QEMU 8.2.2，厂商内置 ONNX Runtime 1.22.0。两个推理库的哈希、CPU 配置均在[实验参数](study.toml)中。保留原版 SDK，只在新导出目录内替换模型。无需 GPU。请将环境变量 SDK 指向含该提交的本地 Git 仓库，ARM_SYSROOT 指向 ARM64 运行库根目录，JOBS 取可用并发数。非默认交叉编译器可通过 ARM_CXX 指定。

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
chmod +x emulation/guest.sh
bash emulation/replay.sh emulation/study.toml "$work/replay"
diff -qr emulation/verified "$work/replay/report"
```

重画数据图需 Matplotlib 及 Noto Sans CJK SC 字体。重新生成两个探索性试验需本地编译物理步进库，脚本与验证包使用同一份参数。原始明细记录生成时的临时路径，复核时用 SHA-256 匹配权重。

```bash
python -m emulation.chart --study emulation/study.toml --folder emulation/verified --out "$work/plot.png"
mkdir -p trial/v6
test -f trial/v6/physics.so || bash v6/build.sh trial/v6/physics.so
python -m emulation.stance --plan emulation/stance.toml --out "$work/stance" --workers "$JOBS"
python -m emulation.gain --plan emulation/gain.toml --out "$work/gain" --workers "$JOBS"
```

不同编译器、硬件、数值库或浮点运算次序可引起逐帧差异。请同时检查时间窗、方向、速度、姿态和关节分项。重复运行同一轨迹仅用于验证可复现性。

## 待厂家填入的证据

[速度](../calibrate/sync/hardware/speed.csv)、[温度](../calibrate/sync/hardware/temperature.csv)及[越障与步态](../calibrate/sync/hardware/course.csv)均为空白模板。填写副本后，按[核验说明](../accept/REPRODUCE.md)配对。硬件和场地条件由现场团队按厂商规程确认。原始数据和评审结果以实际记录为准，未测、失败或中止需保留。
