# 复现山猫 S10 离线复测

请下载或克隆包含本目录的**完整仓库**。以下各节都在仓库根目录执行，使用 Ubuntu x86_64、Python 3.12、Bash 和 GNU 工具。只生成仿真文件，不连接机器人。需要编译时使用支持 C++17 的编译器。本次软件版本见 [requirements.txt](../requirements.txt) 和 [SDK 配置](../emulation/study.toml)。

## 一、无需下载 SDK 的核对

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export JOBS="${JOBS:-$(nproc)}"
out=$(mktemp -d)
sha256sum --quiet -c validation/SHA256SUMS
python -m validation.rebuild
python -m validation.sdk
python sim.py --root assets --config experiment.toml --small \
  --policy validation/policy.onnx --out "$out/nominal"
```

- [模型构建](rebuild.py)从[已冻结的策略图](base/policy.onnx)和[已拟合的速度估计参数](compiler/model.json)重建最后的控制分支。按[配置](compiler/settings.json)检查底座、中间权重和最终文件的摘要，再逐字节比对公开模型。此步骤的起点是冻结检查点，不包括从头训练底座或重做早期参数搜索。
- [SDK 核对程序](sdk.py)逐一读取[本次轨迹](traces/)和对应的[原厂轨迹](../emulation/records/traces/)，检查模型摘要、命令序列和样本数，再计算速度、净运动、偏航、扭矩均方根与通过情况。工况固定沿用 [22 项设计](../emulation/records/traces/design.csv)，防止新权重修复某个问题后把该项移出测试集。两个平台各应显示 22 项通过、59/352 项关节负载偏高，三种高度起步前两秒为 15/144。
- `sim.py` 是视频对应的短测试。见[原始读数](results/nominal/metrics.csv)和[运行配置](results/nominal/manifest.json)。它与 SDK 的起步方式及持续时间不同。

## 二、横移、指令中断、地形及扰动

```bash
mkdir -p trial/v6
bash v6/build.sh trial/v6/physics.so
python -m validation.repeated --workers "$JOBS"
python -m validation.transitions --workers "$JOBS"
bash v6/terrain.sh --workers "$JOBS" --out "$out/terrain.csv" \
  --policies assets/policy/policy.onnx validation/policy.onnx
python -m accept.robust --plan accept/robust.toml --model validation/policy.onnx \
  --workers "$JOBS" --out "$out/robust"
```

1. [连续横移](repeated.py)分别回放原厂与候选，按周期核对运动数据和每个关节的起步、运动、停车及整段扭矩记录。常规和补充地面分别核对 30、100 个周期，候选占一半。
2. [换速与中断](transitions.py)读取[入段状态](entries.zip)及逐场参数。已有 192 条换速记录使用缓存，补充 192 条从静止预热开始。240 条中断记录由 24 个减速起点取不同清零时刻生成。状态包括仿真积分状态、上一动作、控制时钟、延迟缓冲与噪声发生器状态。程序只在内存中读取数组，按行比对，预期分别为 192、188、170 条达标。
3. [地形定义](../v6/terrain.toml)给出摩擦、速度和障碍几何参数。按地形、几何参数、摩擦和速度配对，读取 `passed`。另抽扰动依据当前模型摘要生成，参数见 [robust.toml](../accept/robust.toml)。已有固定扰动可直接读取 [paired/rows.csv](results/paired/rows.csv)，该批沿用较早策略的种子，不能用当前摘要重新抽样代替。

## 三、从厂商代码生成双架构轨迹

另需 [SDK 对应提交](https://github.com/DeepRoboticsLab/sdk_deploy/tree/aebe93a7db39ecfec01af40ba269b8456b733d94)、GCC、AArch64 交叉编译器、binutils、qemu-user 和 ARM64 运行库。复测使用 GCC 13.3、QEMU 8.2.2、SDK 自带的 ONNX Runtime 1.22.0。将 `SDK` 指向含该提交的 Git 仓库，`ARM_SYSROOT` 指向含 ARM64 libc 与 libstdc++ 的运行库根目录，按需通过 `ARM_CXX` 指定交叉编译器。

```bash
bash validation/replay.sh emulation/study.toml "$out/sdk"
```

脚本使用 [prepare_sdk.py](../prepare_sdk.py) 导出独立工程，只替换 `src/S10_sdk_deploy/policy/policy.onnx`，编译两套离线适配器，检查运行库摘要，调用原厂 C++ 策略运行器。新轨迹与已发布的原厂轨迹配对统计。需要重建原厂记录时，使用[原厂回放说明](../emulation/README.md#离线复核步骤)。如需构建完整 ROS 2 工作区，见[SDK 工程说明](../SDK.md)，本次模型以本节导出的目录为准。未在目标设备上编译或测试实时性。

## 四、可选外部评测与媒体

[综合与动态仿真](suite.json)需另外准备[外部脚本](../accept/REPRODUCE.md#外部输入)，其路径由 `SUITE` 提供。运行前核对[脚本摘要](../v7/peer.toml)。归档 JSON 的策略路径已替换为仓库相对路径。

```bash
mkdir "$out/suite"
python -m accept.suite --baseline v91/factory.json --folder "$SUITE" --sdk "$SDK" \
  --model validation/policy.onnx --schema v7/peer.toml --out "$out/suite" --workers "$JOBS"
```

制图另需 Matplotlib 和 Noto Sans CJK SC。视频生成使用带完整可视化资源的 SDK、EGL、FFmpeg 和同一字体，时间与视频文字配置见 [movie.toml](../accept/movie.toml)。

```bash
python -m validation.chart "$out/results.png"
bash accept/film.sh validation "$SDK/src/S10_sdk_deploy" "$out/frames" "$out/axes.mp4" "$JOBS"
```

图中所有点都来自当前模型的记录，图上重叠点未作随机移动。实际温度和步态请另存于[实机记录模板](hardware/)的副本，原表只预填测试项及模型标识。
