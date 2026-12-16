# 离线复核步骤

从含 `experiment.toml` 的仓库根目录运行。此包包含旧提交的依赖和供研究用的候选。**建议协测 [sync 的权重](sync/policy.onnx)。** 其中 `calibrate/policy.onnx` 是未通过部分筛选的早期试验，请勿作为协测模型。

## 已保存记录的校验

使用 Ubuntu、Python 3.12、项目 [Python 依赖](../requirements.txt)、Matplotlib、FFmpeg 和可用的中文字体。仿真使用 MuJoCo，推理走 CPU。保存包已包含上次复核的源码、原厂模型、测试资产及基础策略。解压完整包后执行下列命令。完整性校验会重建模型、比对摘要、验证成对条件和实测空表，并解码两个视频。校验已有数据无需接入设备。

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=accept/straight/policy.onnx
folder=calibrate/sync
bash calibrate/verify.sh calibrate "$folder" "$base"
```

[原始设计](../accept/REPRODUCE.md)解释现有估计器、步态和 SDK 版本。本次没有重新训练 JEPA，也没有单独测出 JEPA 对成绩的贡献。新增逻辑写入 ONNX 图，只使用 SDK 的 57 维输入和 16 维动作历史，每步 20 ms。没有给策略传入环境编号、摩擦系数、真实速度、负载或仿真内部状态。

## 重新运行物理试验

按[基础复核说明的外部输入部分](../accept/REPRODUCE.md#外部输入)准备同一版 SDK、评测脚本与高度图。审阅后在独立环境中执行。设置 `SDK`、`MAPS` 和 `SUITE` 指向相应目录，`JOBS` 为可用 CPU 并发数。每次新建运行目录，已保存的原始数据不会被覆盖。以下阶段可分开执行。

```bash
mkdir -p trial/v6
bash v6/build.sh trial/v6/physics.so
work=$(mktemp -d)
run="$work/run"
bash calibrate/replay.sh "$folder" "$run" "$JOBS" "$base" build suite sdk
bash calibrate/replay.sh "$folder" "$run" "$JOBS" "$base" paired robust
bash calibrate/replay.sh "$folder" "$run" "$JOBS" "$base" challenge blind probes
bash calibrate/replay.sh "$folder" "$run" "$JOBS" "$base" transfer bench terrain atlas repeat audit
python -m calibrate.heading --folder "$run" --base "$base" --plan accept/robust.toml --out "$run/results/heading"
python -m calibrate.extension --folder "$run" --base "$base" --plan accept/audit.toml --out "$run/audit"
```

- `paired` 用基础模型摘要产生环境，`robust` 用当前模型摘要产生新环境。每个环境与原厂使用相同的随机噪声。60 秒三组固定条件在两批中重复。内部标准见 [检查条件](../v91/study.toml)。三轴均要求末段均速在指令的 80% 到 120% 内，净运动同向，姿态和高度正常。平移还要求偏航峰值不超过 5°。这些数值由项目设定。
- `challenge`、`blind` 分别取固定和新增的高摩擦偏载及中速场景，检查条件见 [分布设置](../v9/challenge.toml)。`probes` 改变一个负载因素并重做扫速。`repeat` 额外检查停车。横移筛选以运动期间的均速、最大偏航和失稳标志为准。
- [转向复查](delay.toml)对每组 30 个环境，分别测试 0、20、40 ms 的本体感知延迟。推荐模型共做四批 5 秒零指令预热，并用第四批条件复测 3 秒预热。`aligned` 曾额外使用自己参数文件的摘要作为种子，只在该实验的延迟表中计入。时长较短的一组在 SDK 增益渐入刚结束时启动。两种预热与三种延迟共享环境，不能算作六组独立样本。转向速度单位均为 rad/s。
- 任务被中断时，[逐行保存脚本](stream.py)支持对同一配置的 `atlas`、`bench`、`repeat`、`yaw`、`blind`、`payload` 和 `speeds` 传入 `--resume`。续跑前逐行检查模型摘要并复测中断边界。进程中断没有生成完整结果时，重新执行缺失试验。所有已测得的失败样本都参与统计。
- 设计核对用[固定工况](../accept/robust.toml)、[延迟试验分组](delay.toml)、[抗偏载试验](checkload.toml)和[各次控制修正](report.toml)。只对同一模型文件出具结果。归档中另有若干试验参数与未通过记录，供检查方法选择。

## 转向重测和备选方案

按需重跑推荐模型在四批环境中的转向。参数文件中第二批用的 `0.7.onnx` 仅提供一个早期文件摘要作种子。四批均采用同一份 `sync` 权重。两种预热在最后一批并行生成。

```bash
for key in "$base" trial/goal/track-rate/0.7.onnx calibrate/policy.onnx "$folder/policy.onnx"; do
  profiles=(standard)
  if [ "$key" = "$folder/policy.onnx" ]; then profiles+=(post_ramp); fi
  series=$(sha256sum "$key" | cut -d' ' -f1)
  python -m calibrate.delay --plan accept/robust.toml --seed "$key" --models "$base" "$folder/policy.onnx" \
    --profiles "${profiles[@]}" --workers "$JOBS" --out "$work/$series.csv"
done
```

`aligned` 试过改变偏载横移的支撑宽度和抬腿量。要重做该方案的地形异常诊断，用新的输出目录把上面的 `folder` 换成 `calibrate/aligned`，复现到高度图步骤，然后运行下列命令。

```bash
python -m calibrate.inspect_course --folder "$run" --plan calibrate/stream.toml --maps "$MAPS" --out "$run/results/diagnosis"
```

## 图表、视频和温度记录

```bash
python -m accept.figure --folder "$run" --config experiment.toml --dest "$run/results/axes.png"
package="$SDK/src/S10_sdk_deploy"
bash accept/film.sh "$run" "$package" "$work/candidate" "$run/results/axes.mp4" "$JOBS"
bash accept/compare_movie.sh "$run" "$package" "$work/candidate" "$work/factory" "$run/results/paired.mp4" "$JOBS"
python -m accept.paired --folder "$run" --config experiment.toml --out "$work/forms"
python -m accept.evidence --folder "$run" --config experiment.toml --out "$work/forms"
```

实机记录由云深处或具备测试条件的团队采集。每一对试验保留同机、同固件、温度起点、环境、负载、测量时段和原始轨迹。记录缺失可留空，中止记录也要保留。轨迹、温度和视频记录文件使用相对于表格目录的路径。详见[实测说明](../accept/REPRODUCE.md)。收到真实原始记录后，另建目录再核对。

```bash
python -m accept.evidence --folder "$run" --config experiment.toml --records "$work/forms" --out "$work/measured"
```

`measured_minus_sim` 保留有符号速度差。`tracking_error_change` 比较实测与仿真各自偏离目标的绝对值，小于零表示实测更接近目标。只有在命令和测量窗口相同时才可比较。程序不判定实际步态美观度，也不会把扭矩比例换算成温升或奖金概率。
