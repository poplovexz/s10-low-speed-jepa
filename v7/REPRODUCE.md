# V7 离线复核

在含有 `experiment.toml` 的项目根目录运行。使用 Linux x86_64、Python 3.12.3、g++（C++17）、Bash。测量环境为 NumPy 1.26.4、MuJoCo 4.1.0、ONNX 1.23.2、ORT 1.32.0，SDK 离线 C++ 另用上游预编译库。输出目录必须用新名字。以下所有步骤只连接仿真，复跑第三方程序请先审阅代码并使用隔离环境。

## 校验文件和复核表

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
sha256sum --quiet -c v6/SHA256SUMS
sha256sum --quiet -c v7/SHA256SUMS
out=$(mktemp -d)
jobs=8
mkdir -p trial/v6
bash v6/build.sh trial/v6/physics.so
bash v7/make.sh v7/params.json v7/control.toml "$out/check.onnx"
cmp "$out/check.onnx" v7/policy.onnx
bash v7/verify.sh v7/results "$out/check.csv"
```

`verify.sh` 重新汇总原始配对行，核对场景、模型摘要、原厂丢项、参考程序记录和独立复测。该步仅复核已保存数据。重新跑物理仿真按下文操作。进程数可调，浮点环境和接触求解的差异可能改变个别结果。

## 只跑本项目

```bash
bash v7/validate.sh "$out" "$jobs" v7/policy.onnx
git clone https://github.com/DeepRoboticsLab/sdk_deploy.git "$out/stock"
git -C "$out/stock" checkout --detach aebe93a7db39ecfec01af40ba269b8456b733d94
bash v7/verify-sdk.sh "$out" "$out/stock"
```

脚本从固定提交导出 S10 包和依赖到 `$out/ws`，仅替换 `src/S10_sdk_deploy/policy/policy.onnx`。调用官方 S10PolicyRunner 在 x86 上复核四条轨迹。保留原厂目录不变。根目录旧版的 SDK 示例含历史模型路径，请以本页命令为准。

## 同机换策略及第三方脚本

为复核保留公开提交号、模型、适配器、评估程序、高度场的校验信息。下列代码和资产在各自项目获取。若提交在非默认分支，需保留全部远端分支或按提交获取。

```bash
git clone https://github.com/LAN-TINA-WS/rl_training.git "$out/p375"
git -C "$out/p375" checkout --detach 6a5199107794fceb76c793bf4b84edd22cbc2cc3
git clone https://github.com/maxwelllls/rl_training.git "$out/p348"
git -C "$out/p348" checkout --detach e4d6151feacc29db5f07a5af63581a681d7483c6
git clone https://github.com/qinfendebingshuo/s10-low-speed-repro.git "$out/p394"
git -C "$out/p394" checkout --detach a3e5bbbc682dfbfd965bceb7ca4e1ee3e3346f37
peer="$out/p375/bounty1_s10/policy.onnx"
src="$out/p348/experiments/s10_low_speed/continuity_v179"
bank="$out/bank"
mkdir "$bank"
cp "$src/model/policy.onnx" "$src/reference/phase_onnx_bridge.py" "$bank/"
cp "$src/evidence/official_terrain_conditions.json" "$bank/"
cp "$src/evidence/selected_terrain_heightmaps.npz" "$bank/maps.npz"
hist="$bank/policy.onnx"
work="$out/rematch"
bash v7/replay-comparison.sh "$work" "$jobs" "$peer" "$hist" "$bank"
bash v7/locked.sh "$out" "$jobs" "$peer" "$hist"
bash v7/external.sh "$out" "$jobs" "$out/stock" "$out/p375" "$out/p394"
cp -r "$work/comparison" "$out/"
bash v7/verify.sh "$out" "$out/review.csv"
python -m v7.paired --rules v7/compare.toml --folder "$out" --out "$out/paired.csv"
```

- 同机适配器按哈希启用 348 号的 PhaseOnnxBridge，向它传入姿态、上次施加的扭矩与时间。V7 只接收 SDK 的 57 项观测。此处统一使用 MuJoCo，和原论文或作者平台的实验分开理解。
- `external.sh` 使用 375 号的两份原程序分别跑原厂基线、双方策略及摇杆场景。原始输出在 `$out/peer`，运行耗时与本地路径不计入公开表。394 号在干净的固定版本中运行 `run.evaluate` 和 `paired.simulate`，记录初始状态及预热后的哈希。不要把 `candidate` 列误认为 V7。
- 细节见 [场景](conditions.toml)、[比较键与指标](compare.toml)、[原程序](peer.toml)、[高度场](atlas.toml) 和 [额外抽样](locked.py)。随机流由模型 SHA-256 全部字节转换为非负整数。复核时不再选参数。新版模型会改变随机流，跨版本应使用固定场景表。

## 视频和图表

视频需 FFmpeg、libx264、drawtext、EGL 或 OSMesa、Noto Sans CJK 字体。图表需 Matplotlib 和相应字体。可以用系统中安装了绘图库的 Python 单独出图。渲染器调用含可视网格的原厂 SDK，复算物理轨迹后核对速度。

```bash
bash v7/film.sh "$out" "$out/clips" "$out/comparison.mp4" 3 "$out/stock/src/S10_sdk_deploy"
python -m pip install matplotlib
python -m v7.figure --style v7/figure.toml --rules v7/compare.toml --folder "$out" --out "$out"
```

## 开发记录

部署图的构造以 `params.json`、`control.toml` 以及 [build.py](build.py) 引用的基础配置为准。[search](search) 中保留了分阶段搜索起点和目标。可单独重做速度估计器的回归或其中一轮步态搜索。搜索使用简化子模型与较短时间窗，不能据此报告完整仿真成绩。最终候选还经过速度、转向、越障和停车的联合筛选，以下单次试验不恢复全部开发过程。

```bash
bash v7/calibrate.sh --study v7/search/adaptive.toml --params v7/search/seed-adaptive.json \
  --data "$out/adaptive.npz" --out "$out/adaptive.json" --workers "$jobs"
mkdir -p trial/v7
bash v7/tune.sh travel v7/search/seed-travel.json "$jobs" travel-repeat
```
