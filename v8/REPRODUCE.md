# V8 仿真复核步骤

从项目根目录运行，目录下应有 `experiment.toml`、`assets/` 和 `v5/` 至 `v8/`。使用 Linux x86_64、Python 3.12.3、Bash 和支持 C++17 的 g++。Python 包版本在 [requirements.txt](../requirements.txt) 中。离线 SDK 使用其 x86 预编译库。

## 复核已存数据

以下步骤不需要机器人、GPU 和外部场景库。重建模型后核对全部字节，检查三组横移数据的摘要、定稿后抽样的种子、关节明细和 SDK 记录。文件校验覆盖图、视频和轨迹。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet -c v8/SHA256SUMS
work=$(mktemp -d)
bash v8/make.sh "$work/rebuilt.onnx"
cmp v8/policy.onnx "$work/rebuilt.onnx"
bash v8/check.sh v8/results
python -m v7.checkpoint --config experiment.toml --root assets --audit v7/audit.toml \
  --gait v8/base.toml --policy v8/policy.onnx --data v8/results/nominal --out "$work/replay.json"
```

查阅数据时请按 `sha` 识别模型。文件中 `policy` 是运行时路径。SDK 的 `max_speed_delta` 取所记录运动量的最大绝对数值差，`signal_delta` 是关节控制信号的最大绝对数值差。单精度与混合精度的传感器转换不同，两份输出均保留。以上命令不会重新跑完整场景。

## 重跑物理仿真

下列外部资源分别提供 SDK 和可视网格、场景脚本、地形条件和高度图。依赖保留在各自源仓库，按固定版本获取。请在隔离环境审阅并运行外部程序。测试仅执行本项目的 `v8/policy.onnx` 作为候选，不需要向设备发指令。

```bash
jobs=8
git clone https://github.com/DeepRoboticsLab/sdk_deploy.git "$work/sdk"
git -C "$work/sdk" checkout --detach aebe93a7db39ecfec01af40ba269b8456b733d94
git clone https://github.com/LAN-TINA-WS/rl_training.git "$work/eval"
git -C "$work/eval" checkout --detach 6a5199107794fceb76c793bf4b84edd22cbc2cc3
git clone https://github.com/maxwelllls/rl_training.git "$work/terrain"
git -C "$work/terrain" checkout --detach e4d6151feacc29db5f07a5af63581a681d7483c6
source_dir="$work/terrain/experiments/s10_low_speed/continuity_v179/evidence"
mkdir "$work/maps"
cp "$source_dir/official_terrain_conditions.json" "$work/maps/"
cp "$source_dir/selected_terrain_heightmaps.npz" "$work/maps/maps.npz"
out="$work/rerun"
bash v8/validate.sh "$out" "$jobs" "$work/sdk" "$work/eval/bounty1_s10" "$work/maps"
```

结果目录必须使用新路径。脚本编译 [接触计算](../v6/physics.cpp)，从 SDK 固定提交导出临时工作区，替换其中的 ONNX，调用 `S10PolicyRunner`。外部脚本校验和来自 [评估配置](../v7/peer.toml)，地形输入由 [高度图配置](../v7/atlas.toml) 校验。程序、接触求解器和浮点精度都会影响数值，临界样本请另行复跑。复核用脚本提供最终参数的确定性导出与验证，不重做全部搜索过程。

## 各表的统计方法

- [axes.csv](results/axes.csv) 的 `short` 预热 2 秒、发令 10 秒、取末 8 秒。`long` 和 `load` 预热 4 秒、发令 36 秒、取末 20 秒。`load` 含偏载、接触与执行误差、噪声及 30 N 横向侧推。两组追加种子见 [配置](../v7/conditions.toml)。
- [bench.csv](results/bench.csv) 的每行对应一次独立试验。统计区间取目标指令段，减速前的高速段与停车段分开。车轮法向力先在同一轮的各接触点求和，再跨物理步和四轮取最大值。承载侧滑取单轮法向力至少 5 N 时接触点侧向速度绝对值的加权积分，最后取四轮之中的最大值。横移误差为每场均速减去该场指令的绝对值。混合指令中包含主动转向。
- [fresh.toml](../v7/fresh.toml) 定义另 144 场固定样本。[random.toml](results/random.toml) 用最终 ONNX 的 SHA-256 整数初始化新一组 144 场，分布保持一致。二者与 324 场主表分开汇报。主表和固定样本可用于开发，不能当作盲测。
- [scenarios.json](results/scenarios.json) 保存 81 场的实际执行器扭矩统计。控制周期为 20 ms，扭矩按 1 ms 采样。对每个关节，先算各场的均方根，再对这些均方根的平方等权平均并开方。另一列先对每场扭矩平方按时间积分，再等权平均。复算沿用场景脚本的小数位。[groups.json](results/groups.json) 中的 5 组有重叠，未覆盖全部压力场景。11 场动态指令单列在 [dynamic.json](results/dynamic.json)。
- [terrain.csv](results/terrain.csv) 检查通过后停车时是否仍超过规定位置。[atlas.csv](results/atlas.csv) 使用移植到 MuJoCo 的高度场。平移沿指令方向达到 0.93 m 记为跨越，达到 1.20 m 记为完成。旋转要求转过 1 rad 且最大漂移不超过 0.5 m。限时含预热共 60 秒。未完成与跌倒分别统计。
- [sweep.csv](results/sweep.csv) 在平地对每个速度重新初始化，沿用 `short` 时间窗，查看各个速度过渡区的稳态响应。相邻行属于独立运行，不代表同一轨迹内的连续变速。

## 重做视频和图

安装 FFmpeg、libx264、drawtext、fontconfig 和 Noto Sans CJK 字体，提供 EGL 或 OSMesa。视频按原始动力学重跑，渲染前检查记录均速。画面跳过预热，每段包括 6 秒指令和 2 秒清零。可用具备 Matplotlib 的独立 Python 解释器出图。

```bash
bash v8/film.sh "$work/sdk/src/S10_sdk_deploy" "$out" "$work/frames" "$out/s10-v8.mp4" 2
python -m pip install matplotlib
python -m v8.figure --config experiment.toml --theme v8/figure.toml --input "$out" --output "$out/metrics.png"
```
