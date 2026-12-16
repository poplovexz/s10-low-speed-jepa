# 山猫 S10 低速控制复核

本目录保留原始实验和未通过的试验。所有本地测试都在离线仿真中进行，不连接机器人。[主办方的实机要求](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336)独立于本目录的筛选条件。

## 运行环境

从包含 experiment.toml 的项目根目录运行，Ubuntu，Python 3.12，MuJoCo、ONNX 与 ONNX Runtime。安装依赖时使用根目录的 requirements.txt。固定的 SDK、场景测试与地形文件见下方。安装项目依赖后编译批量仿真的 C++ 物理步进库。外部评测脚本和厂商的 SDK 运行器分别复核，不把二者混用。

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p trial/v6
bash v6/build.sh trial/v6/physics.so
work=$(mktemp -d)
model=accept/straight
bash accept/build.sh "$model" "$work/rebuilt.onnx"
python -m accept.selfcheck --config experiment.toml "$model"
```

策略使用原有 57 维输入、16 维输出、20 ms 控制周期。加载先前冻结的底座和速度观测器，本次调整支撑、转向、停车反馈和步态切换，未重新训练 JEPA。不能把效果单独归因于 JEPA。导出逻辑只使用 SDK 已有观测和上次输出。工况编号、载荷标签、摩擦系数、随机种子和仿真真值均未传给控制器。

[转向参数](stance/turn.json)降低起步时的速度过冲。横移从静止起步时，控制器用膝关节实际角度与上一目标的平均偏差估计支撑压力。这个量也受摩擦、增益和传感误差影响，不能当作称重结果。轻载时允许采用小幅抬腿。步幅修正、偏航或倾角过大时退出。切换后用所有腿共同的微小前后偏置记录当前步态，从上次动作中读取。该偏置与对角相位、转向和前后腿差分分开。不同量化精度和硬件噪声仍须复核。停车时按前后腿与左右腿的平均角度、关节速度和角速度施加有界修正。

## 外部输入

从项目根目录执行，使用上面的临时目录。并发数 JOBS 按可用 CPU 核数设置。下载后先审阅依赖，在隔离环境内运行。外部脚本、地形和厂家策略均校验内容摘要。公开场景脚本仅提供离线对照方法，主办方负责最终验收。

```bash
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
export MAPS="$work/maps" SDK="$work/sdk" SUITE="$work/eval/bounty1_s10"
```

## 独立复测

每次测试使用全新输出目录。把 MAPS、SDK、SUITE 指向已准备的地形数据目录、SDK 根目录及冻结的评测脚本目录。JOBS 由本机并发资源决定。单独的仿真复测过程可以分开运行。

```bash
export MODEL="$model/policy.onnx"
bash accept/check.sh "$model" "$work/replay" "$JOBS" "$MAPS" "$SDK" "$SUITE"
```

[81 场与动态场景的脚本摘要](../v7/peer.toml)固定了脚本版本。具体测试包括正负方向起步、速度递增、摩擦、载荷、延迟、减力、急停和越障。全部综合检查通过也可能伴随单场偏差。核查时分别看 screen.json、scenarios.json、dynamic.json、joint-detail.csv 和未通过的原始行。

[摩擦测试](transfer.toml)分别用直接进入闭环和从低增益逐步进入闭环的起步设置。行进均速取发令 10 秒的末 8 秒或 6 秒的末 5 秒。内部筛查要求均速在指令的 80% 至 120% 内，横移的行进偏航峰值不超过 5°，无跌倒和非有限值。转向本身要求偏航，所以单独看转向速度和位移。停车后的额外转角另列。参数范围不代表真实道路或出厂公差的概率分布。

## 图表与实机记录

```bash
python accept/figure.py --config experiment.toml --folder "$model" --dest "$work/axes.png"
bash accept/film.sh "$model" "$SDK/src/S10_sdk_deploy" "$work/frames" "$work/axes.mp4" "$JOBS"
bash accept/compare_movie.sh "$model" "$SDK/src/S10_sdk_deploy" "$work/frames" \
  "$work/factory-frames" "$work/paired.mp4" "$JOBS"
python -m accept.paired --folder "$model" --config experiment.toml --out "$work/forms"
python -m accept.evidence --folder "$model" --config experiment.toml --out "$work/forms"
python -m accept.provenance_test --folder "$model" --config experiment.toml
```

绘图和视频需要 Matplotlib、Noto Sans CJK SC、FFmpeg 和可用的 MuJoCo 渲染后端。视频按独立仿真轨迹校验。实测表应使用对应模型的 SHA-256。相同设备、固件、场地和载荷下记录原厂与候选的三轴响应、起止温度和峰值温度，连同电量、环境温度、持续时间、测量方式及原始记录。保留失败、中止和人工干预。实机试验由具备设备条件的团队按厂商规程执行。

填写实际资料后，运行配对程序生成逐关节温升差。候选减原厂，正数表示升温更大。缺失数据单列，程序不会推断主办方是否认可差异。

```bash
python -m accept.paired --folder "$model" --config experiment.toml \
  --records "$work/forms/temperature.csv" --out "$work/paired"
```

## 混合扰动与持续运行

[三轴试验参数](robust.toml)在模型冻结后确定。用模型文件的 SHA-256 初始化随机数生成器。每种传感延迟取 10 组环境，同时改变地面摩擦、附加质量、惯量、重心偏移、增益和角速度噪声与零偏。原厂与候选共享条件和噪声种子。每种环境下逐轴单独发令并重新初始化。另测标准条件、低摩擦和高摩擦偏载三种 60 秒持续运行。始终先预热 5 秒，发令后去掉最初 2 秒求均速，另记停车 2 秒。横向偏载通过移动机身惯性中心近似，不代表具体安装方式。

内部筛选要求速度在指令的 80% 至 120% 之间，净位移或净转角为正，前进和横移偏航峰值不超过 5°，无失稳和非有限值。该门槛来自项目配置。转向位移和停车转角单列。原厂和候选在每个场景都保留数据，原厂几乎静止时，单个关节的比值可能很大，应同时查看绝对扭矩。两套控制器完成的路程不同，因此逐项负载只能解释为同指令、同时长的结果。扭矩平方积分单位为 N²·m²·s，不等同于机械功或温度。

```bash
python -m accept.robust --model "$model/policy.onnx" --plan accept/robust.toml \
  --workers "$JOBS" --out "$work/paired-stress"
python -m accept.audit --folder "$model" --plan accept/audit.toml --out "$work/audit"
python -m accept.matrix --folder "$model" --plan accept/audit.toml --out "$work/audit"
```

另一个模型可通过附加参数 `--design "$model/policy.onnx"` 重放这批完全相同的随机工况。复测过程中每次调参都须保留旧结果，已经参与开发的工况仅用于回归测试。合成越障和高度图使用相同输入逐项核对原厂记录。未完成包括超时、位移未达到终点等情形，并非全部跌倒。各测试集有相同的指令和条件，不合并成单一成功率。

## 实机资料核对

空白表位于模型目录的 hardware 子目录。另存副本，保留全部失败与中止。原厂与候选成对填写 pair_id、设备、固件、地面、负载和窗口时长，有多个轮次时复制整组并更换 pair_id。表中 raw_trace、external_tracking 和 video 填相对于记录目录的本地文件路径。温度单位为摄氏度。speed.csv 中 actual 填相应轴的有符号均速，位移用米，转角用弧度。横移、前进的正向按发令时机身坐标定义。若需比较仿真和实测误差，请按同一测量方式发令 10 秒，取末 8 秒。course.csv 的 condition 填障碍尺寸或步态场景，completed 填 yes 或 no，步态由评审填写 smoothness 和 appearance。

有原始文件且记录完整时 status 填 complete。中止填 aborted，缺测留空，notes 或 comment 记录原因。完整记录允许试验结果为失败。程序核对原始文件是否存在并记录其哈希，无法替代主办方鉴定文件内容或评审步态。输出中 measured_minus_sim 为实测均速减仿真均速，tracking_error_change 为两者相对指令的绝对误差之差，负数表示实测更接近指令。两项必须在同一统计窗口下解释。

```bash
python -m accept.evidence --config experiment.toml --folder "$model" \
  --records "$work/forms" --out "$work/evidence"
```

## 直行支撑与第二次复核

在近似平地的低速直行中，策略对两侧髋外展目标作对称调整。速度、横向命令或机身倾角增大时，修正逐步退出。幅度和退出区间见[直行配置](straight/spec.toml)。前期尝试过按各腿角度误差分别减力，部分场景的机身横滚增大，未将该方法纳入提交策略。横移、转向和停车也会影响发热，不用直行结果代替其他场景。

[匹配工况复测](straight/results/paired/summary.json)采用前一个候选的摘要播种，用于与开发阶段的失败案例对照。[另一批复测](straight/results/robust/summary.json)使用当前模型摘要播种。每批的组合扰动不同，持续运行的三个固定环境相同。两批不可相加后当作独立样本。所有运动都以相同的单文件控制器完成。

```bash
python -m accept.robust --model "$model/policy.onnx" --plan accept/robust.toml \
  --workers "$JOBS" --design accept/field/policy.onnx --out "$work/previous-design"
python -m accept.recheck --folder "$model" --plan accept/audit.toml --risk accept/robust.toml
```
