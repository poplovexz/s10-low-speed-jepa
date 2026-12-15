# V5 的来源和复现步骤

[早期实验](EXPERIMENTS.md)记录了在魔搭 A10 上训练的预测器、候选排序和初始步态选取。V2 以后的优化在 CPU 上运行，使用同一份 S10 动力学模型。A10 的训练不需要重跑即可复核最终策略。

## 版本之间改了什么

- [V2](V2.md) 使用上帧动作恢复步态相位，并对陀螺仪测量积分，校正无转向指令时的偏航。根据侧倾调整正向步幅。它是后续优化的对照组。
- [V3](v3/policy.toml) 调整支撑宽度、对角抬腿高度和起停过程。用关节与机身传感器估计横向速度，按估计误差修正步幅。在转向时积分角速度与指令的差。其[独立试验](v3/results/holdout-summary.csv)显示横移跟踪更准，平均终点偏航有所增加。部分带延迟转向的平移偏大。
- [V4](v4/policy.toml) 另训练转向时的横移估计器，原地转向期间调节对角支撑，抑制机身横漂。正向横移时，按横移指令加入小幅航向补偿。权重、系数和开关全部写在配置与模型文件中。V4 使用全新种子的独立评估。

- [V5](v5/policy.toml) 降低了角速度到轮、腿动作的反馈增益。将 0、20、40 ms 的本体感觉延迟纳入两次重新拟合，并调整原地转向的初始支撑校正。V4 在超过训练延迟时发生严重偏航，保留全部反例供复核。

部署文件只需根目录的 `policy.onnx`，包括原厂网络和额外控制逻辑。`gait.py` 将可复现的数值操作编译为标准 ONNX 算子，无需导入 Python 代码到机器人，也无需外部历史缓存。根目录 `results/` 是 V2 的旧记录。当前记录位于 [v5/results](v5/results/)。

## 1　支撑形态搜索

初步扫描中发现较低的对角抬腿高度有助于减小摆动。随后在摩擦系数 0.68 和 1.12 两种环境中使用交叉熵方法。每代 112 组参数，保留代价较小的 16 组更新采样分布。10 代共 2240 次正向横移仿真，含重复精英样本。评分包含速度误差、侧滑、偏航、姿态、停车、力矩和跨地面的差异，详见 [optim.toml](v3/search/optim.toml)。优化分值只用于挑选下一批试验。

```bash
mkdir runs
python tune.py --root assets --config experiment.toml --study v3/search/optim.toml \
  --gait v3/search/broad.toml --workers 8 --out runs/optim.csv
```

保存的[搜索记录](v3/search/optim.csv.gz)包含每一代的候选与评分。再对[入围者](v3/search/finalists.csv)改变左右步幅、支撑偏差、初始相位、轮速补偿、转向步幅与抬腿幅度变化率。左右速度对称性和非目标轴漂移均参与人工筛选。最终横移估计器的基准来自入围列表中编号 5 的几何参数，编号从 0 开始。各阶段存在人工决策，无法根据一个评分自动还原全部选择。下列标定起点与最终配置均已归档。

## 2　两组速度估计器

对横移和转向分别构造 360 和 220 组场景，每组双向。按场景改变摩擦系数、载荷、重心、阻尼、噪声及感知延迟。横移试验改变步幅，转向试验改变对角支撑偏置。`collect.py` 记录送入推理的带噪观察，监督信号为仿真中测得的机体系横向速度。本体观测没有机体线速度或绝对位姿。

`fit_speed.py` 对角速度、重力投影、腿部位置和关节速度的原始值、平方值、绝对值做正则化线性回归。每条轨迹取 3.2 秒，按段落均值拟合并惩罚段内估计波动。每五个场景抽一个作拟合检查，再用全部收集数据重拟合。正负方向分开拟合。控制器闭环验证采用另一组随机种子。

```bash
python collect.py --config experiment.toml --root assets --workers 8 --study v3/search/obs.toml \
  --gait v3/search/observer-base.toml --out runs/lateral.npz
python fit_speed.py --train runs/lateral.npz --spec v3/search/fit-0.003.toml --out runs/lateral.json
python collect.py --config experiment.toml --root assets --workers 8 --study v4/search/obs-turn.toml \
  --gait v3/policy.toml --out runs/turn.npz
python fit_speed.py --train runs/turn.npz --spec v3/search/fit-0.003.toml --out runs/turn.json
```

归档的拟合系数为 [横移](v4/fit-0.003.json)和[转向](v4/turnfit.json)。不同机器上的 BLAS 或接触求解可能造成系数差异。复核冻结版本时使用归档系数，`gait.py` 从相应 TOML 的相对路径读取系数。

横移时使用有泄漏、有幅值限制的速度误差积分调节步幅。转向时同一状态通道用于调节左右支撑。两者复用上一帧前后腿的对称小偏置，航向误差使用左右偏置。这些偏置会进入实际动作，因此需要结合电机分辨率、上帧动作的定义和反馈延迟复核。只在满足配置的指令范围时开启相应补偿。混合指令与模式切换仍可能出现误差。

手工标定数据包括 [168 组切换参数](v3/search/trim2-eval.csv)、[32 组收步参数](v3/search/release-res.csv)、[转向期间横移校正](v4/search/desk2.csv)和[正向横移偏航校正](v4/search/desk3.csv)。转向校正采用 stab1，正向横移采用 side1。校正试验使用了 audit.toml 部分场景，故主压力表属于开发回归。独立横移比较单独列出，未将调参集当作独立测试集。

## 3　高延迟失效和重新标定

V4 只在 0 或 1 帧延迟下训练。在 [24 组扩大扰动](v4/extended.toml)中，将本体感觉延迟提高到两帧，扩大摩擦、横向重心和角速度噪声范围，+Y 场景 12 的峰值偏航达到 48.73°。这组测试暴露了问题，之后转为开发回归，不能继续作为独立成绩。

在其中 8 个正向案例和常规回归中另外 6 个案例上进行[增益消融](v5/search/ab.csv)和[限幅消融](v5/search/sat.csv)。ab0 至 ab17 依次遍历腿部反馈 −0.085、−0.07、−0.055、−0.04、−0.02、0，每档分别搭配 V4 的原始轮速增益、0.55 和 2.5。sat0 至 sat9 使用反馈上限 0.07、0.12、0.17、0.24、0.33，各配原轮速增益与 0.55。对比后选择 ab10 的 −0.04、0.55。转向初始补偿在 [5 档试验](v5/search/yaw5.csv) 中取 drift3，即 −0.006。

两次拟合各用 210 组双向仿真，0、1、2 帧延迟轮换。传感器延迟作用在角速度、重力投影和关节状态上，当前命令与动作历史不延迟。未建模随机网络丢包、命令通道延迟或电机端延迟。以下命令会生成对应的训练数据和估计器。

```bash
for head in obs obs-turn; do
  python collect.py --config experiment.toml --root assets --workers 8 --study "v5/search/$head.toml" \
    --gait v5/search/base.toml --out "runs/$head.npz"
  python fit_speed.py --train "runs/$head.npz" --spec v3/search/fit-0.003.toml --out "runs/$head.json"
done
```

最终冻结系数见 [obs.json](v5/obs.json) 和 [obs-turn.json](v5/obs-turn.json)。这两个小型回归器用显式运动信号训练，和早期的 JEPA 对照分开。V5 冻结后使用 [100 组常规扰动](v5/holdout.toml) 和 [48 组扩大扰动](v5/extended.toml) 新种子独立评估。两者均为横移双向试验，未对所有三轴作同等规模的独立验证。

## 4　复验与可视化

```bash
python gait.py --root assets --config experiment.toml --gait v5/policy.toml --out runs/v5.onnx
cmp policy.onnx runs/v5.onnx
PYTHON=python bash replay.sh fresh 8
```

回归涵盖三轴扫描、组合扰动、简化台阶、变速切换、连续运动、新种子横移、扩大扰动及逐轮接触。验证命令和输入均记录在 [replay.sh](replay.sh) 和 [validate.sh](validate.sh)。使用其他文件名重复运行时需更换输出目录。可在单独目录对其他配置运行 `bash validate.sh v3/policy.toml other 8`。

接触检查在 1 kHz 物理步上测量轮子接触点沿轮轴水平投影的速度。每轮以法向力加权计算速度，同时对法向力至少 5 N 的时刻积分绝对侧滑距离，并报告速度超过 0.02 m/s 的载荷时间占比。这两个阈值属于诊断参数。主表的 slip 在 50 Hz 采样、排除起步段并在轮间合并，故数值不可直接比较。物理模型的接触柔度、轮胎变形与实际地面可能不同。

绘制曲线需 Matplotlib 和 Noto Sans CJK SC。视频依赖 EGL、FFmpeg、libx264、drawtext 和 DejaVu Sans。请先按 [SDK.md](SDK.md) 导出原厂 baseline 工程。

```bash
python chart.py --base results/factory --data v5/results/nominal --font "Noto Sans CJK SC" --dpi 150 --out plot.png
MUJOCO_GL=egl LP_NUM_THREADS=3 python render.py --config experiment.toml --view render.toml \
  --sdk baseline/src/S10_sdk_deploy --policy policy.onnx --results v5/results --out video_run --workers 6
```

视频重新加载带视觉网格的官方 XML 进行闭环仿真，每个镜头会比对 CSV 中的速度、位移和转角。C++ 复验单独通过 [SDK.md](SDK.md) 操作。
