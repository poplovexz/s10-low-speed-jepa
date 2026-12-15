# 实验与复现

## 1　离线预测

主仿真环境见 requirements.txt。训练环境为魔搭 NVIDIA A10，Python 3.12.13、PyTorch 2.13.0+cu130、NumPy 2.5.2。下面以独立 GPU 环境为例，使用已安装的 CUDA 版 PyTorch。GPU 仅用于训练预测器。完整仿真由 CPU 执行。不要把含有试验中间模型的目录覆盖到原厂安装中。

```bash
python sim.py --config experiment.toml --root assets --out factory_sweep
python probe.py --config experiment.toml --data factory_sweep --device cuda --out probe_run
```

实际 A10 预测实验使用云端仿真输出，仿真依赖为 MuJoCo 3.3.7、ORT 1.23.2。复刻时应使用相同版本。训练集摩擦为 0.55、0.85、1.0、1.2，测试集为 0.4、1.35。probe.py 从数据清单读取预测步数，应使用同一份 experiment.toml 生成数据与训练。每段轨迹只取命令有效区，特征包括角速度、重力投影、关节状态，条件包括指令、前一动作与当前动作。目标是接下来 10 帧的平均机体速度和轮地侧滑。

plain 只拟合物理量，raw 加原始观测的未来增量目标，future 加未来 EMA 表征，delta 预测表征增量，shuffled 打乱增量目标，hybrid 追加方向、模长和线性 CKA。每个种子同批次采样，学习率、辅助权重等参数见 experiment.toml。a10-seeds.csv 是从实际训练结果摘录并舍入的分种子数据。

## 2　步态选参

以下命令均在解压根目录执行，示例采用 8 个进程。CSV 使用新文件名，重复实验应更换输出目录。可直接使用随包数据 `search/train.csv.gz`，略过耗时的第一步。若自行重建，对下方训练命令传入新生成的 `runs/train.csv.gz`。

```bash
mkdir runs
python explore.py --config experiment.toml --root assets --workers 8 --gait sample.toml --count 896 --out runs/train.csv
gzip -n runs/train.csv
python rank.py --config ranking.toml --gait sample.toml --train search/train.csv.gz --out runs/rankings
```

模型训练在 A10 上完成。参数有步幅、转向步幅、角速度反馈、对角支撑、平衡、相位和初始相位。统一物理结果由自编码器重建，JEPA 组另外预测两套动作产生的结果在 EMA 特征空间的差分。此处是同初态的动作参数排序任务，不对实时视觉视频或整机世界模型作泛化声明。训练用 896 对仿真，排名对 10 万个全新参数采样，排序时没有用它们的仿真真值。原始 A10 结果索引在 search/picked.json，GPU 算子和库版本会影响重训排名。使用存档索引可独立重建候选并复验。

```bash
python rank.py --config ranking.toml --gait sample.toml --picked search/picked.json --out runs/candidates.csv
cmp runs/candidates.csv search/candidates.csv
python explore.py --config experiment.toml --root assets --workers 8 --gait sample.toml --input runs/candidates.csv --validation ranking.toml --out runs/valid.csv
python choose.py --config ranking.toml --gait sample.toml --candidates runs/candidates.csv --metrics runs/valid.csv --out runs/scores.csv --selected runs/selected.toml
```

候选清单 SHA-256 为 `a264968085c7ae97d35d8ce8c1ec63e78dbaf2b92bd30ebb63a5cb14ce313a4a`，与云端一致。普通组第 6 名和 JEPA 组第 2 名都是索引 37399。先在训练范围外的新参数上比较，再对共同胜出者做工程调整。两种排序方法共享这一步之后的所有改动。三档验证地面是 0.65、1.0、1.15。

## 3　工程调整

各轮使用固定的阶段起点和搜索边界。以下命令用随包阶段配置和全新输出路径重放，不依赖云端。运行前先创建 runs 目录。探索仅编译低速分支，不包含最终交接逻辑。最终回归一律加载完整 ONNX。

```bash
explore=(python explore.py --config experiment.toml --root assets --workers 8)
finish=(python finish.py --config experiment.toml --ranking finish.toml)
"${explore[@]}" --gait refine.toml --count 384 --out runs/refine.csv
"${finish[@]}" --gait refine.toml --metrics runs/refine.csv --out runs/shortlist.csv
"${explore[@]}" --gait refine.toml --input runs/shortlist.csv --validation finish.toml --out runs/full.csv
"${finish[@]}" --gait refine.toml --metrics runs/full.csv --out runs/refined.toml --full
"${explore[@]}" --gait damping.toml --count 288 --out runs/damping.csv
"${finish[@]}" --gait damping.toml --metrics runs/damping.csv --out runs/damped-top.csv
"${explore[@]}" --gait damping.toml --input runs/damped-top.csv --validation finish.toml --out runs/damped-validation.csv
"${finish[@]}" --gait damping.toml --metrics runs/damped-validation.csv --out runs/damped.toml --full
"${explore[@]}" --gait calibrate.toml --count 24 --out runs/calibrate.csv
python finish.py --config experiment.toml --gait calibrate.toml --ranking calibrate-rank.toml --metrics runs/calibrate.csv --out runs/calibrated.toml --full
```

- refine.toml 以共同优胜步态为基础增加抬腿幅度限速、短期轮速反馈，并重新搜索相位与转向。复核 36 个候选，选中序号 21，编号从 0 开始。
- stance.toml 试图通过腿间距调节支撑，304 组结果中出现反向移动，最终没有采用。记录在 search/stance.csv。
- damping.toml 在上一轮选择上加入带限偏航误差反馈并重调步幅。36 个复核者中选中序号 1。calibrate.toml 只搜索横向步幅，24 个候选中选中序号 11。
- v1.toml 保留校正结果的 gait 表，另在 design 表配置横向步幅限制和模式切换条件。横移或转向占主导时，低速步态与原厂步态直接选路，避免平均动作抵消。前进占主导时用平滑插值。开发中无交接保护的版本出现过高速急降后翻倒，最终增加了姿态保护和原厂步态减速条件。阈值为本次仿真工程选择。

## 4　横移偏航与步幅标定

V2 使用机体角速度与重力投影估算航向变化。在有横移且无转向指令时，按 20 ms 更新带泄漏积分的航向误差，保留系数 0.998，限幅 ±0.09 rad。修正转速为误差乘以 −1.25，限幅 ±0.048 rad/s。前一帧腿部目标中的左右差分承载该状态。它无法长期提供绝对航向。

前后腿的另一组对称偏置记录滤波后的重力投影偏差。正向横移按该估计调整步幅，负向步幅独立校准。所有反馈均来自原有输入，参数见 policy.toml，公式见 gait.py。16 组初筛使用三档摩擦、双向横移、每段 12 秒。随后用 calibration.toml 的 60 组扰动检验侧倾与速度的关系，比较不同补偿幅度。最终保留 first.toml，另用 unseen.toml 的独立随机种子比较 V1 和 V2。

```bash
python explore.py --config experiment.toml --root assets --gait control.toml --count 16 --workers 8 --out runs/control.csv
for name in heading first stronger; do
  python gait.py --config experiment.toml --root assets --gait "results/calibration/$name.toml" --out "runs/$name.onnx"
  python diagnose.py --config experiment.toml --root assets --study calibration.toml --policy "runs/$name.onnx" --workers 8 --out "runs/$name.csv"
done
cmp runs/first.onnx policy.onnx
```

以上三组数据依次对应 results/calibration 下的 lean.csv、corrected.csv、stronger.csv。留出试验和完整对照由 replay.sh 复现。不同平台的接触求解可能累积数值误差，应同时检查方向、轨迹及失败标志。

## 5　图表和视频

图表需要 Matplotlib 和 Noto Sans CJK SC。视频需要 FFmpeg、libx264、drawtext、DejaVu Sans 与 EGL。先按 [SDK.md](SDK.md) 创建 baseline 原厂工程。每个场景重新跑带完整网格的闭环仿真。render.py 会将三轴速度及末端位置和转角与保存的 CSV 做一致性检查。

```bash
python chart.py --base results/factory --data results/nominal --font "Noto Sans CJK SC" --dpi 150 --out plot.png
MUJOCO_GL=egl LP_NUM_THREADS=3 python render.py --config experiment.toml --view render.toml --sdk baseline/src/S10_sdk_deploy --policy policy.onnx --results results --out video_run --workers 6
```

## 文件边界

随包提供原厂与候选策略、生成代码、筛选数据、排序索引、各组验证结果和标准单轴轨迹。probe 与 rank 的辅助训练检查点及完整训练日志留在训练归档，部署和闭环复验不依赖这些检查点。
