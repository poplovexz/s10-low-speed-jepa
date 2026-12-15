# 山猫 S10 低速轮腿控制与 JEPA 选参对照

面向云深处[开源悬赏 1](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336)的仿真候选 **V2**。部署变更只有一个 [policy.onnx](policy.onnx)。沿用官方 S10 的观测、动作、关节增益和控制周期。提供两条可复现路径，分别用 Python 和官方 C++ 控制器驱动 MuJoCo。

**验证范围**　平地三项正向指令在仿真中均产生同向运动。尚未完成 RK3588 编译、ROS 2 全链路、实机跟踪、越障、步态观感和真实关节温升验收。请先在隔离的仿真环境复核。

[24 秒并排仿真视频](results/comparison.mp4) · [完整 SDK 与编译步骤](SDK.md) · [原始数据](results/) · [实验与训练细节](EXPERIMENTS.md) · [结果检查记录](results/report.txt)

## 三个独立指令

采用相同 XML、初始关节位置和摩擦系数 1.0。每次重置后零指令预热 5 秒，单轴 +0.05 持续 6 秒，其余轴给零，随后停车 2 秒。均速取命令第 1 至 6 秒的机体系分量，位移和转角覆盖全部 6 秒，以起始朝向为参考。原厂列仅描述本试验条件。

| 指令 | 原厂均速 | V2 均速 | V2 相对目标误差 | V2 整段位移或转角 |
|---|---:|---:|---:|---:|
| X +0.05 m/s | +0.011610 | +0.049943 | −0.11% | +0.2971 m |
| Y +0.05 m/s | +0.000007 | +0.047904 | −4.19% | +0.3068 m |
| Yaw +0.05 rad/s | −0.005672 | +0.049694 | −0.61% | +0.2939 rad |

[原厂轨迹与统计](results/factory/) · [候选轨迹与统计](results/nominal/) · [官方 C++ 原厂复测](results/sdk-factory.csv) · [官方 C++ 候选复测](results/sdk-nominal.csv)

![起步、稳态和停车阶段的位移及横移偏航角](results/trajectories.png)

- **横移**　6 秒前向串扰 +4.87 mm，终点偏航 +0.046°，过程中绝对峰值 2.94°，归零 2 秒后相对起始偏航约 +0.64°。稳态横向速度标准差 0.0361 m/s，机身峰值倾角 1.82°。均值会掩盖步态振荡。
- **轮地接触**　各轮在横移统计窗口内接触占比为 36.4% 至 76.0%。按法向力加权的接触点轮轴方向绝对速度均值为 0.00585 m/s，原厂为 0.00114 m/s。原厂几乎没有横移。该指标不能排除实机拖轮。
- **转向与停车**　起步有短暂反摆，6 秒净平移约 2.33 mm，随后 2 秒额外平移约 7.54 mm。零输入也有轻微漂移，见两组 still 行。
- **负载**　前进段最高单关节 RMS 力矩由 5.72 升至 6.14 N·m。整体力矩平方积分不能代表各电机温升，需逐关节复测。

## 快速复现

在 Linux、Python 3.12 的新环境中运行。默认实验不需要 GPU、ROS 或外部下载的机器人模型。以下命令均从仓库根目录执行，每次使用新的输出目录。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS
python check.py --config experiment.toml --study audit.toml --policy policy.onnx --results results

# 先复测四个标称场景，含静止
python sim.py --config experiment.toml --root assets --small --out runs-factory
python sim.py --config experiment.toml --root assets --small --policy policy.onnx --out runs-v2

# 完整回归，最后一个参数为并行进程数
PYTHON=python bash replay.sh fresh 8
cat fresh/holdout-summary.csv
```

主环境为 Python 3.12.3、NumPy 1.26.4、MuJoCo 4.1.0、ONNX 1.23.2、ONNX Runtime 1.32.0。另在 [MuJoCo 3.3.7 与 ORT 1.23.2](results/compat/) 下复验四个场景。官方 C++ 路径使用 SDK 自带的 x86 ORT 1.22.0 和完整视觉模型，两个版本各四场的三轴均速与 Python 路径最大绝对分量差小于 2×10⁻⁸，按各轴 SI 单位计。跨平台数值可能有差异。

`replay.sh` 从原厂权重重新生成 V1、V2 并检查字节一致性，重跑配对场景及横移留出集。`check.py` 检查记录中的模型标识、样本数、配对和动作回放，同时打印本项目定义的失败标志。SDK 复核、视频和离线训练单独执行。

## 横移优化的收益和代价

V1 用上一帧动作恢复对角步态相位，用轮速与陀螺仪反馈抑制转向漂移。V2 在无转向指令的横移期间增加带衰减的航向偏差估计，并根据横向重力投影修正正向步幅。负向步幅单独标定。控制只读官方 57 维观测，仿真器的真实位姿仅用于评估。

在冻结控制参数后，用[独立随机种子](unseen.toml)生成 48 组扰动，每组分别跑正负横移。下表为[配对汇总](results/holdout-summary.csv)，速度误差取绝对值后再平均，偏航按指令结束瞬间计算。

| 方向 | V1 → V2 速度 MAE，m/s | V1 → V2 平均绝对终点偏航 | V1 → V2 最坏途中偏航 |
|---|---:|---:|---:|
| +Y | 0.00634 → 0.00489 | 1.414° → 0.146° | 3.576° → 3.386° |
| −Y | 0.00959 → 0.00189 | 1.359° → 0.104° | 2.985° → 3.001° |

+Y 平均绝对终点偏航下降约 89.7%，平均侧滑指标基本不变。单一标称地面上 +Y 均速从 0.04861 降至 0.04790 m/s，离目标稍远。连续运行 X、Y、Yaw 和停止各 60 秒，中间不复位，摩擦 1.0 时 Y 段内相对段首的峰值偏航从 [5.98°](results/v1/endurance.csv) 降至 [0.57°](results/endurance.csv)。这里只评估了有限时长，传感器零偏可能造成长期漂移。

## 压力与回归测试

| 项目 | 每个策略的样本 | 观测到的结果 |
|---|---:|---|
| [六档摩擦与正负速度扫描](results/sweep.csv) | 186 场 | V2 的 180 个非零指令主轴均速均同向，+0.05 横移为 0.03836 至 0.05617 m/s |
| [组合扰动](results/stress.csv) | 30 组 × 3 轴 × 双向 | V2 的 180 个主轴均速均同向，+Y 范围 0.03886 至 0.06201 m/s，+Yaw 范围 0.04083 至 0.05403 rad/s |
| [简化箱形台阶](results/steps.csv) | 20 场 | 两者均通过相同 6 场，3 cm 全部通过，6 cm 仅摩擦 1.0 通过，9 至 15 cm 均未通过 |
| [连续变速](results/sequence.csv)与[高速回落](results/return.csv) | 96 和 180 段 | 未触发高度或倾角标志。回落到 +0.05 横移的分段均速范围为 0.0174 至 0.0646 m/s |
| [动作一致性](results/parity.json) | 1604 帧和 1024 个合成输入 | 保存的候选动作能逐帧复算，高速区抽样与原厂输出差为零 |

组合扰动覆盖轮地摩擦、机身质量与惯量、横向重心、速度增益、角速度噪声与至多一帧的本体感觉延迟，见 [audit.toml](audit.toml)。主轴同向只要求平均速度与指令同号。机身高度低于 0.22 m 或倾角超过 45° 记为失败。台阶另要求结束时机身中心超过台阶前缘 0.38 m。这些是本项目的仿真判据。高速抽样一致也不能保证切换过程一致。

## JEPA 在哪里起作用

参考 [open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) 的表征增量预测思路，在魔搭 A10 上做了两组离线对照。模型只参与预测和候选排序，部署时只运行单个 ONNX。

- [三种子预测实验](a10-seeds.csv)中，+Y 速度 MAE 的三种子均值为普通回归 0.001257、Δz 0.001405 m/s。
- 用 896 对仿真训练后，从 10 万组新参数中各取 20 组复验。[平均代价](search/scores.csv)越低越好，普通回归 16.698、JEPA 16.992、随机 30.027。前两种方法选出的最佳候选均为 37399。

本次未观察到 JEPA 相对普通回归的独立优势。当前控制效果包含后续步态搜索、反馈和交接逻辑的贡献。详见[实验记录](EXPERIMENTS.md)。

## 来源与许可

本项目代码使用 [BSD-3-Clause](LICENSE)。原厂 ONNX、派生策略中的原厂部分、裁去视觉网格的 MJCF 及视频中的机器人模型来自 [DeepRoboticsLab/sdk_deploy 固定版本](https://github.com/DeepRoboticsLab/sdk_deploy/tree/aebe93a7db39ecfec01af40ba269b8456b733d94)，保留[上游版权与许可](assets/LICENSE-sdk)。`pack.py` 说明了无渲染模型的提取过程。完整工程通过脚本从官方版本取得，其第三方组件遵循各自许可。
