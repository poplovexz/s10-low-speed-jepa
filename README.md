# 山猫 S10 低速轮腿控制 · 实机协测申请

**本次复核请使用 [validation/policy.onnx](validation/policy.onnx)**，SHA-256 为 `3dd05718b510fe2584433083c1307224223c52e0a95fbce717d5b9ec3915eccd`。根目录及其他目录中的模型保留用于复现历史结果。

[复测报告与已知问题](validation/) · [构建与运行](validation/REPRODUCE.md) · [24 秒仿真视频](validation/axes.mp4) · [逐场数据](validation/deployment.csv) · [实测记录模板](validation/hardware/) · [社区申请帖](https://developer.deeprobotics.cn/community/t/1-s10-v5/396)

SDK 的 C++ 运行器在 x86 和 QEMU 模拟的 ARM64 上回放相同的 22 个工况，均通过内部运动判定。标准起步分别给定 +0.05 指令，模拟 ARM64 的前进、横移和转向均速为 +0.050055 m/s、+0.050076 m/s、+0.048448 rad/s。合成地形完成 41/48 场。

三种高度起步的 144 个关节项中，按发令全段 10 秒统计，扭矩均方根均未高于同场原厂。单看前两秒仍有 15 项偏高。横移减速中突然清零，240 条记录有 70 条超出内部 5° 偏航限值。**目前仅有仿真数据，尚无实机温升或验收结论。**

![三轴低速均速、全段净运动与清零后偏航](validation/results.png)

<details>
<summary>前一次协测申请与跨平台回放</summary>

**前一次申请复核 [calibrate/sync/policy.onnx](calibrate/sync/policy.onnx)。** 以下均为仿真记录，尚无实机验收或温升结论。

[前一次申请](emulation/协测申请预览.md) · [跨平台结果与未通过样本](emulation/) · [构建及复现](calibrate/REPRODUCE.md) · [原厂与候选并排视频](calibrate/sync/results/paired.mp4) · [三轴视频](calibrate/sync/results/axes.mp4) · [实测记录模板](calibrate/sync/hardware/)

在 MuJoCo 中使用厂商 SDK 的 C++ 策略运行器与 ARM64 推理库（QEMU），每次单独下发一条 +0.05 指令，其余分量置零。发令 10 秒，取末 8 秒均速。前进 +0.05005 m/s，横移 +0.05079 m/s，转向 +0.05250 rad/s。此处未测设备端实时性。

起步方式会改变关节负载。三个初始高度下，分别有 4、5、5 项关节扭矩均方根高于同场原厂。三个偏载横移工况在 40 ms 感知延迟下均低于内部筛选速度下限。详见[原始数据和关节明细](emulation/verified/)。各场实机温升仍需同机测量。

![偏载横移与起步负载](emulation/results.png)

策略 SHA-256 为 `c0d3461f96bc98ae976eeafdd58709071911d960048c7836cf05513185343e06`。请从仓库根目录按[离线复核步骤](emulation/README.md#离线复核步骤)执行。仓库其他模型用于复现和追溯历史结果。

</details>

<details>
<summary>历史申请与复现记录</summary>

## 早期仿真复核 · V8

[本轮说明与风险](v8/)　[模型 v8/policy.onnx](v8/policy.onnx)　[24 秒仿真视频](v8/results/s10-v8.mp4)　[逐场数据](v8/results/)　[复现步骤](v8/REPRODUCE.md)

在 MuJoCo 中分别下发 +0.05 的三条正向单轴指令。视频对应的末 5 秒均速为前进 +0.05011 m/s、横移 +0.05112 m/s、转向 +0.05259 rad/s。已完成 x86 SDK 离线闭环复核，尚未实机验收。偏载偏航、中速横移、轮地接触、越障和关节温升仍需复核。

![V8 单轴响应、轮地接触及关节扭矩](v8/results/metrics.png)

历史版本可查阅 [V7](v7/) 和 [V6](v6/)。复核 V8 请使用上方的模型路径，仓库根目录的模型属于历史版本。

<details>
<summary>展开历史申请记录及其复现信息</summary>

## 历史记录 · V5 申请

以下记录和根目录的 `policy.onnx` 对应首次申请。复核本次申请请使用页面顶部指定的模型。

面向云深处[开源悬赏 1](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336)。保留原厂 57 维观测、16 维动作、关节 PD 和控制周期。用关节与 IMU 信号估计横移速度，结合角速度反馈控制横移和转向。运行时只需替换一个 [policy.onnx](policy.onnx)。

**V5 结论**　三项单轴目标在 MuJoCo 中均产生同向运动。官方 C++ 策略控制器已在 x86_64 离线复验。尚未在 RK3588 上编译、运行完整 ROS 2 链路或进行实机验收。拖轮、实际温升和步态观感仍需同机对照。

[24 秒中文对比视频](v5/matched/comparison-zh.mp4) · [60 组配对测试与图表](v5/matched/) · [完整 SDK 工程生成、RK3588 编译及回退](SDK.md) · [训练和优化细节](METHOD.md) · [V5 基础数据](v5/results/) · [检查记录](v5/results/report.txt)

## 复核对象

- **文件**　根目录 `policy.onnx`，SHA-256 为 `799c88a8f0f9883bb41207244067f03a12fbb5e78ef95b94e4bd02b2f62cd358`。配置与两组速度估计系数见 [v5](v5/)。
- **上游**　[DeepRoboticsLab/sdk_deploy，aebe93a](https://github.com/DeepRoboticsLab/sdk_deploy/tree/aebe93a7db39ecfec01af40ba269b8456b733d94)。生成的工程包含完整 `src/S10_sdk_deploy`、`src/drdds` 和上游许可。原厂与候选工作区逐文件比较，仅 `src/S10_sdk_deploy/policy/policy.onnx` 不同。
- **复现环境**　Linux x86_64，Python 3.12.3、NumPy 1.26.4、MuJoCo 4.1.0、ONNX 1.23.2、ONNX Runtime 1.32.0。另以 [MuJoCo 3.3.7 和 ORT 1.23.2](v5/results/compat/) 复验。C++ 复验使用上游附带的 ORT 1.22.0。

## 三个独立指令

平地滑动摩擦系数 1.0。每场重置至相同参考关节角，零指令预热 5 秒，单轴正向指令 6 秒后归零 2 秒。物理步 1 ms，策略周期 20 ms。均速取命令最后 5 秒的机体系速度分量。位移和转角包含完整起步过程，以指令发出时的机身朝向为参考。

| 指令，其余为零 | 原厂均速 | V5 均速 | V5 相对目标误差 | V5 整段响应 |
|---|---:|---:|---:|---:|
| X +0.05 m/s | +0.011610 | +0.049936 | −0.13% | 前进 0.2971 m |
| Y +0.05 m/s | +0.000007 | +0.049234 | −1.53% | 横移 0.3046 m |
| Yaw +0.05 rad/s | −0.005672 | +0.050503 | +1.01% | 转动 0.3125 rad |

[原厂记录](results/factory/) · [V5 记录](v5/results/nominal/) · [C++ 原厂](results/sdk-factory.csv) · [C++ V5](v5/results/sdk-nominal.csv)

![V5 与原厂的仿真位移、转角及横移期间偏航，阴影为归零后两秒](v5/results/trajectories.png)

- 横移 6 秒，沿前进方向串扰 +6.80 mm，终点偏航 +0.193°，过程中绝对峰值 2.11°，停车 2 秒后约 −0.60°。横向速度标准差 0.0300 m/s，倾角峰值 0.87°。
- 原地转向 6 秒，终点净平移 0.79 mm，过程中最大平移 27.72 mm，归零后 2 秒额外平移 5.99 mm。只看终点会低估瞬时偏移。
- 两套控制器各跑静止和三项指令。V5 在官方 C++ 和 Python 路径下的各轴均速最大绝对分量差小于 0.000001，按各轴 SI 单位计。C++ 路径直接调用上游 `getRobotAction`，包含上帧动作、指令换算与启动缓升，未覆盖 ROS 话题、设备启动和传感器标定。

## 可靠性与代价

[30 组开发压力测试](v5/results/stress.csv)组合改变轮地摩擦、机身质量与惯量、横向重心、速度增益、角速度噪声及 0 或 20 ms 的感知延迟。三轴正负向共 180 场，主轴均速均与命令同向。+X 为 0.04987 至 0.05003 m/s，+Y 为 0.04739 至 0.05069 m/s，+Yaw 为 0.04898 至 0.05098 rad/s。该表包含参与过开发的条件。

冻结参数后另生成 [100 组双向横移](v5/results/holdout-summary.csv)。两版本使用相同的扰动与噪声，比较对象是 [V2](V2.md)。每个方向各 100 场。

| 指标 | +Y，V2 → V5 | −Y，V2 → V5 |
|---|---:|---:|
| 速度平均绝对误差，m/s | 0.004057 → 0.000745 | 0.001782 → 0.001053 |
| 最坏途中偏航 | 3.44° → 2.80° | 3.12° → 2.75° |
| 平均绝对终点偏航 | 0.169° → 0.215° | 0.134° → 0.217° |
| 50 Hz 侧滑指标，m/s | 0.00577 → 0.00389 | 0.00790 → 0.00574 |

V5 的正向速度误差下降 81.6%，两侧的平均绝对终点偏航略有上升。还有一组专门用于排查延迟风险的试验，详见下文。

### 延迟、拖轮和步态切换

- **延迟**　在 [V4 的 24 组反例回归](v5/results/retest-summary.csv)中，正向最坏途中偏航从 48.73° 降至 3.17°。另用[新种子 48 组](v5/results/extended-summary.csv)，将本体感知延迟设为 40 ms，同时扩大噪声、摩擦及横向重心扰动。V5 正向最坏偏航 3.26°，均速范围 0.0373 至 0.0582 m/s。两项独立横移试验共 296 场，未出现平均速度反向或姿态失败标志。
- **逐轮侧滑**　[1 kHz 接触记录](v5/results/contact.csv)覆盖完整 6 秒，含起步。摩擦 1.0 的正向横移中，四轮平均载荷加权侧滑速度由 V2 的 0.00936 降至 0.00785 m/s，但载荷至少 5 N 时的平均累计绝对侧滑距离由 24.6 增至 26.6 mm。V5 右前轮为 30.5 mm，需实机重点观察。原厂在本试验几乎没有横向位移，侧滑低不能直接视为同等运动能力下的基准。
- **切换**　[高速回落](v5/results/return.csv)的 180 段与[连续变速](v5/results/sequence.csv)的 96 段未触发失败标志。由 +0.35 m/s 直接切换到 +0.05 m/s 横移时，最坏段内相对偏航 7.93°。另做[连续 240 秒运行](v5/results/endurance.csv)，X、Y、Yaw、停车各 60 秒，中间不复位。摩擦 1.0 时横移均速 0.04856 m/s，峰值偏航 2.11°，高于 V2 对应的 0.57°。
- **越障**　[简化箱形台阶](v5/results/steps.csv)共 20 组，两者通过相同的 6 组。3 cm 全部通过，6 cm 仅在摩擦 1.0 下通过，9 至 15 cm 均未通过。测试速度为 0.5 和 0.8 m/s，落在原厂动作区，无法证明低速越障或其他障碍等效。
- **负载**　[标称单轴场景](v5/results/sweep.csv)最高单关节 RMS 力矩，原厂与 V5 前进为 5.72 和 5.51 N·m，横移为 5.79 和 3.65 N·m，转向为 6.02 和 3.37 N·m。模拟力矩不能证明电机温升合格。

平均速度与指令同号只说明方向。高度低于 0.22 m 或机身倾角大于 45° 记为姿态失败，台阶另要求机身中心在结束时超过前缘 0.38 m。以上阈值由本项目用于排查问题，悬赏验收以主办方实机判断为准。

## 快速复现

在本项目根目录运行，使用新的输出目录。平地仿真无需 GPU、ROS 或外部机器人网格。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS
python check.py --config experiment.toml --study audit.toml --policy policy.onnx --results v5/results

# 静止和三轴单独给定
python sim.py --root assets --config experiment.toml --small --out runs-factory
python sim.py --root assets --config experiment.toml --small --policy policy.onnx --out runs-v5

# 完整回归，最后一个参数为进程数
PYTHON=python bash replay.sh fresh 8
```

在工程生成前确认候选 SHA-256。使用官方控制器需区分用户比例与物理指令，具体换算及命令见 [SDK.md](SDK.md)。请保留原厂工作区，先做离线复验。

## JEPA 的作用和归属

参考 [open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) 的表征增量思路，在魔搭 A10 上对比离线预测器和步态筛选器。[普通回归和 JEPA](search/scores.csv) 找到了同一个最优初始参数组 37399。未观察到 JEPA 相对普通回归的独立优势。最终效果包含后续步态优化、限幅反馈和基于传感器的速度估计。部署无须运行 JEPA。详见[训练对照](EXPERIMENTS.md)和[各版取舍](METHOD.md)。

自有代码采用 [BSD-3-Clause](LICENSE)。原厂权重、派生模型中的原厂部分、去掉视觉网格的 MJCF 及视频中的机器人模型来自上述官方 SDK，保留[上游许可](assets/LICENSE-sdk)。完整工程由脚本从上游固定提交取得，第三方组件保留各自许可。

</details>

</details>
