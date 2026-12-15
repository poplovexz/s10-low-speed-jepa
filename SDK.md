# S10 SDK 工程与复核步骤

## 版本和交付边界

工程取自 [DeepRoboticsLab/sdk_deploy](https://github.com/DeepRoboticsLab/sdk_deploy/tree/aebe93a7db39ecfec01af40ba269b8456b733d94)，固定提交 `aebe93a7db39ecfec01af40ba269b8456b733d94`。按该版本[官方部署说明](https://github.com/DeepRoboticsLab/sdk_deploy/blob/aebe93a7db39ecfec01af40ba269b8456b733d94/src/S10_sdk_deploy/README.md)保留完整 `src/S10_sdk_deploy` 和 `src/drdds` 两个包，含模型、网格、C++ 源码、消息定义、第三方头文件及 x86、arm 依赖。其他机型未导出。

| 项目 | 本次验证情况 |
|---|---|
| 从网络生成工程、从本地固定提交生成工程 | 两份工程内容一致 |
| 原厂和候选工程逐文件比较 | 只有 `src/S10_sdk_deploy/policy/policy.onnx` 内容变化 |
| Linux x86_64，官方 S10PolicyRunner 与 SDK 自带 ORT 1.22.0 | C++17 编译成功，原厂及候选各 4 场 MuJoCo 闭环运行完成 |
| ROS 2 节点、colcon 和 RK3588 | 下方提供编译命令，尚未在目标环境执行 |
| 连接机器人、固件及实机评测 | 未执行 |

## 1　生成完整工作区

在本项目根目录运行，使用 Git 和 Python 3.12。`prepare_sdk.py` 直接从官方仓库取固定提交，核对原厂模型摘要，按需写入候选模型。拒绝覆盖已有输出目录。脚本不修改全局配置和现有 SDK。

```bash
python3.12 prepare_sdk.py --config experiment.toml --spec sdk.toml \
  --policy policy.onnx --reference v5/results/parity.json --out ws
sha256sum ws/src/S10_sdk_deploy/policy/policy.onnx
tar -czf s10-sdk-v5.tar.gz -C ws LICENSE src
```

若已有包含该提交的官方 Git 仓库，可加 `--checkout /path/to/sdk_deploy`。仅做原厂对照时，省略候选模型和参考记录。以下第二条命令预期只报告一个文件差异。

```bash
python3.12 prepare_sdk.py --config experiment.toml --spec sdk.toml --out baseline
diff -qr baseline/src ws/src
```

| 模型 | SHA-256 |
|---|---|
| 原厂 | `92db62c118c4ebad3da8bfedb89691f8caae8803966b472b4ce541e1a32f2d0d` |
| V5 | `799c88a8f0f9883bb41207244067f03a12fbb5e78ef95b94e4bd02b2f62cd358` |

## 2　无需 ROS 的官方 C++ 闭环复核

先激活 README 的 Python 环境并生成上面两个工作区。需要 Linux x86_64、Bash 和支持 C++17 的 g++。本项目 `sdk_runner.cpp` 调用上游 [S10PolicyRunner](https://github.com/DeepRoboticsLab/sdk_deploy/blob/aebe93a7db39ecfec01af40ba269b8456b733d94/src/S10_sdk_deploy/run_policy/s10_policy_runner.hpp) 的 `OnEnter` 和 `getRobotAction`，不更改上游头文件。输入仅来自本地 MuJoCo。子进程通过标准输入输出交换状态和 PD 目标，无需设备或 ROS 话题。

```bash
bash build_runner.sh ws/src/S10_sdk_deploy x86 sdk_runner
python sdk_test.py --config experiment.toml --spec sdk.toml --runner ./sdk_runner \
  --sdk ws/src/S10_sdk_deploy --reference v5/results/nominal --out sdk-run-v5.csv
python sdk_test.py --config experiment.toml --spec sdk.toml --runner ./sdk_runner \
  --sdk baseline/src/S10_sdk_deploy --reference results/factory --out sdk-run-factory.csv
```

每场独立启动官方控制器，用完整 XML 和控制器实际输出的 kp、位置目标、kd、速度目标与前馈做 1 kHz 积分。每 20 ms 发送一次关节位置、速度、机身旋转矩阵、角速度和指令。观测构造、动作排序、启动缓升和上一帧动作由官方实现负责。Python 中的参考会话只做签名检查，实际控制由 C++ 推理。核对结果见 [V5](v5/results/sdk-nominal.csv) 与[原厂](results/sdk-factory.csv)。

`sdk.toml` 的 0.001 容差只用于识别两种模拟实现之间的异常差异。位置、角度、速度均保留原始数据供进一步检查。此路径不模拟 ROS 调度、键盘、DDS 或真实感知误差。

## 3　指令单位

模型接口保持 `obs [1,57] → actions [1,16]`，均为 float32。官方控制器会把 `UserCommand` 的三个比例乘以 1.5、0.5 和 0.6。`sdk_test.py` 使用逆比例，`sim.py` 在策略输入端直接填物理量。两条路径的实际目标一致。

| 本次目标 | forward_vel_scale | side_vel_scale | turnning_vel_scale |
|---|---:|---:|---:|
| +0.05 m/s 前进 | 0.03333333 | 0 | 0 |
| +0.05 m/s 横移 | 0 | 0.10 | 0 |
| +0.05 rad/s 转向 | 0 | 0 | 0.08333333 |

该表只针对固定版本的 `UserCommand` 层。若上层接口已经使用物理量，应先核实其映射。该版本 `main.cpp` 默认走键盘输入，未改写成 DDS。复核时需记录比例换算后到达策略的输入，避免把同一比例当成三个物理目标。

## 4　完整 ROS 2 包的编译命令

### x86_64 仿真工作区

按上游说明使用 Ubuntu 22.04、ROS 2 Humble 以及 colcon。依赖包括 ament_cmake、rclcpp、rosidl_default_generators、geometry_msgs、sensor_msgs 和 std_msgs。下列命令在配置好 ROS 的新终端运行，仿真器还需要兼容 ROS 解释器的 NumPy、MuJoCo 和 SciPy。

```bash
cd ws
source /opt/ros/humble/setup.bash
colcon build --packages-up-to s10_sdk_deploy --cmake-args -DBUILD_PLATFORM=x86
source install/setup.bash
ros2 pkg executables s10_sdk_deploy
```

### RK3588 目标板

将 `s10-sdk-v5.tar.gz` 置于目标板的空工作目录，原地解压编译。按固定版本官方 ARM 示例使用 Foxy。若评审镜像预装其他 ROS 2 发行版，应按镜像实际路径加载对应环境，使用新的工作区。不要混用不同发行版的 build 或 install 目录。

```bash
mkdir s10-v5
tar -xzf s10-sdk-v5.tar.gz -C s10-v5
cd s10-v5
source /opt/ros/foxy/setup.bash
command -v colcon aarch64-linux-gnu-gcc aarch64-linux-gnu-g++
sha256sum src/S10_sdk_deploy/policy/policy.onnx
colcon build --packages-up-to s10_sdk_deploy --cmake-args -DBUILD_PLATFORM=arm
source install/setup.bash
ros2 pkg executables s10_sdk_deploy
file install/s10_sdk_deploy/lib/s10_sdk_deploy/rl_deploy
ldd install/s10_sdk_deploy/lib/s10_sdk_deploy/rl_deploy
```

检查 drdds 和 s10_sdk_deploy 均构建成功，目标文件为 AArch64，依赖列表没有缺失库。上游 [rl_control_state.hpp](https://github.com/DeepRoboticsLab/sdk_deploy/blob/aebe93a7db39ecfec01af40ba269b8456b733d94/src/S10_sdk_deploy/state_machine/quadruped_wheel/rl_control_state.hpp) 通过编译时源码位置寻找策略，CMake 还引用源码树下的动态库。编译后保留整个目录及原路径。上面只执行编译和静态检查，不启动设备控制。

## 5　回退与实机待测

推荐将原厂和候选保存在独立目录并分别编译。在停止控制进程后切换到原厂工作区，核对上表原厂 SHA-256，并在新的终端加载原厂环境。若仅有候选工作区，可用项目的 `assets/policy/policy.onnx` 恢复对应源路径，校验后重新加载。请勿在线替换运行中的控制器。

建议由具备 S10 测试条件的团队按同机、同地面、同载荷和相近初始温度交替复核两个版本。

1. 单独下发三个目标，记录实际输入、位姿真值、横移串扰、峰值及停稳偏航，重点检查轮部拖地和起步反摆。
2. 同障碍与相同进入速度比较通过率、接触及姿态，并测试从较高速回落至低速时的响应。
3. 正面与侧面同视角录像，评估步态平顺和观感。
4. 逐关节保存起始、峰值和温升曲线。当前力矩统计无法推断真实关节温度。
