# 本地重建与复核

建议在 Linux x86_64、Python 3.12 和 C++17 环境使用，所有命令均从包含 experiment.toml 的工程根目录执行。V6 入口为 `v6/policy.onnx`，根目录 `policy.onnx` 是原来已提交的 V5。各脚本按新目录输出，已有结果可单独留存。

## 重建与数值检查

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
sha256sum --quiet -c v6/SHA256SUMS
bash v6/rebuild.sh trial/recover
bash v6/recheck.sh trial/verify 12
```

`rebuild.sh` 从已保存的轨迹参数和减速搜索表恢复候选 L，选择峰值载荷约束下的减速参数，再逐字节核对生成的 ONNX。也可以直接运行 `bash v6/make.sh v6/params.json trial/local.onnx`。策略 SHA-256 为 `0af5d10d3773e2119888dcf25e5838f5c9c1e0bf744692640f05e8a7542ed545`。

`recheck.sh` 用独立 Python 基准做标称仿真、重放、接触、长序列与 V5 旧协议复测。配对场景和合成地形使用同一 MuJoCo 库的 C++ 步进模块，需要 g++。命令最后的数字是并发进程数，可按机器调整。1 kHz 接触明细见 contact.csv。paired.csv 的每一行代表一场，按 id 对齐 V5/V6。快速试验中的 dx 和 dy 取指令末帧起点，正式报告使用 nominal 轨迹在截止时刻的位移。角度默认弧度，带 deg 的列使用度。

## 官方工程和原生 C++ 离线验证

```bash
python prepare_sdk.py --config experiment.toml --spec sdk.toml \
    --policy v6/policy.onnx --reference v6/results/parity.json --out trial/ws-v6
sdk=trial/ws-v6/src/S10_sdk_deploy
bash build_runner.sh "$sdk" x86 trial/runner-v6
python sdk_test.py --config experiment.toml --spec sdk.toml --runner trial/runner-v6 \
    --sdk "$sdk" --reference trial/verify/nominal --out trial/verify/sdk-nominal.csv
```

如已有上游仓库，在 prepare_sdk.py 后添加 `--checkout` 并指定仓库目录。SDK 固定在 aebe93a7db39ecfec01af40ba269b8456b733d94。随附本地 SDK 压缩包可解压到新工作区，使用其中的 src/S10_sdk_deploy 完成离线验证。对比上游与本候选工程，唯一文件差异为 src/S10_sdk_deploy/policy/policy.onnx。

## 图表与视频

图表另需 matplotlib、Noto Sans CJK 字体。视频需要含视觉网格的 SDK、FFmpeg、DejaVu Sans 和 MuJoCo 的 OpenGL 渲染环境。两版同一相机、同一初始条件，分别用物理引擎重算。生成时校验速度、偏航与位移。前 8 秒为实时播放，后 8 秒把起步前两秒按四分之一速度重播，顶部侧滑数值对应完整 6 秒。

```bash
python -m v6.figure --theme v6/theme.json --prior v5/results/nominal \
    --folder v6/results --out trial/verify/summary.png
MUJOCO_GL=egl python -m v6.movie --sdk "$sdk" --config experiment.toml \
    --view render.toml --scene v6/movie.toml --work trial/frames --out trial/verify/comparison.mp4
```

## 训练和搜索记录

配置、初始点与分阶段搜索目标保存在 search 目录。表格里的 gen 和 index 代表代数和代内候选标号。开发阶段部分短测采用缓存的静止初态或单独步态网络，不能将搜索最优值直接用作完整仿真成绩。复核时使用上面生成的完整策略。可从某一保存点复跑单独搜索，例如下列侧倾试验。

```bash
mkdir -p trial/v6
bash v6/build.sh trial/v6/physics.so
bash v6/tune.sh roll roll-repeat 12 --initial v6/search/seed-roll.json
```

复核速度估计器及六个反馈组合可使用以下命令。

```bash
mkdir -p trial/fit
bash v6/calibrate.sh --data trial/fit/cal.npz --out trial/fit/cal.json --workers 12
bash v6/feedback.sh trial/fit
```

每轮可能因运行环境和数值库差异发生分叉，已保存的部署参数为版本核对依据。上述流程只用于离线验证。尚未完成实机步态观感、真实障碍物与同工况逐关节温升复核。
