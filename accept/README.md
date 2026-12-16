# 山猫 S10 低速运动响应复核材料

[实测前的仿真报告](straight/README.md)　[策略权重](straight/policy.onnx)　[原厂及候选并排视频](straight/results/paired.mp4)　[三轴图表](straight/results/axes.png)

本次申请对应 `accept/straight/policy.onnx`。根目录与其他目录中的权重保留用于构建或核对，不能替代本次权重。提交前需将对应代码、权重、测试数据和复现过程一并提供。未获得主办方的实机验收结论。

## 复核入口

完整包直接解压。增量包需覆盖至[公开基础提交](https://github.com/poplovexz/s10-low-speed-jepa/tree/f50f157de7f94f831d4fcf1fcce103733e18f1f7)的项目根目录。两种包都从含 experiment.toml 的项目根目录运行。归档内的 accept/SHA256SUMS 对应此次打包文件。复核仅使用本地数据，无需连接设备。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet -c accept/SHA256SUMS
python -m accept.recheck --folder accept/straight --plan accept/audit.toml --risk accept/robust.toml
```

以上命令重建 ONNX 并从记录重算结果。全套物理仿真、SDK 回放、外部场景输入、视频生成和实测记录方法见[复现步骤](REPRODUCE.md)。主要数据按以下方式阅读。

- [三轴与关节](straight/results/screen.json)记录单轴指令和分项检查。[逐关节明细](straight/results/joint-detail.csv)保留高于原厂的场景。
- [组合扰动](straight/results/robust/rows.csv)含原厂与候选的逐项结果。[历次工况复测](straight/results/paired/rows.csv)使用另一组固定种子。
- [接地、地形和停车](straight/audit/metrics.json)列出未完成编号，应与[扩展测试明细](straight/audit/matrix.json)一同查看。原厂与候选都可能未到达终点。
- [原始视频](straight/results/axes.mp4)在发令阶段结束后保留 2 秒停车画面。转向偏航是期望动作，前进、横移和停车时的额外转角应分别评估。
- [实测状态](straight/unmeasured/evidence.json)对应未填写的原始表格，所有待测项均未计入仿真成绩。测试团队可复制 [hardware](straight/hardware/) 目录填写记录。

[官方悬赏要求](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336)包括真实三轴响应、同条件越障、步态平顺与美观、关节温度。仿真数据无法给出获奖概率。
