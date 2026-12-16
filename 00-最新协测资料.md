# 山猫 S10 低速响应协测资料

**本次仅使用 [calibrate/sync/policy.onnx](calibrate/sync/policy.onnx)。** SHA-256 为 `c0d3461f96bc98ae976eeafdd58709071911d960048c7836cf05513185343e06`。

建议先看[协测申请预览](emulation/协测申请预览.md)和[最新复核结论](emulation/README.md)。本包为离线仿真与复核资料，尚无实机验收和温度结果。

[原厂与候选并排视频](calibrate/sync/results/paired.mp4) · [起步与延迟数据图](emulation/results.png) · [跨平台轨迹与评分](emulation/verified/results.csv) · [实测模板](calibrate/sync/hardware)

[原来使用的仿真脚本](calibrate/README.md)给出三条正向指令的扭矩对照为 0/48 项高于原厂。厂商 SDK 渐进起步下，三个初始高度分别测得 4、5、5 项偏高。请按不同流程分别解读，最终以实机温度对照为准。

[基础复现说明](calibrate/REPRODUCE.md)和[增补复现说明](emulation/README.md#离线复核步骤)包括校验命令与未完成样本。除以上指定模型与本次预览外，归档中的旧模型、历史说明和申请草稿用于追溯试验。
