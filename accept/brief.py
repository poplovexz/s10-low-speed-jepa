"""Prepare the local Chinese handoff from immutable results. No external publication."""
import argparse
from pathlib import Path
import json
import numpy as np
from sim import digest
from gait import read
from v7.match import load
from accept.supplement import render


def reports(folder,plan):
    ref=read(Path(plan['config']))['protocol']
    sha=digest(folder/'policy.onnx')
    root=folder/'results'
    metrics=json.loads((folder/'audit'/'metrics.json').read_text())
    if metrics['sha']!=sha:
        raise ValueError('Selected export differs from the audit')
    checks=load(root/'transfer.csv')
    for r in checks:
        if r['sha']!=sha:
            raise ValueError('Unexpected model in paired runs')
    missed=[r for r in checks if not int(r['passed'])]
    b=metrics['bench']
    n=metrics['over']
    t=metrics['terrain']
    a=metrics['atlas']
    sdk=metrics['sdk-precision']
    joint=sum(x['joints'] for x in metrics['axes'].values())
    low=sum(x['over'] for x in metrics['axes'].values())
    lines=[
        '# 山猫 S10 低速控制仿真复核','',
        '**仅完成离线仿真及 SDK 回放，尚未获得实机验收结果。**',
        '',
        '[控制器](policy.onnx)　[三轴视频](results/axes.mp4)　[数据图](results/axes.png)　[复现说明](../REPRODUCE.md)　[实测空表](hardware/temperature.csv)',
        '',
        '## 三个正向指令',
        '',
        f'依次单独发送 +{ref["target"]}，其余两轴置零。前进和横移单位为 m/s，转向单位为 rad/s。下表用两个起步方式和统计时段，视频对应最后一列。',
        '',
        '| 指令 | 发令 10 秒，取末 8 秒 | 相对指令误差 | 发令 6 秒，取末 5 秒 |',
        '|---|---:|---:|---:|']
    keys={'X':('前进','vx'),'Y':('横移','vy'),'Yaw':('转向','wz')}
    motion={r['axis']:r for r in load(root/'nominal'/'metrics.csv')}
    for axis,result in metrics['axes'].items():
        name,key=keys[axis]
        speed=result['actual']
        lines.append(f'| {name} {axis} | {speed:.5f} | {speed/ref["target"]-1:+.2%} | {float(motion[axis][key]):.5f} |')
    lines+=['','![仿真与关节负载](results/axes.png)','',
        f'三项正向指令共 {joint} 项关节对照，其中 {low} 项超过原厂。扩展到 [全部场景逐关节明细](results/joint-detail.csv)，{metrics["comparisons"]} 项中有 {n} 项的扭矩均方根或扭矩平方积分高于原厂。'
        f'[分组检查](audit/group-comparison.csv)共有 {metrics["comparisons_group"]} 项，超过原厂 {metrics["groups_over"]} 项。仿真扭矩不能换算成实测温度。',
        '',
        '## 复测与失败样本','',
        f'- [独立评测](results/screen.json)的 {metrics["profiles"]} 个场景及 [动态测试](results/dynamic.json)的 {metrics["profiles_dynamic"]} 个场景，合计 {metrics["falls"]} 次跌倒、{metrics["nonfinite"]} 次非有限值。综合检查通过 {sum(metrics["passes"].values())}/{len(metrics["passes"])}，动态检查{"通过" if metrics["dynamic"] else "未通过"}。这些是复测脚本的判定。',
        f'- [接地力](audit/contact.csv)覆盖 {b["n"]} 个场景，发令段各场单轮法向力峰值平均 {b["force"]:.2f} N，最大 {b["maximum"]:.2f} N。反向 {b["wrong_way"]} 次，失稳 {b["failed"]} 次。净速度同向仍可能出现偏航或短时摆动。',
        f'- [合成越障](results/terrain.csv)完成 {t["complete"]}/{t["n"]}，原厂完成的 {t["stock"]} 场中漏过 {len(t["lost"])} 场。[高度场](results/atlas.csv)完成 {a["complete"]}/{a["n"]}，原厂完成的 {a["stock"]} 场中漏过 {len(a["lost"])} 场。未完成编号见[核对表](audit/metrics.json)。',
        f'- [双起步摩擦扫描](results/transfer.csv)中 {len(checks)-len(missed)}/{len(checks)} 场达到内部筛选条件。只测了横移和转向，均速需达到指令的 80% 至 120%，横移偏航峰值不超过 5°。结果仅适用于所列场景。',
        f'- [SDK 单精度回放](results/sdk-precision.csv)共 {sdk["n"]} 场，最大速度差 {sdk["max_delta"]:.3g}。该结果不包含实机通信、执行器、地面和热响应。']
    for r in missed:
        lines.append(f'- 未通过的 {r["axis"]} 工况为起步模式 {r["profile"]}，摩擦系数 {r["mu"]}，均速 {float(r["actual"]):.5f}，发令期间偏航峰值 {float(r["peak_abs_yaw_deg"]):.2f}°。')
    lines+=render(folder,sha)
    lines+=['','## 仍需实机验证','',
        '按[官方要求](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336)，还需确认真实三轴响应、同场越障、步态观感和关节温度。请由厂家用同一台机器对照原厂，并保留每场的起止温度、峰值温度、视频及中止记录。仿真没有提供获奖概率的样本。',
        '',f'模型 SHA-256 为 `{sha}`。','']
    with (folder/'README.md').open('x') as f:
        f.write('\n'.join(lines))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('folder','plan'):
        cli.add_argument('--'+key,required=True,type=Path)
    a=cli.parse_args()
    reports(a.folder,read(a.plan))
