"""Generate an unpublished follow-up for the existing application thread."""
from argparse import ArgumentParser
from pathlib import Path
from accept.audit import parse
from v7.match import load
from sim import digest


def prepare(folder,output):
    root=folder/'results'
    summary=parse(folder/'audit'/'metrics.json')
    key=summary['sha']
    if digest(folder/'policy.onnx')!=key:
        raise ValueError('Model checksum mismatch')
    metrics=parse(folder/'audit'/'matrix.json')
    if metrics['sha']!=key:
        raise ValueError('Evidence mismatch')
    axis=summary['axes']
    raw=parse(root/'scenarios.json')['records']
    trial=next(r for r in raw if r['group']=='low_speed' and r['axis'].upper()=='Y' and
               r['primary_actual']==axis['Y']['actual'])
    pairs=metrics['core']
    n=sum(r['n'] for r in pairs)
    correct=sum(r['correct'] for r in pairs)
    passing=sum(r['passed'] for r in pairs)
    joints=sum(r['joints'] for r in pairs)
    over=sum(r['over'] for r in pairs)
    item=summary['bench']
    terrain,atlas=[summary[k] for k in ['terrain','atlas']]
    missed=len(terrain['lost'])+len(atlas['lost'])
    archive=folder.name
    gait=load(folder/'audit'/'gait.csv')
    roll=next(r for r in gait if r['group']=='active_like_for_like' and r['key']=='roll_rms_deg')
    ratio=float(roll['candidate'])/float(roll['factory'])-1
    if not summary['suite'] or not summary['dynamic'] or missed:
        raise ValueError('Review unresolved regression before preparing the application')
    heading='【领奖申请 | 开源悬赏1】山猫 S10 低速三轴响应补充材料，申请实机协测'
    title=f'## {heading}'
    data=[
        title,'',
        '云深处团队好，补充一份单文件 ONNX 控制策略及复测记录。策略沿用 SDK 现有输入、输出和 20 ms 控制周期。本次调整了直行支撑姿态、横移起步和高阻力下的步态切换，并增加了停车反馈。这里报告的是 MuJoCo 仿真和 x86 SDK 离线回放，尚未经过实机验收。','',
        '三次分别只给一个正向指令，另外两个分量置零。每次发令 10 秒，取最后 8 秒均速。','',
        '| 方向 | 指令 | 仿真均速 |','|---|---:|---:|',
        f'| 前进 | +0.05 m/s | {axis["X"]["actual"]:+.5f} m/s |',
        f'| 横移 | +0.05 m/s | {axis["Y"]["actual"]:+.5f} m/s |',
        f'| 转向 | +0.05 rad/s | {axis["Yaw"]["actual"]:+.5f} rad/s |','',
        f'横移 10 秒的净横向位移为 {trial["disp_y_m"]*100:.2f} cm，末端偏航变化为 {trial["dyaw_deg"]:.2f}°。下方视频采用另一套起步方式，每段发令 6 秒、停车 2 秒，标注末 5 秒均速。','',
        f'![三轴仿真结果和关节扭矩比例]({archive}/results/axes.png)','',
        f'[同指令原厂与候选并排回放]({archive}/results/paired.mp4)　[三轴单独回放]({archive}/results/axes.mp4)','',
        f'三轴组合扰动及持续运行仿真中，{correct}/{n} 场的均速和净位移或净转角均与指令同向，{passing}/{n} 场达到项目内部的速度、姿态筛选条件。'
        f'合成障碍完成 {terrain["complete"]}/{terrain["n"]}，高度图完成 {atlas["complete"]}/{atlas["n"]}，覆盖这两组中原厂完成的全部场景。'
        f'另在 {item["n"]} 个横移及切换工况中，发令段单轮法向接地力峰值的场均值为 {item["force"]:.2f} N，最大值为 {item["maximum"]:.2f} N。','',
        f'有几项风险希望重点复核。三项标准正向指令下，{sum(x["joints"] for x in axis.values())} 项逐关节扭矩对照有 {sum(x["over"] for x in axis.values())} 项超过原厂。'
        f'在上述 {n} 场扩展试验中，{joints} 项里有 {over} 项扭矩均方根高于原厂。在有运动的配对场景组内，横滚角均方根的场均值相对原厂变化了 {ratio:+.1%}。'
        '部分偏载或换速场景有速度误差，停车后仍可能偏航。保留了所有未通过记录。扭矩无法代替关节实测温度，仿真也不能判定真实步态观感。','',
        '希望团队复核这份策略，并在条件允许时协助安排同机测试。请重点核对三个低速方向、同场越障、步态平顺性和美观度，以及相同工况下各关节的起始温度、峰值和温升。谢谢。','',
        f'[策略权重]({archive}/policy.onnx)　[原始数据及未通过记录]({archive}/README.md)　[环境、代码和复现步骤](REPRODUCE.md)','',
        f'模型 SHA-256 为 `{key}`。','']
    rates=root/'heading'/'rates.csv'
    if rates.exists():
        for r in load(rates):
            if r['sha']!=key:
                raise ValueError('Unexpected heading data')
            section=data.index(next(t for t in data if t.startswith('有几项风险')))
            data[section:section]=[f'组合扰动中有一场转向的末段均速为 {float(r["sampled"]):.5f} rad/s，超出内部设定的目标值 ±20% 范围。'
                f'同场以姿态变化核算得到 {float(r["net_in_window"]):.5f} rad/s，保留为未通过样本。','']
    with output.open('x') as f:
        f.write('\n'.join(data))


if __name__=='__main__':
    cli=ArgumentParser()
    for name in ['folder','out']:
        cli.add_argument('--'+name,type=Path,required=True)
    args=cli.parse_args()
    prepare(args.folder,args.out)
