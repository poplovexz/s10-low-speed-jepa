"""Format matched stress measurements and explicit caveats for the report."""
from v7.match import load
from accept.audit import parse


def render(folder,sha):
    scope=folder/'audit'
    f=scope/'matrix.json'
    if not f.exists():
        return []
    results=parse(f)
    if results['sha']!=sha:
        raise ValueError('Unrelated supplementary checks')
    rows=results['core']
    names={'X':'前进','Y':'横移','Yaw':'转向'}
    titles={'mixed':'组合扰动','duration':'持续运行'}
    lines=['','## 实机前的补充检查','',
        '原厂和候选使用相同的仿真条件与种子。组合扰动每场 10 秒，持续运行每场 60 秒。两者均去掉前 2 秒再计算速度。前进和横移单位为 m/s，转向单位为 rad/s。','',
        '| 试验 | 方向 | 速度与位移同向 | 通过内部筛选 | 均速范围 | 扭矩均方根高于原厂 |',
        '|---|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {titles[r["group"]]} | {names[r["axis"]]} | {r["correct"]}/{r["n"]} | '
            f'{r["passed"]}/{r["n"]} | {r["minimum"]:.5f} 至 {r["maximum"]:.5f} | {r["over"]}/{r["joints"]} |')
    n=sum(r['n'] for r in rows)
    pairs=load(folder/'results'/'robust'/'pairs.csv')
    if n!=len(pairs):
        raise ValueError('Missing pairs')
    max_ratio=max(float(r['work_ratio']) for r in pairs)
    over=sum(r['over'] for r in rows)
    count=sum(r['joints'] for r in rows)
    lines+=['',f'[配对原始结果](results/robust/rows.csv)共 {n} 对。候选全机关节扭矩平方积分总和最高为同工况原厂的 {max_ratio:.1%}。逐关节看，{count} 项中有 {over} 项扭矩均方根高于原厂。'
        '速度和净运动方向都要为正，速度在目标的 80% 至 120% 内。前进与横移还要求偏航不超过 5°。未标定地面、惯性、噪声和执行器的真实分布，不能据此推算实机通过率。','']
    earlier=folder/'results'/'paired'/'summary.json'
    if earlier.exists():
        fixed=parse(earlier)
        if fixed['sha']!=sha:
            raise ValueError('Incompatible earlier scenario replay')
        check=fixed['checks']
        lines+= [f'另用[先前固定的环境](results/paired/summary.json)复测同一模型，通过 {sum(r["passed"] for r in check)}/{sum(r["n"] for r in check)}。'
                 '固定环境用于回归核查，其中持续运行部分与上表相同，不能视为独立样本。','']
    rates=folder/'results'/'heading'/'rates.csv'
    if rates.exists():
        for row in load(rates):
            if row['sha']!=sha:
                raise ValueError('Yaw replay is for another model')
            lines+= [f'在新增组合扰动的转向第 {row["id"]} 场，原筛选均速 {float(row["sampled"]):.5f} rad/s 超出上限。'
                     f'用[相同时间窗的姿态记录](results/heading/{row["id"]}.csv)直接计算转角变化，得到 {float(row["net_in_window"]):.5f} rad/s。'
                     f'包含起步的全程均速为 {float(row["net_entire_command"]):.5f} rad/s。保留原判定为未通过。','']
    def total(group):
        return f'{group["passed"]}/{group["n"]}'
    for group,stats in results['challenge'].items():
        name={'eccentric':'高摩擦偏载','switch':'中速横移'}[group]
        lines.append(f'- [额外{name}](results/challenge.csv)通过 {total(stats)}，未通过编号为 {stats["missed"]}。')
    t=results['probes/speeds']
    p=results['probes/payload']['payload']
    lines.append(f'- [固定偏载扫描](results/probes/payload.csv)通过 {total(p)}。[双向横移扫速](results/probes/speeds.csv)中 {t["within"]}/{t["n"]} 场均速在目标的 80% 至 120% 内。')
    for k,label in [('load-check','第一组'),('load-fresh','第二组')]:
        t=results[k]
        lines.append(f'- [{label}长时扰动](results/{k}.csv)中 {t["within"]}/{t["n"]} 场达到速度和高度筛选条件。')
    repeat=parse(scope/'metrics.json')['repeat']
    t=results['traces']['continuous']
    lines.extend([
        f'- [横移与停车](results/repeat.csv)在行进时通过 {total(repeat)}。把停车偏航也计入后通过 {repeat["whole_pass"]}/{repeat["n"]}。该组混合不同速度，含非悬赏指令。',
        f'- [连续换速](results/traces/continuous.csv)持续 {t["s"]:.0f} 秒，最大相对偏航 {t["heading_deg"]:.2f}°，单轮接地峰值 {t["peak_N"]:.1f} N。原始失败和未完成项见[附表](audit/matrix.json)。'])
    gait=load(scope/'gait.csv')
    v={r['key']:float(r['candidate'])/float(r['factory'])-1 for r in gait if r['group']=='active_like_for_like'}
    lines+=['','## 步态与温升风险','',
        f'[分组步态数据](audit/gait.csv)中，在有运动的对照组内，动作变化率指标相对原厂为 {v["action_rate_rms"]:+.1%}，动作急动度指标为 {v["action_jerk_rms"]:+.1%}，'
        f'横滚角均方根为 {v["roll_rms_deg"]:+.1%}，俯仰角均方根为 {v["pitch_rms_deg"]:+.1%}。分组数值先逐场计算后等权平均。横滚仍有增大风险。'
        '原厂低速横移时位移很小，动作幅度无法直接判断运动是否美观。请结合[同指令并排视频](results/paired.mp4)，由主办方评估真实步态。','',
        '推荐先核对偏载时的支撑关节、前轮扭矩和停车姿态。温度需要独立测量，不可从扭矩表直接换算。'
        '实测表包括[速度](hardware/speed.csv)、[温度](hardware/temperature.csv)和[越障及步态](hardware/course.csv)。']
    return lines
