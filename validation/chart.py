"""Generate the review graphic from the selected ONNX and the two raw data tables."""
from pathlib import Path
import argparse
import csv
import hashlib
import tomllib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def read(path):
    return tomllib.loads(Path(path).read_text())


def rows(path, sha):
    with path.open(newline='') as stream:
        return [r for r in csv.DictReader(stream) if r['sha'] == sha]


def plot(folder, output):
    sha = hashlib.sha256((folder / 'policy.onnx').read_bytes()).hexdigest()
    study = read(read(folder / 'test.toml')['study'])
    protocol = read(study['config'])['protocol']
    design = study['chart']
    runs = rows(folder / 'deployment.csv', sha)
    ref = {r['axis']: r for r in runs if r['platform'] == design['platform'] and r['series'] == 'nominal'}
    cases = rows(folder / 'interrupt/samples.csv', sha)
    cap = read(read(study['risk'])['limits'])['verification']['max_yaw_deg']
    success = sum(int(r['ok']) for r in cases)
    worst = max(float(r['peak']) for r in cases)
    duration = float(next(iter(ref.values()))['duration'])
    mean = duration - float(next(iter(ref.values()))['exclude'])
    plt.rcParams.update({'font.family': design['font'], 'axes.unicode_minus': False})
    navy, sub, sea, alert = '#102e46', '#426174', '#00796f', '#b7461c'
    fig = plt.figure(figsize=(12, 8), facecolor='#f2f6f8')
    def text(x, y, label, size, color=navy, **kw):
        fig.text(x, y, label, fontsize=size, color=color, va='center', **kw)
    def rect(x, y, w, h, fill):
        fig.add_artist(Rectangle((x, y), w, h, facecolor=fill, transform=fig.transFigure, zorder=-1))
    rect(0, .86, 1, .14, navy)
    text(.045, .933, '山猫 S10    低速响应与横移停车', 23, 'white', weight='bold')
    text(.953, .945, 'MuJoCo 仿真  /  尚未实机验收', 13, '#d8e8ef', ha='right')
    text(.953, .9, 'ONNX    ' + sha[:12], 11, '#9cded1', ha='right')
    text(.045, .806, f'单轴 +{protocol["target"]} 指令   ·   发令 {duration:g} 秒，取末 {mean:g} 秒均速', 16, weight='bold')
    text(.954, .806, 'SDK  /  ARM64（QEMU）', 12, sub, ha='right')
    names = ['前进', '横移', '转向']
    for i, (axis, name) in enumerate(zip(protocol['axes'], names, strict=True)):
        row = ref[axis]
        unit = 'rad' if axis == read(folder / 'test.toml')['turn'] else 'm'
        x = .045 + i * .31
        rect(x, .558, .29, .197, 'white')
        rect(x, .558, .004, .197, sea)
        text(x + .021, .716, name + '   ' + axis, 13, sub)
        text(x + .021, .655, f"{float(row['speed']):+.6f}", 20, sea, weight='bold')
        text(x + .207, .652, unit + '/s', 12, sub)
        text(x + .021, .597, f"全段净运动   {float(row['net']):+.4f} {unit}", 12)
    rect(.045, .043, .91, .475, 'white')
    text(.068, .473, '横移减速中突然清零', 16, weight='bold')
    text(.933, .473, f'{success} / {len(cases)} 组达标     最大偏航 {worst:.2f}°', 14, alert, ha='right')
    text(.068, .42, f'每点为清零后 {protocol["stop_s"]:g} 秒内的最大绝对偏航。橙色点超出内部 {cap:g}° 限值，部分点重叠。', 12, sub)
    ax = fig.add_axes([.116, .164, .796, .217])
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#dbe6ec')
    ax.axhline(cap, color=alert, ls='--', lw=1.3)
    ax.scatter([float(r['at']) for r in cases], [float(r['peak']) for r in cases],
               c=[sea if int(r['ok']) else alert for r in cases], s=28, alpha=.78, edgecolors='white', lw=.45)
    ax.set_ylabel('偏航峰值（°）', color=sub, fontsize=11)
    ax.set_xlabel('开始减速至指令清零的时间（秒）', color=sub, fontsize=11)
    ax.set_ylim(bottom=0)
    ax.tick_params(colors=sub, labelsize=10, length=0, pad=6)
    for edge in ax.spines.values():
        edge.set_visible(False)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('output', type=Path)
    plot(Path(__file__).resolve().parent, cli.parse_args().output)
