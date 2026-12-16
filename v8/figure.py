"""Render an own-model results sheet from CSV files."""
import argparse
import csv
import tomllib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
import subprocess


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def chart(a):
    c=tomllib.loads(a.theme.read_text())['layout']
    cfg=tomllib.loads(a.config.read_text())
    p,r=cfg['protocol'],cfg['runner']
    metrics={x['axis']:x for x in rows(a.input/'nominal/metrics.csv')}
    forces={x['section']:x for x in rows(a.input/'bench-summary.csv')}
    loads=[v for v in rows(a.input/'joint-load.csv') if v['group']==c['group']]
    if len({v['sha'] for v in [*loads,*forces.values()]})!=1:
        raise ValueError('Mixed models')
    color,muted=c['ink'],c['sub']
    font=FontProperties(fname=subprocess.check_output(
        ['fc-match','-f','%{file}',c['font']],text=True))
    fig=plt.figure(figsize=c['figsize'],dpi=c['dpi'],facecolor=c['paper'])
    def text(x,y,s,size,ink=color,align='left'):
        fig.text(x,y,s,fontproperties=font,fontsize=size,color=ink,va='center',ha=align)
    def panel(box):
        ax=fig.add_axes(box,facecolor=c['axis'])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        return ax
    text(.04,.949,c['title'],24)
    text(.04,.893,c['subtitle'],13,muted)
    panel([.036,.643,.928,.205])
    text(.058,.812,c['headings'][0],16)
    for idx,key in enumerate(p['axes']):
        v=metrics[key]
        x=.058+.30*idx
        target=float(v['command'])
        value=float(v[('vx','vy','wz')[idx]])
        text(x,.749,c['axes'][idx],13)
        text(x+.099,.749,f'{value:+.5f}',20,c['accent'])
        text(x+.215,.749,c['units'][idx],12,muted)
        text(x,.705,f"指令  {target:+.3f}    /    均速绝对误差  {abs(value-target):.5f} {c['units'][idx]}",11,muted)
    text(.058,.665,c['measurement'].format(**p,valid=p['command_s']-p['exclude_s']),10,muted)
    panel([.036,.064,.51,.555])
    panel([.564,.064,.40,.555])
    agg=forces[c['aggregate']]
    text(.058,.576,c['headings'][1]+'   /   N',16)
    text(.058,.534,f"{agg['n']} 场    平均 {float(agg['mean_n']):.2f} N    最高 {float(agg['worst_n']):.2f} N",12,muted)
    ordered=[forces[k] for k in c['section_order']]
    ax=panel([.159,.177,.334,.315])
    labels=[f"{lab}  ({x['n']})" for lab,x in zip(c['sections'],ordered,strict=True)]
    t=np.arange(len(ordered))
    lo=np.asarray([float(x['mean_n']) for x in ordered])
    hi=np.asarray([float(x['worst_n']) for x in ordered])
    for y,label in enumerate(labels):
        ax.text(0,y,label,va='center',ha='right',fontproperties=font,fontsize=11,color=color)
        ax.text(lo[y]-8,y,f'{lo[y]:.1f}',ha='right',va='center',fontsize=10,color=c['accent'])
        ax.text(hi[y]+8,y,f'{hi[y]:.1f}',va='center',fontsize=10,color=c['second'])
    ax.hlines(t,lo,hi,color=c['line'],lw=3)
    ax.scatter(lo,t,c=c['accent'],s=45,zorder=2)
    ax.scatter(hi,t,c=c['second'],s=45,zorder=2)
    ax.set_xlim(0,max(hi)*1.15)
    ax.set_ylim(t[-1]+.45,-.45)
    for i,key in enumerate(('accent','second')):
        text(.058+.154*i,.14,'●  '+c['legends'][i],11,c[key])
    text(.058,.095,c['note'],9,muted)
    text(.587,.576,c['headings'][2]+'   /   N·m',16)
    text(.587,.534,loads[0]['n']+' 场常规工况，逐关节等权汇总',12,muted)
    data={v['joint']:float(v['rms_nm']) for v in loads}
    a0=np.asarray([[data[f'{leg}_{j}_joint'] for j in r['limb']+[r['wheel']]] for leg in r['legs']])
    ax=panel([.639,.159,.294,.286])
    ax.imshow(a0,cmap=LinearSegmentedColormap.from_list('load',['#F1F8F7',c['accent']]),vmin=0,aspect='auto')
    for (i,j),v in np.ndenumerate(a0):
        ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=13,
                color=c['axis'] if v>a0.max()*.67 else color)
    ax.set_xticks(range(len(c['joint'])),c['joint'],fontproperties=font,fontsize=10)
    ax.set_yticks(range(len(c['legs'])),c['legs'],fontproperties=font,fontsize=11)
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=10,colors=muted)
    text(.587,.106,'颜色越深，扭矩均方根越高。',10,muted)
    fig.savefig(a.output)
    plt.close(fig)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('config','theme','input','output'):
        cli.add_argument('--'+key,required=True,type=Path)
    chart(cli.parse_args())
