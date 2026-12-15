"""Draw publication charts only from the recorded measurements."""
import argparse
import csv
import tomllib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager


def rows(folder,filename):
    with (folder/filename).open(newline='') as f:
        return list(csv.DictReader(f))


def setup(a):
    global style,chart,models,ink,sub,bg,colors,bench,atlas,review,counts
    cfg=tomllib.loads(a.style.read_text())
    settings=tomllib.loads(a.rules.read_text())
    style=cfg['style']
    chart=cfg['plots']
    models=chart['models']
    review,counts=settings['review'],settings['counts']
    ink,sub,bg,colors=(style[k] for k in ('ink','sub','bg','colors'))
    if style['font'] not in {f.name for f in fontManager.ttflist}:
        raise RuntimeError('Install the configured CJK font')
    plt.rcParams.update({'font.family':style['font'],'font.size':13,'axes.unicode_minus':False})
    folder=a.folder/'comparison'
    bench={(r['policy'],r['section']):r for r in rows(folder,'bench-summary.csv')}
    atlas={r['policy']:r for r in rows(folder,'atlas-summary.csv')}


def canvas(title,subtitle):
    f=plt.figure(figsize=(14,8.7),facecolor=bg)
    f.text(.046,.923,title,fontsize=26,color=ink,weight='bold')
    f.text(.047,.868,subtitle,fontsize=14,color=sub)
    return f


def draw(a):
    n=counts[review['section']]
    f=canvas('山猫 S10    /    横移与越障仿真对照',
             f'MuJoCo 仿真    ·    前五项为相同 {n} 组随机扰动的场均值，越小越好    ·    最后一项为 {counts["atlas"]} 场地形完成数')
    for j,key in enumerate(chart['fields']):
        x=.044+.315*(j%3)
        y=.515-.348*(j//3)
        ax=f.add_axes((x,y,.283,.292),facecolor='white')
        for edge in ax.spines.values():
            edge.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(.045,.84,chart['names'][j],transform=ax.transAxes,color=ink,fontsize=16,weight='bold')
        ax.text(.95,.84,chart['units'][j],ha='right',transform=ax.transAxes,color=sub)
        vals=[]
        for model in models:
            rec=atlas[model] if key=='finished' else bench[model,review['section']]
            vals.append(float(rec[key])*chart['scale'][j])
        div=counts['atlas'] if key=='finished' else max(vals)
        ax.set(xlim=(0,1),ylim=(0,1))
        for i,(name,color,v) in enumerate(zip(chart['labels'],colors,vals,strict=True)):
            height=.65-i*.232
            ax.text(.046,height,name,color=color,va='center',weight='bold' if not i else 'normal')
            ax.barh(height,.46* v/div,left=.29,height=.086,color=color)
            ax.text(.95,height,format(v,f'.{chart["precision"][j]}f'),color=ink,ha='right',va='center')
    f.text(.047,.099,'承载侧滑取各场累计侧滑最大的轮。接地力取单轮法向力峰值。各图独立刻度，地形按同一套高度场重跑。',fontsize=12.5,color=sub)
    f.text(.047,.052,'同一策略完成所有测试。结果仅描述仿真，实机跟踪、步态观感与关节温升待验证。',fontsize=12.5,color=sub)
    f.savefig(a.out/'comparison.png',dpi=style['dpi'])
    plt.close(f)


def tradeoff(a):
    left,other=models[:2]
    sections=chart['sections']
    agg=review['aggregate']
    name=chart['labels'][1]
    f=canvas('接地力    /    总体与分项',
             f'共 {counts["bench"]} 场    ·    每场取负载最大的单轮瞬时法向力，再在组内求平均    ·    单位 N，越小越好')
    ax=f.add_axes((.18,.213,.55,.57),facecolor=bg)
    ax.spines[:].set_visible(False)
    labels=[]
    y=np.arange(len(sections))
    for k,label in zip(sections,chart['section_labels'],strict=True):
        labels.append(f'{label}  ({bench[left,k]["n"]})')
    for i,model in enumerate((left,other)):
        values=[float(bench[model,k]['force_n']) for k in sections]
        ax.barh(y+(i-.5)*.32,values,.28,color=colors[i],label=chart['labels'][i])
        for j,v in enumerate(values):
            ax.text(v+3,y[j]+(i-.5)*.32,f'{v:.1f}',va='center',color=colors[i],fontsize=11)
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.set_xlim(0,ax.get_xlim()[1]*1.13)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=9,colors=ink)
    ax.grid(axis='x',color=style['grid'])
    ax.legend(loc='lower left',frameon=False,ncol=2,bbox_to_anchor=(-.02,1.0))
    for j,(key,header) in enumerate([('force_n','全体平均'),('worst_n','单场最高')]):
        y0=.737-j*.30
        f.text(.769,y0,header,color=ink,fontsize=16,weight='bold')
        for i,m in enumerate([left,other]):
            f.text(.77,y0-.075*(i+1),chart['labels'][i],color=colors[i])
            f.text(.957,y0-.075*(i+1),f'{float(bench[m,agg][key]):.2f}',ha='right',color=colors[i],fontsize=17)
    f.text(.046,.089,f'括号里为各组场数。总平均按场计权。请单独关注平地、偏载和急减速与{name}的差距。',color=sub)
    f.text(.046,.043,'接地力来自仿真接触模型。实机冲击、拖轮和关节温度仍需同机对照。',color=sub,fontsize=12)
    f.savefig(a.out/'contact.png',dpi=style['dpi'])
    plt.close(f)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('style','rules','folder','out'):
        parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args()
    setup(args)
    args.out.mkdir(parents=True,exist_ok=True)
    draw(args)
    tradeoff(args)
