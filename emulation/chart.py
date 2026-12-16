"""Plot paired cross-architecture diagnostic results with correct units."""
from pathlib import Path
import argparse
import csv
import tomllib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter


def load(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def read(path):
    return tomllib.loads(Path(path).read_text())


def figure(plan, folder, destination):
    style=plan['chart']
    arch=style['platform']
    cfg=read(plan['config'])
    risk=read(plan['risk'])
    lim=read(risk['limits'])['verification']
    dt=cfg['runner']['policy_dt']
    low=lim['ratio'][0]*cfg['protocol']['target']
    colors=style['colors']
    ink,muted='#102E43','#4A6270'
    plt.rcParams.update({'font.family':style['font'],'font.size':12,'text.color':ink,
                         'axes.labelcolor':muted,'axes.spines.top':False,'axes.spines.left':False,
                         'axes.spines.right':False,'axes.edgecolor':'#C9D8DC','axes.titlepad':16,
                         'xtick.color':muted,'ytick.color':muted,'axes.unicode_minus':False})
    fig,(l,r)=plt.subplots(1,2,figsize=(13,6.4),gridspec_kw={'width_ratios':[1,1.06]})
    fig.subplots_adjust(left=.078,bottom=.25,right=.97,top=.725,wspace=.48)
    fig.text(.031,.91,'山猫 S10   |   感知延迟与起步负载',fontsize=23,weight='bold')
    fig.text(.032,.843,'MuJoCo 闭环仿真  /  厂商 ARM64 推理库（QEMU）  /  每次只下发一条正向指令',fontsize=13,color=muted)
    latency=[row for row in load(folder/'latency.csv') if row['platform']==arch and row['axis']==plan['side_axis']]
    surfaces=sorted({(row['series'],row['id']) for row in latency})
    for idx,(series,k) in enumerate(surfaces):
        obs=sorted((float(x['delay_ms']),float(x['speed'])) for x in latency if x['series']==series and x['id']==k)
        l.plot(*zip(*obs),color=colors[idx],marker='o',ms=7,lw=2.2,label=f'工况 {k}')
    l.set_title('偏载横移均速（m/s）',fontsize=15,weight='bold',loc='left')
    l.axhline(low,color='#BA552F',ls='--',lw=1.5)
    l.text(.012,low,'内部筛选下限 '+format(low,'.3f'),transform=l.get_yaxis_transform(),va='bottom',color='#AA4422')
    l.set_xticks([t*dt*1000 for t in risk['extended']['delay']])
    l.set_xlabel('感知延迟（ms）',labelpad=6)
    l.margins(y=.16)
    l.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    l.yaxis.set_major_locator(MaxNLocator(6))
    l.grid(axis='y',color='#E6EEF2')
    l.legend(loc='upper right',frameon=False,fontsize=10)
    data=[x for x in load(folder/'joints.csv') if x['platform']==arch and x['series'] in style['titles']]
    joints=sorted({(x['axis'],x['joint']) for x in data if int(x['higher'])})
    for idx,(series,title) in enumerate(style['titles'].items()):
        values={(x['axis'],x['joint']):float(x['difference']) for x in data if x['series']==series}
        r.barh([i+(idx-1)*.23 for i in range(len(joints))],[values[p] for p in joints],
               color=colors[idx],height=.197,label=title)
    r.invert_yaxis()
    r.set_yticks(range(len(joints)),[style['axes'][a]+' · '+style['joints'][j] for a,j in joints])
    r.tick_params(axis='y',length=0,labelsize=11)
    r.axvline(0,color=muted,lw=1)
    r.grid(axis='x',color='#E6EEF2')
    for ax in (l,r):
        ax.set_axisbelow(True)
    r.set_title('三个初始高度下的关节扭矩差（N·m）',fontsize=15,weight='bold',loc='left')
    r.legend(loc='center right',frameon=False,fontsize=10,bbox_to_anchor=(1.04,.49))
    r.set_xlabel('扭矩均方根差值（候选减原厂）',labelpad=6)
    fig.text(.031,.083,'左图选取此前未过内部速度筛选的三个偏载工况。右图仅列出至少一次高于原厂的关节与指令组合。',fontsize=11,color=muted)
    fig.text(.031,.039,'扭矩差值为正表示该关节在发令期间负载较高。实机温升仍需同机、同工况测量。',fontsize=11,color=muted)
    fig.savefig(destination,dpi=160)
    plt.close(fig)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ['study','folder','out']:
        cli.add_argument('--'+name,type=Path,required=True)
    a=cli.parse_args()
    figure(read(a.study),a.folder,a.out)
