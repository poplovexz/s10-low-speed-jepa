"""Publication plots from measured samples, no synthetic or smoothed traces."""
import argparse
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np
from v6.assess import read


def plot(a):
    prefs=json.loads(a.theme.read_text())
    plt.rcParams.update({'font.family':prefs['font'],'font.size':12,'axes.unicode_minus':False})
    if not any(f.name==prefs['font'] for f in fontManager.ttflist):
        raise RuntimeError('Install the configured CJK font')
    folder=a.folder
    nominal=read(folder/'nominal-summary.csv')[1:]
    cfg=json.loads((folder/'nominal/manifest.json').read_text())['config']
    dt,p=cfg['runner']['policy_dt'],cfg['protocol']
    fig,axes=plt.subplots(2,2,figsize=(15,9),facecolor=prefs['bg'])
    fig.subplots_adjust(left=.08,right=.965,top=.82,bottom=.125,hspace=.55,wspace=.20)
    fig.text(.055,.932,'S10   /   低速横移对照',fontsize=25,color=prefs['ink'],weight='bold')
    fig.text(.056,.88,f"MuJoCo 仿真     ·     指令 +{p['target']} m/s     ·     前 {p['command_s']:g} 秒横移，随后停止     ·     实机表现与温升待验证",
             color=prefs['sub'],fontsize=14)
    for idx,(root,record,color) in enumerate(zip([a.prior,folder/'nominal'],nominal,prefs['colors'],strict=True)):
        version=record['version']
        metrics=next(r for r in read(root/'metrics.csv') if r['axis']=='Y')
        data=np.load(root/(metrics['id']+'.npz'))
        t=np.arange(len(data['motion']))*dt
        fig.text(.763+idx*.105,.922,'●  '+version,fontsize=17,color=color,weight='bold')
        axes[0,0].plot(t,data['motion'][:,1]*1000,lw=1.25,color=color)
        n=len(p['axes'])
        roll=np.degrees(np.arctan2(-data['obs'][:,n+1],-data['obs'][:,2*n-1]))
        axes[1,0].plot(t,roll,color=color,lw=1.35)
        wheel_rows=[r for r in read(folder/'contact.csv') if r['policy']==version and
                    float(r['command'])==p['target'] and float(r['mu'])==p['nominal_mu']]
        slip=[float(r['lateral_travel_m'])*1000 for r in wheel_rows]
        bars=axes[0,1].bar(np.arange(len(slip))+(idx-.5)*.36,slip,color=color,width=.33)
        axes[0,1].bar_label(bars,fmt='%.1f',padding=3,fontsize=11,color=color)
        raw=[r for r in read(folder/'paired.csv') if r['kind']=='brake_holdout' and
             r['sha']==json.loads((root/'manifest.json').read_text())['policy_sha256']]
        yaw=sorted(np.degrees(float(r['peak'])) for r in raw)
        axes[1,1].plot(np.arange(1,len(yaw)+1),yaw,color=color,marker='o',ms=4,lw=1.8)
        axes[1,1].annotate(f'{yaw[-1]:.2f}°',(len(yaw),yaw[-1]),xytext=(5,0),
                             textcoords='offset points',color=color,fontsize=12,va='center')
    axes[0,1].set_xticks(np.arange(len(wheel_rows)),[prefs['legs'][r['leg']] for r in wheel_rows])
    axes[0,1].set_ylim(0,axes[0,1].get_ylim()[1]*1.13)
    axes[1,1].set_xlim(0,len(yaw)*1.16)
    axes[1,1].set_ylim(0,axes[1,1].get_ylim()[1]*1.08)
    axes[0,0].axhline(p['target']*1000,ls='--',lw=1.1,color=prefs['sub'],zorder=0)
    for ax in axes[:,0]:
        ax.axvspan(p['command_s'],t[-1],color=prefs['bg'],zorder=0)
        ax.set_xlim(0,t[-1])
    for ax,caption,xunit in zip(axes.ravel(),prefs['captions'],prefs['xunits'],strict=True):
        ax.set_title(caption,loc='left',fontsize=15,color=prefs['ink'],pad=10)
        ax.set_xlabel(xunit,color=prefs['sub'])
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=prefs['grid'])
        ax.tick_params(colors=prefs['sub'],length=0,pad=6)
        for line in ax.spines.values():
            line.set_visible(False)
    fig.text(.055,.028,'承载侧滑按各轮法向力达筛选阈值时的绝对横向速度积分计算。右下图将两个版本分别排序，相同序号可能对应不同工况。',
             fontsize=11,color=prefs['sub'])
    fig.savefig(a.out,dpi=prefs['dpi'])
    plt.close(fig)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('theme','folder','prior','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    plot(cli.parse_args())
