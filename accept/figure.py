"""A Chinese briefing chart drawn from one exact controller file and its trial logs."""
import argparse,csv,hashlib,json
from pathlib import Path
import tomllib
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def render(folder,config,dest):
    root=folder/'results'
    sha=hashlib.sha256((folder/'policy.onnx').read_bytes()).hexdigest()
    screen=json.loads((root/'screen.json').read_text())
    data=json.loads((root/'scenarios.json').read_text())
    if sha!=screen['sha'] or sha!=data['sha']:
        raise ValueError('Logs and weights differ')
    nominal=list(csv.DictReader((root/'nominal'/'metrics.csv').open()))
    sdk=list(csv.DictReader((root/'sdk-nominal.csv').open()))
    if set(r['sha'] for r in sdk)!={sha}:
        raise ValueError('Wrong SDK reference')
    cfg=tomllib.loads(config.read_text())
    with (root/'joint-detail.csv').open() as f:
        pairs=list(csv.DictReader(f))
    names=cfg['protocol']['axes']
    speed=cfg['protocol']['target']
    fields={'X':('前进','vx','m/s'),'Y':('横移','vy','m/s'),'Yaw':('转向','wz','rad/s')}
    case={x['axis']:x for x in nominal}
    ratios=[]
    for i,key in enumerate(names):
        cmd=np.eye(len(names))[i]*speed
        test,=[r for r in data['records'] if r['group']=='low_speed' and np.array_equal(cmd,r['cmd'])]
        selected=[r for r in pairs if r['case']==test['name']]
        joints=[r['joint'].replace('_joint','').replace('_',' ') for r in selected]
        ratios.append([float(r['rms'])/float(r['base_rms']) for r in selected])
    colors=LinearSegmentedColormap.from_list('load',['#edf8f4','#99dfcf','#137363'])
    ink,sub,green,bg='#152d42','#445d73','#006457','#f5f8fa'
    plt.rcParams.update({'font.family':'Noto Sans CJK SC','axes.unicode_minus':False})
    fig=plt.figure(figsize=(15,8.7),facecolor=bg)
    def word(x,y,value,sz=13,color=ink,weight='normal',**kwargs):
        fig.text(x,y,value,color=color,fontsize=sz,fontweight=weight,va='center',**kwargs)
    word(.05,.933,'山猫 S10   /   低速控制仿真复核',25,weight='bold')
    word(.95,.933,'MuJoCo 仿真    ·    未经实机验收',15,green,'bold',ha='right')
    word(.05,.858,'三个单轴分别发令，其余两个指令为零。两种测试的起步过程与统计时段不同。',14,sub)
    for j,name in enumerate(names):
        label,k,unit=fields[name]
        x=.05+j*.31
        measured=screen['axes'][name]['actual']
        delta=(measured/speed-1)*100
        word(x,.765,f'{label}  {name}    /    指令 +{speed:.2f} {unit}',14,weight='bold')
        word(x,.690,f'{measured:.5f} {unit}',23,green,'bold')
        word(x,.626,f'发令 10 秒，末 8 秒均速偏差 {delta:+.2f}%',12,sub)
        word(x,.575,f'视频中发令 6 秒，末 5 秒均速 {float(case[name][k]):.5f} {unit}',12,sub)
    word(.05,.482,'关节扭矩均方根占同场原厂的比例',17,weight='bold')
    word(.95,.482,'百分比越低，仿真扭矩负载越小',12,sub,ha='right')
    ax=fig.add_axes([.095,.259,.85,.156])
    a=np.array(ratios)
    ax.imshow(a,aspect='auto',vmin=0,vmax=1,cmap=colors)
    ax.set_xticks(range(len(joints)),joints,rotation=24,ha='right',fontsize=10)
    ax.set_yticks(range(len(names)),[fields[n][0] for n in names],fontsize=12)
    for (j,i),value in np.ndenumerate(a):
        ax.text(i,j,f'{100*value:.1f}%',va='center',ha='center',color=ink if value<.7 else 'white',fontsize=10)
    ax.tick_params(length=0,pad=9,colors=ink)
    for key in ax.spines:
        ax.spines[key].set_visible(False)
    word(.05,.125,f'表内仅含三项正向指令。全部 {screen["profiles"]} 场共 {screen["comparisons"]} 项逐关节对照，其中 {screen["over"]} 项的均方根或扭矩平方积分高于原厂。',13,ink)
    word(.05,.068,'仿真负载不能替代实测温度。尚需同机测量关节温升、越障和步态。',13,sub)
    word(.95,.068,'SHA-256   '+sha[:16],11,sub,ha='right')
    fig.savefig(dest,dpi=140)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('folder','config','dest'):
        p.add_argument('--'+key,required=True,type=Path)
    args=p.parse_args()
    render(**vars(args))
