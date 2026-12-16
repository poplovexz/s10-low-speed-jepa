"""Single-model replay. The renderer verifies the simulated trajectory before export."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
from gait import read
from render import render


def movie(a):
    c=read(a.scene)['clip']
    view=read(a.view)['view']
    p=read(a.config)['protocol']
    band,margin=c['height'],c['margin']
    bg,ink,accent=c['background'],c['ink'],c['accent']
    size=c['size']
    def label(text,color,x,y,extra=''):
        return (f"drawtext=font='{c['font']}':text='{text}':fontcolor={color}:"
                f"fontsize={size}:x={x}:y={y}"+extra)
    jobs=[(a,'candidate',p['axes'].index(name)) for name in c['order']]
    with ProcessPoolExecutor(a.workers) as pool:
        clips=list(pool.map(render,jobs))
    args=['ffmpeg','-v','error','-nostdin','-n']
    filters=[]
    groups=[]
    for i,(path,speed) in enumerate(clips):
        args+=['-i',str(path)]
        axis=c['order'][i]
        unit='rad/s' if axis=='Yaw' else 'm/s'
        title=f"{c['name']}      {c['labels'][i]}     {axis}   +{p['target']} {unit}"
        bottom=f"均速   {speed:+.5f} {unit}"
        y=(band-size)//2
        foot=f'h-{band-y}'
        right=f'w-tw-{margin}'
        chain=[f'drawbox=color={bg}:w=iw:h={band}:t=fill',
               f'drawbox=color={bg}:y=ih-{band}:w=iw:h={band}:t=fill',
               label(title,accent,margin,y),label(c['notice'],ink,right,y),
               label(bottom,ink,margin,foot)]
        for state,when in [('motion','lt'),('stop','gte')]:
            gate=f":enable='{when}(t,{p['command_s']})'"
            chain.append(label(c[state],accent,right,foot,gate))
        filters.append(f'[{i}:v]'+','.join(chain)+f'[v{i}]')
        groups.append(f'[v{i}]')
    filters.append(''.join(groups)+f'concat=n={len(groups)}:v=1:a=0[out]')
    subprocess.run([*args,'-filter_complex',';'.join(filters),'-map','[out]','-c:v','libx264',
                    '-crf',str(view['crf']),'-threads',str(c['threads']),
                    '-pix_fmt','yuv420p','-movflags','+faststart',str(a.video)],check=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('config','policy','view','sdk','scene','results','out','video'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--workers',type=int,required=True)
    opts=cli.parse_args()
    opts.out.mkdir(parents=True,exist_ok=False)
    movie(opts)
