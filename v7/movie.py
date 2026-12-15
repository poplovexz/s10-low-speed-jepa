"""Overlay verified MuJoCo clips with a shared command timer and the measured means."""
import argparse
from pathlib import Path
import subprocess
from concurrent.futures import ProcessPoolExecutor
from gait import read
from render import render


def movie(a):
    settings=read(a.scene)['clip']
    view=read(a.view)['view']
    p=read(a.config)['protocol']
    h,size=settings['height'],settings['size']
    ink,bg=settings['ink'],settings['background']
    font="font='"+settings['font']+"'"
    def label(text,color,x,y,extra=''):
        return f"drawtext={font}:text='{text}':fontcolor={color}:fontsize={size}:x={x}:y={y}"+extra
    jobs=[]
    for name in settings['order']:
        for kind in ('factory','candidate'):
            jobs.append((a,kind,p['axes'].index(name)))
    with ProcessPoolExecutor(a.workers) as pool:
        clips=list(pool.map(render,jobs))
    args=['ffmpeg','-v','error','-n']
    filters=[]
    duration=p['command_s']
    for i,(path,speed) in enumerate(clips):
        args+=['-i',str(path)]
        axis=settings['order'][i//2]
        unit='rad/s' if axis=='Yaw' else 'm/s'
        version=settings['versions'][i%2]
        color=settings['colors'][i%2]
        top=f"{version}    /    {settings['labels'][i//2]}     {axis}  +{p['target']} {unit}"
        bottom=f"均速  {speed:+.5f} {unit}"
        chain=[f'drawbox=color={bg}:w=iw:h={h}:t=fill',
               f'drawbox=color={bg}:y=ih-{h}:w=iw:h={h}:t=fill',
               label(top,color,20,11),label(bottom,color,20,'h-37')]
        for state,when in [('motion','lt'),('stop','gte')]:
            chain.append(label(settings[state],ink,'w-tw-20','h-37',f":enable='{when}(t,{duration})'"))
        filters.append(f'[{i}:v]'+','.join(chain)+f'[v{i}]')
    groups=[]
    for i,_ in enumerate(settings['order']):
        filters.append(f'[v{i*2}][v{i*2+1}]hstack=inputs=2[p{i}]')
        groups.append(f'[p{i}]')
    banner=[f'pad=iw:ih+{h}:0:{h}:color={bg}',
            label(settings['header'],ink,20,10),label(settings['notice'],ink,'w-tw-20',10)]
    filters.append(''.join(groups)+f'concat=n={len(groups)}:v=1:a=0,'+','.join(banner)+'[out]')
    subprocess.run([*args,'-filter_complex',';'.join(filters),'-map','[out]','-c:v','libx264',
                    '-crf',str(view['crf']),'-threads',str(settings['threads']),
                    '-pix_fmt','yuv420p','-movflags','+faststart',str(a.video)],check=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('config','policy','view','sdk','scene','results','out','video'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--workers',type=int,required=True)
    a=cli.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    movie(a)
