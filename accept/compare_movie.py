"""Synchronized factory / candidate frames from independently checked trajectories."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
from gait import read
from sim import digest
from render import render


def render_stock(a,clip):
    p=read(a.config)['protocol']
    a.results=Path(clip['paired']['factory_results']).parent
    jobs=[(a,'factory',p['axes'].index(axis)) for axis in clip['clip']['order']]
    with ProcessPoolExecutor(a.workers) as pool:
        for path,speed in pool.map(render,jobs):
            print(path,speed,flush=True)


def combine(a,clip):
    cfg=read(a.config)
    p=cfg['protocol']
    paired=clip['paired']
    style=clip['clip']
    view=read(a.view)['view']
    if digest(a.policy)!=json.loads((a.results/'screen.json').read_text())['sha']:
        raise ValueError('Candidate not in results')
    frames=[a.out,a.frames]
    roots=[Path(paired['factory_results']),a.results/'nominal']
    sources=[('factory',paired['stock_name'],paired['factory_color']),
             ('candidate',paired['candidate_name'],style['accent'])]
    records=[]
    for root in roots:
        with (root/'metrics.csv').open() as f:
            records.append({row['axis']:row for row in csv.DictReader(f)})
    ff=['ffmpeg','-v','error','-nostdin','-n']
    bar=style['height']
    size=style['size']
    x=style['margin']
    y=(bar-size)//2
    foot=f'h-{bar-y}'
    bg=style['background']
    ink=style['ink']
    def label(value,color,left,top,when=''):
        return (f"drawtext=font='{style['font']}':text='{value}':fontsize={size}:"
                f"fontcolor={color}:x={left}:y={top}"+when)
    filters=[]
    segments=[]
    inputs=0
    for j,axis in enumerate(style['order']):
        k=cfg['study']['labels'][p['axes'].index(axis)]
        dim='rad/s' if axis=='Yaw' else 'm/s'
        panes=[]
        for i,(kind,name,color) in enumerate(sources):
            ff+=['-i',str(frames[i]/f'{axis}-{kind}.mp4')]
            row=records[i][axis]
            if float(row['command'])!=p['target'] or float(row['mu'])!=p['nominal_mu']:
                raise ValueError('Command or surface mismatch')
            speed=float(row[k])
            caption=f"{name}     {style['labels'][j]}    +{p['target']} {dim}"
            chain=[f'drawbox=color={bg}:w=iw:h={bar}:t=fill',
                   f'drawbox=color={bg}:y=ih-{bar}:w=iw:h={bar}:t=fill',
                   label(caption,color,x,y),label(style['notice'],ink,f'w-tw-{x}',y),
                   label(f"末段均速    {speed:+.5f} {dim}",ink,x,foot)]
            for phase,op in [('motion','lt'),('stop','gte')]:
                condition=f":enable='{op}(t,{p['command_s']})'"
                chain.append(label(style[phase],color,f'w-tw-{x}',foot,condition))
            pane=f'[p{inputs}]'
            filters.append(f'[{inputs}:v]'+','.join(chain)+pane)
            panes.append(pane)
            inputs+=1
        segments.append(f'[c{j}]')
        filters.append(''.join(panes)+f'hstack=inputs={len(panes)}'+segments[-1])
    filters.append(''.join(segments)+f'concat=n={len(segments)}:v=1:a=0[out]')
    subprocess.run(ff+['-filter_complex',';'.join(filters),'-map','[out]','-c:v','libx264',
            '-crf',str(view['crf']),'-threads',str(style['threads']),'-pix_fmt','yuv420p',
            '-movflags','+faststart',str(a.video)],check=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for arg in ['policy','config','view','sdk','scene','out','frames','results','video']:
        cli.add_argument('--'+arg,type=Path,required=True)
    cli.add_argument('--workers',type=int,required=True)
    cli.add_argument('--mode',choices=['factory','join','both'],default='both')
    a=cli.parse_args()
    clip=read(a.scene)
    if a.mode!='join':
        a.out.mkdir(parents=True)
        render_stock(a,clip)
    if a.mode!='factory':
        combine(a,clip)
