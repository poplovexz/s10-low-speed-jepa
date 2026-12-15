"""Render matched physical states. Repeat frames in the slow replay, without interpolation."""
import argparse
import csv
from pathlib import Path
import subprocess
from concurrent.futures import ProcessPoolExecutor
from gait import read
from render import render


def main(a):
    scene=read(a.scene)['scene']
    cfg=read(a.config)['protocol']
    axis=cfg['axes'].index(scene['axis'])
    view=read(a.view)['view']
    jobs=[]
    for kind,version in zip(('original','candidate'),scene['versions'],strict=True):
        output=a.work/version
        output.mkdir(exist_ok=False,parents=True)
        options=argparse.Namespace(sdk=a.sdk,config=a.config,view=a.view,out=output,
                policy=Path(scene[kind]),results=Path(scene[kind+'_data']))
        jobs.append((options,'candidate',axis))
    with ProcessPoolExecutor(len(jobs)) as pool:
        paths=list(pool.map(render,jobs))
    with (Path(scene['candidate_data'])/'contact.csv').open() as f:
        rows=list(csv.DictReader(f))
    args=['ffmpeg','-v','error','-n']
    graph=[]
    bg=scene['background']
    font="font='"+view['font']+"'"
    for i,((file,speed),label,color) in enumerate(zip(paths,scene['versions'],scene['colors'],strict=True)):
        args+=['-i',str(file)]
        slide=1000*max(float(r['lateral_travel_m']) for r in rows if r['policy']==label and
                       float(r['command'])==cfg['target'] and float(r['mu'])==cfg['nominal_mu'])
        title=f"{label}    /    {scene['axis']} +{cfg['target']} m/s      |      {cfg['command_s']:g} s max lateral slip   {slide:.1f} mm"
        graph.append(f"[{i}:v]drawbox=w=iw:h={scene['title_h']}:color={bg}:t=fill,"
                     f"drawtext={font}:text='{title}':fontsize={scene['size']}:fontcolor={color}:x=18:y=12[p{i}]")
    graph.append('[p0][p1]hstack=inputs=2,split=2[full][part]')
    header=f"pad=iw:ih+{scene['title_h']}:0:{scene['title_h']}:color={bg},drawtext={font}:fontcolor=white:fontsize={scene['size']}:x=(w-tw)/2:y=12"
    graph.append(f"[full]{header}:text='S10    /    MuJoCo simulation    /    Real time'[live]")
    graph.append(f"[part]trim=duration={scene['replay_s']},setpts={scene['slowdown']}*(PTS-STARTPTS),"
                 f"fps={view['fps']},{header}:text='Start replay    /    {1/scene['slowdown']:g}x speed    /    MuJoCo'[slow]")
    graph.append('[live][slow]concat=n=2:v=1:a=0[out]')
    subprocess.run([*args,'-filter_complex',';'.join(graph),'-map','[out]','-c:v','libx264',
                    '-crf',str(view['crf']),'-pix_fmt','yuv420p','-movflags','+faststart',str(a.out)],check=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ('sdk','config','view','scene','work','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    main(cli.parse_args())
