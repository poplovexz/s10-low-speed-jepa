"""Localize the existing text bands of the paired MuJoCo recording, preserving all frames."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tomllib


def load(path):
    return tomllib.loads(path.read_text())


def probe(path):
    proc = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,duration,nb_frames", "-of", "json", str(path)])
    return json.loads(proc)["streams"][0]


def label(font, text, size, color, x, y, start, end):
    return (f"drawtext=font='{font}':text='{text}':fontsize={size}:fontcolor={color}"
            f":x={x}:y={y}:enable='gte(t,{start})*lt(t,{end})'")


def run(args):
    config, style = load(args.config), load(args.media)
    p, video, d = config["protocol"], style["video"], style["display"]
    axes = p["axes"]
    duration = p["command_s"] + p["stop_s"]
    source = args.results / video["source"]
    info = probe(source)
    if float(info["duration"]) != duration * len(axes):
        raise ValueError("Unexpected duration")
    w = int(info["width"]) // len(video["metrics"])
    top, bottom = video["header_px"], video["footer_px"]
    bg, inset = video["background"], video["inset_px"]
    filters = [f"drawbox=x=0:y=0:w=iw:h={top}:color={bg}:t=fill",
               f"drawbox=x=0:y=ih-{bottom}:w=iw:h={bottom}:color={bg}:t=fill"]
    for col, folder in enumerate(video["metrics"]):
        with (args.results / folder / "metrics.csv").open() as f:
            rows = {r["axis"]: r for r in csv.DictReader(f)}
        x = col * w + inset
        right = f"{(col + 1)*w - inset}-tw"
        color, name = video["colors"][col], d["names"][col]
        for i, axis in enumerate(axes):
            start = i * duration
            stop, end = start + p["command_s"], start + duration
            unit, action = d["speed_units"][i], d["labels"][i]
            value = float(rows[axis][config["study"]["labels"][i]])
            head = f"S10    /    {name}     {action}    +{p['target']} {unit}"
            foot = f"指令末 {p['command_s']-p['exclude_s']:g} 秒均速    {value:+.6f} {unit}"
            top_y, bottom_y = f"({top}-th)/2", f"h-({bottom}+th)/2"
            filters.append(label(d["font"],head,video["heading_px"],color,x,top_y,start,end))
            filters.append(label(d["font"],"仿真",video["body_px"],color,right,top_y,start,end))
            filters.append(label(d["font"],foot,video["body_px"],"white",x,bottom_y,start,end))
            for text, a, b in [("指令中",start,stop),("已清零",stop,end)]:
                filters.append(label(d["font"],text,video["body_px"],color,right,bottom_y,a,b))
    ffmpeg = ["ffmpeg","-nostdin","-loglevel","error","-y"]
    movie = args.out / video["movie"]
    subprocess.run([*ffmpeg,"-i",str(source),"-vf",",".join(filters),"-c:v","libx264",
                    "-crf",str(video["crf"]),"-pix_fmt","yuv420p","-movflags","+faststart",
                    "-an",str(movie)],check=True)
    if probe(movie) != info:
        raise ValueError("Frame count, duration or dimensions changed")
    axis = axes.index(style["review"]["axis"])
    palette = (f"fps={video['gif_fps']},scale={video['gif_width']}:-2:flags=lanczos,"
               "split[a][b];[a]palettegen=stats_mode=diff[p];"
               "[b][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle")
    subprocess.run([*ffmpeg,"-ss",str(axis*duration),"-t",str(duration),"-i",str(movie),
                    "-filter_complex",palette,"-loop","0",str(args.out/video["teaser"])],check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config","media","results","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(parser.parse_args())
