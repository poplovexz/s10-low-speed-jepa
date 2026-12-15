"""Cross-entropy search with paired ground conditions and explicit objective scales."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from explore import init, evaluate
from gait import read


def score(row, spec):
    errors = dict.fromkeys(spec["loss"], 0.)
    errors["Y_vy"] = spec["study"]["target"] * row["sign"]
    return sum(abs(row[k] - errors[k]) / scale for k, scale in spec["loss"].items())


def run(args, pool, stream):
    spec = read(args.study)
    settings = spec["study"]
    rng = np.random.default_rng(settings["seed"])
    names = list(spec["bounds"])
    low, high = np.array(list(spec["bounds"].values())).T
    size = settings["size"]
    points = rng.uniform(low, high, (size, len(names)))
    writer = None
    for gen in range(settings["rounds"]):
        jobs = ((i, dict(zip(names, point)), mu, 1)
                for i, point in enumerate(points) for mu in settings["mu"])
        groups = [[] for _ in points]
        for row in pool.map(evaluate, jobs):
            groups[row["id"]].append(row)
        totals = []
        for group in groups:
            loss = [score(row, spec) for row in group]
            total = np.mean(loss) + settings["risk"] * np.ptp(loss)
            totals.append(total)
            for row in group:
                record = dict(gen=gen, score=total, **row)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
        stream.flush()
        rank = np.argsort(totals)
        best = groups[rank[0]]
        print(gen, min(totals), [[round(r[k], 5) for k in
              ("Y_vy","Y_max_abs_yaw","Y_slip","Y_vy_sd")] for r in best], flush=True)
        elites = points[rank[:settings["keep"]]]
        center = elites.mean(0)
        amplitude = np.minimum(elites.std(0)*settings["scale"],
                               (high-low)*settings["shrink"]**gen)
        amplitude = np.maximum(amplitude,(high-low)*settings["floor"])
        points = rng.normal(center, amplitude, points.shape).clip(low, high)
        points[0] = elites[0]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("config","study","gait","root","out"):
        cli.add_argument("--"+field, type=Path, required=True)
    cli.add_argument("--workers", type=int, required=True)
    a = cli.parse_args()
    with ProcessPoolExecutor(a.workers, initializer=init,
                             initargs=(a.config,a.gait,a.root,None)) as pool:
        with a.out.open("x",newline="") as out:
            run(a, pool, out)
