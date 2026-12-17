"""Measure single-axis low transfers retaining medium-gait phase and wheel feedback."""
import json
from pathlib import Path
from v6.export import params
from v7.gait import build
from gait import read
from accept.branch import Parts

def make(spec,options):
    motion=read(Path(read(Path(spec['recipe']))['motion']))
    part=Parts(motion['paths'])
    travel=motion['travel']
    settings=json.loads(Path(travel['gait']).read_text())
    design,gait=params(part.spec,settings|options)
    for name in ('tracking','turn_tracking'):design.pop(name)
    design['tilt_guard_deg']=travel['inclination']
    return build(part.base,part.cfg,design,gait,standalone=True)
