"""Physical floor contract shared by collection and Newton presentation."""
import numpy as np
import json
from pathlib import Path

HAND_FLOOR_HEIGHT_M = -.30
HAND_FLOOR = dict(version='physical_hand_floor_v1', height_m=HAND_FLOOR_HEIGHT_M,
                  friction=.3, normal_resistance=1e8, enabled=True)


def recorded_floor_height(directory):
    """Keep legacy recordings at their original display height; never hide an old crossing."""
    directory=Path(directory)
    for path in (directory/'episode/episode.json',directory/'report.json'):
        if path.exists():
            meta=json.loads(path.read_text())
            assist=meta.get('grasp_assist') or meta.get('effective_grasp_assist') or {}
            floor=assist.get('hand_floor')
            if floor:
                if floor!=HAND_FLOOR:raise ValueError('Unknown recorded physical floor')
                return floor['height_m']
    for path in (directory/'physics/run_config.json',directory/'run_config.json',
                 directory.parent/'run_config.json'):
        if path.exists() and json.loads(path.read_text()).get('args',{}).get('hand_floor'):
            return HAND_FLOOR_HEIGHT_M
    return -.12


def minimum_hand_heights(transforms, vertices):
    """Actual mesh bounds, including fingers; wrist height alone is insufficient."""
    result={}
    for hi,(side,bodies) in enumerate(vertices.items()):
        lowest=np.inf
        for bi,points in enumerate(bodies):
            if len(points):
                pose=transforms[hi,bi]
                lowest=min(lowest,float((points@pose[1,:3]+pose[1,3]).min()))
        if not np.isfinite(lowest):raise ValueError('Missing or nonfinite hand surface geometry')
        result[side]=lowest
    return result
