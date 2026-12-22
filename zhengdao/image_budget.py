"""Bound diffusion working resolution independently of source/export dimensions."""
import math


def canvas_size(w, h, compact=False):
    if min(w, h) < 1:
        raise ValueError('Invalid image dimensions')
    side, area_side, minimum = (1024, 768, 384) if compact else (1344, 1024, 640)
    scale = min(side/max(w, h), area_side/math.sqrt(w*h))
    nw, nh = max(1, round(w*scale)), max(1, round(h*scale))
    pw, ph = (max(minimum, math.ceil(n/64)*64) for n in (nw, nh))
    return nw, nh, pw, ph, scale


def compact_for(resources, policy):
    return policy == 'sequential' or resources.free_ram < 12
