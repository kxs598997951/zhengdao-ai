"""Deterministic microbatch windows; never drop a partial final window."""
from itertools import islice


def windows(indices, size):
    if type(size) is not int or not 1 <= size <= 64:
        raise ValueError('Invalid accumulation size')
    it = iter(indices)
    while True:
        group = tuple(islice(it, size))
        if not group:
            return
        yield group


def updates(samples, size):
    if type(size) is not int or not 1 <= size <= 64 or samples < 1:
        raise ValueError('Invalid accumulation schedule')
    return (samples + size - 1) // size
