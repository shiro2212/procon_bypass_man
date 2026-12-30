"""Scope the extra CPU optimizations to one recording trial or step."""
from contextlib import contextmanager

from camera import parallel_motion


@contextmanager
def accelerated():
    token = parallel_motion.set(True)
    try:
        yield
    finally:
        parallel_motion.reset(token)
