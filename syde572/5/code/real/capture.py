"""Run an unmodified simple_rl example script headlessly and save what it would show.

usage: python capture.py <example.py> <out.png> [example args...]

- pygame runs on SDL's dummy video driver; every display.flip() saves the frame to
  <out.png> and posts ESC, which is how the demo's window advances or closes.
- time.clock (removed in Python 3.8, still used by run_experiments) is aliased to perf_counter.
- the cumulative-reward plot the library saves as PDF is also saved as <out.png>, and
  os.system (which the library uses only to `open` that PDF) is disabled.
"""
import os
import runpy
import sys
import time

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import pygame
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot

script, out, args = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3:]
time.clock = time.perf_counter
os.system = lambda cmd: 0

_flip = pygame.display.flip


def flip():
    _flip()
    pygame.image.save(pygame.display.get_surface(), out)
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0, unicode="", scancode=0))


pygame.display.flip = flip

_savefig = pyplot.savefig


def savefig(fname, *a, **kw):
    _savefig(fname, *a, **kw)
    _savefig(out, format="png", dpi=160, bbox_inches="tight")


pyplot.savefig = savefig

sys.argv = [script] + args
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit:
    pass
