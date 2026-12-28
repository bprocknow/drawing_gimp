"""Run from the project root with python -m tests.benchmark_picker."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter

import numpy as np

from paintlist.analysis import load_image
from paintlist.mapping import prepare
from paintlist.recipe import RecipeFitter
from paintlist.render import Frames
from paintlist.sampling import sample


def benchmark():
    image = load_image("chicago_monet/image_v1.png")
    with TemporaryDirectory() as folder:
        for label in ("cold", "warm"):
            start = perf_counter()
            index, usage = prepare(image, Path(folder))
            print(f"{label} analysis {(perf_counter() - start) * 1000:.1f} ms")
    fitter = RecipeFitter(usage)
    positions = np.random.default_rng(45).choice(image.width * image.height, 60)
    targets = [sample(image, int(i % image.width), int(i // image.width), 1)[0] for i in positions]
    timings = []
    errors = []
    for rgb in targets:
        if rgb is not None:
            start = perf_counter()
            recipe = fitter.fit(rgb)
            timings.append((perf_counter() - start) * 1000)
            errors.append(recipe.difference)
    print(f"{len(errors)} fits, mean {np.mean(timings):.2f} ms, "
          f"p95 {np.percentile(timings, 95):.2f} ms, mean ΔE00 {np.mean(errors):.4f}")
    start = perf_counter()
    distances = index.distances((125, 113, 91), Event())
    print(f"color distances {(perf_counter() - start) * 1000:.1f} ms")
    start = perf_counter()
    mask, count = index.mask(distances, 2)
    print(f"threshold {(perf_counter() - start) * 1000:.1f} ms, {count} matches")
    frames = Frames(image)
    for zoom in (1, 2, 4, 8, 1):
        start = perf_counter()
        frames.render((0, 0, image.width // zoom, image.height // zoom), (80, 60), mask)
        print(f"{zoom}× preview {(perf_counter() - start) * 1000:.1f} ms before terminal output")


if __name__ == "__main__":
    benchmark()
