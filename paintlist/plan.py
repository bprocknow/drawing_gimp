"""Area-ordered shades, reusable oil mixes and per-canvas painting progress."""
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .analysis import fit_palette, summarize, volume
from .colors import family
from .mapping import ColorIndex
from .recipe import Recipe, RecipeFitter
from .shades import find_shades


@dataclass(frozen=True)
class Canvas:
    size: tuple | None = None
    unit: str = "in"
    style: str = "standard"
    grid: tuple | None = None

    def total(self, coverage):
        # Without dimensions use 100 relative parts for the whole painting.
        return volume(*self.size, self.unit, self.style, coverage) if self.size else 100.

    def spacing(self, pixels):
        """Grid spacing in source pixels."""
        if self.grid:
            return tuple(step / length * count for step, length, count in zip(self.grid, self.size, pixels))

    def position(self, point, pixels):
        x, y = (value / count * length for value, count, length in zip(point, pixels, self.size))
        return f"X {x:.2f}   Y {y:.2f} {self.unit}"

    def amount(self, value):
        unit = "mL" if self.size else "parts"
        number = "<0.01" if 0 < value < .005 else f"{value:.2f}"
        return f"{number} {unit}"


@dataclass
class Step:
    number: int
    rgb: tuple
    pixels: int
    paint: float
    recipe: Recipe
    source: int | None = None
    fraction: float = 0
    uses: dict = field(default_factory=dict)

    @property
    def label(self):
        return f"C{self.number:03}"

    @property
    def name(self):
        return family(np.array(self.rgb) / 255)

    @property
    def reserve(self):
        return sum(self.uses.values())

    @property
    def batch(self):
        return self.paint + self.reserve


@dataclass
class Shades:
    labels: np.ndarray
    counts: np.ndarray
    targets: list
    fitter: RecipeFitter
    total: float
    identity: str


def analyze(image, canvas, fitter=None, index=None):
    index = index or ColorIndex.build(image)
    if not index.visible:
        raise ValueError("The PNG is fully transparent.")
    if fitter is None:
        labs, weights, _ = summarize(image)
        usage, _ = fit_palette(labs, weights)
        fitter = RecipeFitter(usage)
    targets, counts, numbers = find_shades(index)
    size_cm = tuple(round(x * (2.54 if canvas.unit == "in" else 1), 10)
                    for x in canvas.size) if canvas.size else None
    # Saved progress refers to step numbers, so it only fits these exact shades.
    digest = hashlib.sha256(repr((2, image.size, size_cm, canvas.style, targets)).encode())
    for y in range(0, image.height, 128):
        digest.update(image.crop((0, y, image.width, min(image.height, y + 128))).tobytes())
    return Shades(numbers[index.ids], counts, targets, fitter,
                  canvas.total(index.visible / index.ids.size), digest.hexdigest())


def plan_steps(shades, recipes):
    """Number steps from one, so source IDs also index the label image."""
    steps = {}
    parts = np.array([recipe.tenths for recipe in recipes], dtype=np.int64)
    visible = int(shades.counts.sum())
    for i, (target, count, recipe) in enumerate(zip(shades.targets, shades.counts, recipes, strict=True)):
        step = Step(i + 1, target, int(count), shades.total * (int(count) / visible), recipe)
        steps[step.number] = step
        if not i:
            continue
        # Each tube limits how much of an earlier mix we can take without
        # exceeding the target. Round down to tenths of a percent.
        earlier = parts[:i]
        limits = np.full_like(earlier, 1000)
        np.floor_divide(1000 * parts[i], earlier, out=limits, where=earlier > 0)
        shares = limits.min(axis=1)
        shares[np.count_nonzero(earlier, axis=1) == 1] = 0  # Already a tube.
        best = int(shares.argmax())
        if shares[best] >= 100:
            step.source = best + 1
            step.fraction = int(shares[best]) / 1000

    # A child's entire batch (including its own reserves) draws on its parent.
    for step in reversed(steps.values()):
        if step.source:
            steps[step.source].uses[step.number] = step.batch * step.fraction
    for step in steps.values():
        step.uses = dict(sorted(step.uses.items()))
    return steps


def additions(steps, step, base=False):
    """Fresh tube shares. Keep the exact residual so reuse preserves the modeled RGB."""
    parts = step.recipe.tenths.astype(np.int64) * 1000
    if step.source and not base:
        parts -= steps[step.source].recipe.tenths * round(step.fraction * 1000)
    return parts / 1_000_000


def state_path(shades, namespace):
    root = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    return root / "paintlist" / "plans" / f"{shades.identity}-{namespace}.json"


@dataclass
class Progress:
    current: int = 1
    done: set = field(default_factory=set)
    base: set = field(default_factory=set)

    def remaining(self, step):
        if step.number not in self.done:
            return 0.
        return sum(amount for child, amount in step.uses.items()
                   if child not in self.done or child in self.base)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        data = dict(current=self.current, done=sorted(self.done), base=sorted(self.base))
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
            temp = Path(out.name)
            try:
                json.dump(data, out)
                out.close()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, steps):
        try:
            data = json.loads(path.read_text())
        except FileNotFoundError:
            return cls()
        try:
            result = cls(data["current"], set(data["done"]), set(data["base"]))
            ids = result.done | result.base | {result.current}
            if all(type(i) is int and i in steps for i in ids):
                return result
        except (KeyError, TypeError):
            pass
        raise ValueError("Invalid painting progress")
