"""Fit measurable volume shares from the image's shopping list."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab

from .analysis import ABSORPTION, SCATTERING, ks_ratio, mixture_library, mix_rgb
from .catalog import PAINTS


@dataclass
class Recipe:
    tenths: np.ndarray
    rgb: tuple
    difference: float


class FitCancelled(Exception):
    """The picker moved to a different target during optimization."""


def rounded(parts):
    """Largest remainder rounding, keeping exactly 1,000 units."""
    units = np.maximum(parts, 0)
    units *= 1000 / units.sum(axis=1, keepdims=True)
    result = np.floor(units).astype(int)
    ranks = np.argsort(np.argsort(result - units, axis=1), axis=1)
    return result + (ranks < (1000 - result.sum(axis=1, keepdims=True)))


class RecipeFitter:
    def __init__(self, usage):
        self.palette = np.flatnonzero(usage > 0)
        shares, _ = mixture_library()
        valid = (shares[:, usage == 0] == 0).all(axis=1)
        self.seeds = rounded(shares[valid][:, self.palette])
        rgb = self._mix(self.seeds)
        self.labs = rgb2lab(rgb)
        self.predictions = np.rint(rgb * 255).astype(int)
        eye = np.eye(len(self.palette), dtype=int)
        self.moves = (eye[:, None] - eye).reshape(-1, len(eye))
        self.moves = self.moves[np.any(self.moves, axis=1)]
        # Three color channels and the total volume determine four paints.
        self.groups = np.array(list(combinations(range(len(eye)), min(4, len(eye)))))

    def _mix(self, parts):
        shares = np.zeros((len(parts), len(PAINTS)))
        shares[:, self.palette] = parts / 1000
        return mix_rgb(shares)

    def _inverse(self, target):
        """Solve sum(share * (K - ratio * S)) = 0 per channel for every paint group."""
        ratio = ks_ratio(target)
        balance = (ABSORPTION - ratio * SCATTERING)[self.palette] / (1 + ratio)
        system = np.concatenate([balance[self.groups].transpose(0, 2, 1),
                                 np.ones((len(self.groups), 1, self.groups.shape[1]))], axis=1)
        solved = np.linalg.pinv(system)[:, :, 3].clip(0)
        parts = np.zeros((len(self.groups), len(self.palette)))
        np.put_along_axis(parts, self.groups, solved, axis=1)
        return parts[parts.sum(axis=1) > 0]

    def quick(self, target):
        lab = rgb2lab(np.asarray(target) / 255)
        errors = deltaE_ciede2000(self.labs, lab[None, :])
        return self._seed(errors, errors.argmin())

    def _seed(self, errors, i):
        return Recipe(self.seeds[i].copy(), tuple(self.predictions[i]), float(errors[i]))

    def fit(self, target, cancelled=None):
        def check():
            if cancelled is not None and cancelled():
                raise FitCancelled()

        check()
        target = np.asarray(target, dtype=float)
        lab = rgb2lab(target / 255)
        errors = deltaE_ciede2000(self.labs, lab[None, :])
        order = np.argsort(errors, kind="stable")[:4]
        if errors[order[0]] < 1e-8 or len(self.palette) == 1:
            return self._seed(errors, order[0])

        def score(parts):
            rgb = self._mix(parts)
            return deltaE_ciede2000(rgb2lab(rgb), lab[None, :]), rgb

        candidates = np.vstack([self.seeds[order], rounded(self._inverse(target))])
        check()
        values, rgb = score(candidates)
        best = values.argmin()
        # When the inverse misses, optimize directly on the measurable
        # grid. Each move transfers paint, preserving total volume.
        if values[best] > .1:
            starts = candidates[[best, *range(len(order))]]
            for step in (64, 32, 16, 8, 4, 2, 1):
                check()
                grid = starts[:, None] + step * self.moves
                valid = np.all(grid >= 0, axis=2)
                candidates = np.vstack([starts, grid[valid]])
                values, rgb = score(candidates)
                best = values.argmin()
                costs = np.full(valid.shape, np.inf)
                costs[valid] = values[len(starts):]
                winners = np.column_stack((values[:len(starts)], costs)).argmin(axis=1)
                starts = np.concatenate([starts[:, None], grid], axis=1)[np.arange(len(starts)), winners]
        return Recipe(candidates[best], tuple(np.rint(rgb[best] * 255).astype(int)), float(values[best]))
