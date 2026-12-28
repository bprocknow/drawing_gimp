"""Fit measurable volume shares from the image's shopping list."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab

from .analysis import PURE, TINTS, mixture_library, mix_rgb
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
        shares, labs = mixture_library()
        valid = (shares[:, usage == 0] == 0).all(axis=1)
        self.seeds = shares[valid][:, self.palette]
        self.labs = labs[valid]
        self.predictions = np.rint(mix_rgb(shares[valid]) * 255).astype(int)
        eye = np.eye(len(self.palette), dtype=int)
        self.moves = (eye[:, None] - eye).reshape(-1, len(eye))
        self.moves = self.moves[np.any(self.moves, axis=1)]

        # Without white, log RGB is linear in paint shares. For at least
        # half white it is linear in shares of 50:50 tints and pure white.
        # In 3D any point in either hull uses at most four vertices.
        chromatic = self.palette[self.palette != 0]
        self.regions = []
        if len(chromatic):
            self._region(PURE[chromatic], eye[self.palette != 0])
        self.triples = None
        if 0 in self.palette and len(chromatic):
            self._region(TINTS[self.palette], (eye + eye[0]) / 2)
            if len(chromatic) >= 3:
                self.triples = np.array(list(combinations(range(1, len(eye)), 3)))
                ids = self.palette[self.triples]
                self.base = PURE[ids]
                self.slope = 2 * (TINTS[ids] - self.base)

    def _region(self, vertices, shares):
        groups = np.array(list(combinations(range(len(vertices)), min(4, len(vertices)))))
        points = vertices[groups]
        origin = points[:, :1]
        self.regions.append((origin[:, 0], np.linalg.pinv(points[:, 1:] - origin), shares[groups]))

    def _inverse(self, density):
        for origin, inverse, shares in self.regions:
            tail = np.einsum("ij,ijk->ik", density - origin, inverse)
            weights = np.column_stack((1 - tail.sum(axis=1), tail))
            yield np.einsum("ij,ijk->ik", weights.clip(0, 1), shares)

        if self.triples is None:
            return
        # Below 50% white each chromatic vertex moves linearly from
        # its pure density to its tint. Solve for white and the two
        # independent chromatic ratios together, across all triangles.
        ratios = np.full(self.triples.shape, 1 / 3)
        white = np.full((len(ratios), 1), 0.3)
        for _ in range(5):
            points = self.base + white[:, :, None] * self.slope
            residual = density - np.einsum("ij,ijk->ik", ratios, points)
            jac = points.copy()
            jac[:, :2] -= points[:, 2:]
            jac[:, 2] = np.einsum("ij,ijk->ik", ratios, self.slope)
            # Damped normal equations handle nearly flat triangles.
            jt = jac.transpose(0, 2, 1)
            step = np.linalg.solve(jac @ jt + 1e-8 * np.eye(3), jac @ residual[..., None])[..., 0]
            white = (white + step[:, 2:]).clip(0, .5)
            ratios[:, :2] += step[:, :2]
            ratios[:, 2] = 1 - ratios[:, :2].sum(axis=1)
            ratios = ratios.clip(0, 1)
            ratios /= ratios.sum(axis=1, keepdims=True)
        parts = np.zeros((len(ratios), len(self.palette)))
        parts[:, :1] = white
        np.put_along_axis(parts, self.triples, ratios * (1 - white), axis=1)
        yield parts

    def quick(self, target):
        lab = rgb2lab(np.asarray(target) / 255)
        errors = deltaE_ciede2000(self.labs, lab[None, :])
        return self._seed(errors, errors.argmin())

    def _seed(self, errors, i):
        return Recipe(np.rint(self.seeds[i] * 1000).astype(int), tuple(self.predictions[i]), float(errors[i]))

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
            shares = np.zeros((len(parts), len(PAINTS)))
            shares[:, self.palette] = parts / 1000
            rgb = mix_rgb(shares)
            return deltaE_ciede2000(rgb2lab(rgb), lab[None, :]), rgb

        candidates = rounded(np.vstack([self.seeds[order], *self._inverse(np.log((target + 1) / 256))]))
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
