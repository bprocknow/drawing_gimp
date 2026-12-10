"""Fit measurable volume shares from the image's shopping list."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from skimage.color import deltaE_ciede2000, rgb2lab

from .analysis import mixture_library, mix_rgb
from .catalog import PAINTS


@dataclass
class Recipe:
    tenths: np.ndarray
    rgb: tuple
    difference: float


class RecipeFitter:
    def __init__(self, usage):
        self.palette = np.flatnonzero(usage > 0)
        shares, labs = mixture_library()
        valid = (shares[:, usage == 0] == 0).all(axis=1)
        self.seeds = shares[valid][:, self.palette]
        self.labs = labs[valid]

    def fit(self, target):
        lab = rgb2lab(np.asarray(target) / 255)
        order = np.argsort(deltaE_ciede2000(self.labs, lab[None, :]), kind="stable")
        best = None

        def predict(parts):
            shares = np.zeros((1, len(PAINTS)))
            shares[0, self.palette] = parts
            return mix_rgb(shares)[0]

        def error(parts):
            return float(deltaE_ciede2000(rgb2lab(predict(parts)), lab))

        def consider(parts):
            nonlocal best
            parts = np.clip(parts, 0, 1)
            units = parts * (1000 / parts.sum())
            tenths = np.floor(units).astype(int)
            tenths[np.argsort(tenths - units)[:1000 - tenths.sum()]] += 1
            rgb = predict(tenths / 1000)
            difference = float(deltaE_ciede2000(rgb2lab(rgb), lab))
            if best is None or difference < best.difference:
                best = Recipe(tenths, tuple(np.rint(rgb * 255).astype(int)), difference)

        for index in order[:3]:
            seed = self.seeds[index]
            consider(seed)
            if len(seed) > 1 and best.difference > 1e-7:
                fit = minimize(error, seed, method="SLSQP", bounds=[(0, 1)] * len(seed),
                               constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}],
                               options={"maxiter": 80, "ftol": 1e-8})
                if np.isfinite(fit.x).all() and abs(fit.x.sum() - 1) < 1e-6:
                    consider(fit.x)
        return best
