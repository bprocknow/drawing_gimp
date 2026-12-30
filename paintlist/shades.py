"""Group an image's colors into shades that look alike and are worth mixing."""
import numpy as np
from scipy.spatial import cKDTree
from skimage.color import deltaE_ciede2000, lab2rgb

from .mapping import TRANSPARENT

REACH = 7  # Largest ΔE00 from a seed to the colors it covers.
SMALLEST = 2e-4  # Share of the painted area worth a separate mix.
DISTINCT = 10  # Keep smaller accents that differ this much from every other shade.
CELL = 2.5  # Lab spacing of the summary used to place shades.


def nearest(labs, centers, candidates=5):
    """Closest center by ΔE00, checking only the nearest few in Lab."""
    count = min(candidates, len(centers))
    _, near = cKDTree(centers).query(labs, k=count)
    near = near.reshape(len(labs), count)
    errors = np.empty(near.shape)
    for start in range(0, len(labs), 32768):
        chunk = slice(start, start + 32768)
        errors[chunk] = deltaE_ciede2000(labs[chunk, None], centers[near[chunk]])
    best = errors.argmin(axis=1)
    rows = np.arange(len(labs))
    return near[rows, best], errors[rows, best]


def means(labs, weights, groups, count):
    """Weighted mean of each non-empty group."""
    total = np.bincount(groups, weights, count)
    sums = np.stack([np.bincount(groups, weights * labs[:, i], count) for i in range(3)], axis=1)
    used = total > 0
    return sums[used] / total[used, None], total[used]


def refine(labs, weights, centers, rounds):
    for _ in range(rounds):
        centers, _ = means(labs, weights, nearest(labs, centers)[0], len(centers))
    return centers


def seeds(labs, weights):
    """Take the most common uncovered color until every color is within REACH."""
    tree = cKDTree(labs)
    uncovered = np.ones(len(labs), dtype=bool)
    chosen = []
    for i in np.argsort(-weights, kind="stable"):
        if uncovered[i]:
            chosen.append(i)
            # ΔE00 shrinks Lab distances for vivid colors, by less than this factor.
            near = np.array(tree.query_ball_point(labs[i], 6 * REACH))
            near = near[uncovered[near]]
            uncovered[near[deltaE_ciede2000(labs[near], labs[i][None]) <= REACH]] = False
            uncovered[i] = False
    return labs[chosen]


def drop_specks(labs, weights, centers):
    """Give areas too small to mix to a similar shade, smallest first."""
    groups, _ = nearest(labs, centers)
    share = np.bincount(groups, weights, len(centers)) / weights.sum()
    kept = np.ones(len(centers), dtype=bool)
    while kept.sum() > 1:
        small = np.flatnonzero(kept & (share < SMALLEST))
        for i in small[np.argsort(share[small], kind="stable")]:
            others = kept.copy()
            others[i] = False
            if deltaE_ciede2000(centers[others], centers[i][None]).min() < DISTINCT:
                break
        else:
            break
        kept = others
        members = groups == i
        if members.any():
            groups[members] = np.flatnonzero(kept)[nearest(labs[members], centers[kept])[0]]
            share = np.bincount(groups, weights, len(centers)) / weights.sum()
    return centers[kept]


def find_shades(index):
    """Return each shade's RGB and pixel count, largest first, and a shade number per color.

    Numbers start at one. Transparent pixels get zero.
    """
    painted = index.keys != TRANSPARENT
    labs = index.labs[painted]
    pixels = np.bincount(index.ids.ravel(), minlength=len(index.keys))[painted]
    # Place shades on a summary. Hundreds of thousands of colors add nothing here.
    cells = np.floor(labs / CELL).astype(int)
    cells -= cells.min(axis=0)
    _, cells = np.unique(np.ravel_multi_index(cells.T, cells.max(axis=0) + 1), return_inverse=True)
    points, weights = means(labs, pixels, cells, cells.max() + 1)
    centers = refine(points, weights, seeds(points, weights), 6)
    centers = refine(points, weights, drop_specks(points, weights, centers), 3)

    groups, _ = nearest(labs, centers)
    counts = np.bincount(groups, pixels, len(centers)).astype(int)
    order = np.argsort(-counts, kind="stable")
    order = order[counts[order] > 0]
    ranks = np.zeros(len(centers), dtype=np.int16)
    ranks[order] = np.arange(1, len(order) + 1)
    numbers = np.zeros(len(index.keys), dtype=np.int16)
    numbers[painted] = ranks[groups]
    centers = np.stack([np.bincount(groups, pixels * labs[:, i], len(centers)) for i in range(3)],
                       axis=1)[order] / counts[order, None]
    targets = [tuple(map(int, row)) for row in np.rint(lab2rgb(centers) * 255)]
    return targets, counts[order], numbers
