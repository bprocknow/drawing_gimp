"""Locate a highlighted color on the canvas, square by square."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Place:
    x: int  # A matching pixel near the middle of the matches in this square.
    y: int
    column: int
    row: int
    share: float  # Of all matching pixels.


def find_places(mask, spacing=None):
    """Return the squares containing matches, those with the most first.

    Use the painter's grid if there is one, or about 12 squares along the longer side.
    """
    dx, dy = spacing or (max(mask.shape) / 12,) * 2
    y, x = np.nonzero(mask)
    if not len(x):
        return []
    columns = ((x + .5) // dx).astype(np.int64)
    rows = ((y + .5) // dy).astype(np.int64)
    width = int(columns.max()) + 1
    squares, member, counts = np.unique(rows * width + columns, return_inverse=True, return_counts=True)
    distance = ((x - (np.bincount(member, x) / counts)[member]) ** 2
                + (y - (np.bincount(member, y) / counts)[member]) ** 2)
    closest = np.full(len(squares), np.inf)
    np.minimum.at(closest, member, distance)
    middle = np.flatnonzero(distance == closest[member])
    # Equal distances are common in symmetric areas. Keep the first in reading order.
    _, first = np.unique(member[middle], return_index=True)
    middle = middle[first]
    return [Place(int(x[middle[i]]), int(y[middle[i]]), int(squares[i] % width) + 1,
                  int(squares[i] // width) + 1, counts[i] / len(x))
            for i in np.argsort(-counts, kind="stable")]
