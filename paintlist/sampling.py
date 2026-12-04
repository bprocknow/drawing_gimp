"""Exact visible sRGB averages over a white ground."""
import numpy as np


def contributions(pixels):
    alpha = pixels[:, :, 3].astype(np.int32)
    values = np.empty((*alpha.shape, 4), dtype=np.int32)
    values[:, :, :3] = pixels[:, :, :3] * alpha[:, :, None] + (255 - alpha[:, :, None]) * 255
    values[alpha == 0] = 0
    values[:, :, 3] = alpha > 0
    return values


def average(total):
    count = int(total[3])
    rgb = tuple(map(int, np.rint(total[:3] / (255 * count)))) if count else None
    return rgb, count


def sample(image, x, y, side):
    if side == 1:
        r, g, b, a = image.getpixel((x, y))
        if a == 0:
            return None, 0
        return tuple((c * a + 255 * (255 - a) + 127) // 255 for c in (r, g, b)), 1
    total = np.zeros(4, dtype=np.int64)
    for top in range(y, y + side, 64):
        tile = image.crop((x, top, x + side, min(top + 64, y + side)))
        total += contributions(np.asarray(tile)).sum(axis=(0, 1), dtype=np.int64)
    return average(total)


class SquareSums:
    def __init__(self, image):
        self.sums = np.zeros((image.height + 1, image.width + 1, 4), dtype=np.int64)
        for y in range(0, image.height, 64):
            bottom = min(y + 64, image.height)
            pixels = np.asarray(image.crop((0, y, image.width, bottom)))
            rows = self.sums[y + 1:bottom + 1, 1:]
            np.cumsum(contributions(pixels), axis=1, dtype=np.int64, out=rows)
            np.cumsum(rows, axis=0, out=rows)
            rows += self.sums[y, 1:]

    def sample(self, x, y, side):
        s = self.sums
        return average(s[y + side, x + side] - s[y, x + side] - s[y + side, x] + s[y, x])
