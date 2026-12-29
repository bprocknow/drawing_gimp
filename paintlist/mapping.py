"""Full-resolution color lookup shared by the map and optional recipe warming."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab

from .analysis import fit_palette, summarize
from .catalog import PAINTS
from .sampling import contributions

TRANSPARENT = 1 << 24


def packed_pixels(image):
    """Use exactly the same over-white rounding as one-pixel sampling."""
    result = np.empty((image.height, image.width), dtype=np.int32)
    for y in range(0, image.height, 64):
        tile = image.crop((0, y, image.width, min(y + 64, image.height)))
        data = contributions(np.asarray(tile))
        rgb = (data[:, :, :3] + 127) // 255
        keys = rgb @ np.array([65536, 256, 1], dtype=np.int32)
        keys[data[:, :, 3] == 0] = TRANSPARENT
        result[y:y + len(keys)] = keys
    return result


def unpack(keys):
    return (keys[:, None] >> [16, 8, 0]) & 255


@dataclass
class ColorIndex:
    keys: np.ndarray
    ids: np.ndarray
    labs: np.ndarray
    visible: int

    @classmethod
    def build(cls, image):
        pixels = packed_pixels(image)
        visible = pixels.size - np.count_nonzero(pixels == TRANSPARENT)
        if pixels.size <= 4_000_000:
            keys, ids = np.unique(pixels.ravel(), return_inverse=True)
            ids = ids.reshape(pixels.shape).astype(np.int32)
        else:
            # Avoid sorting several image-sized int64 arrays for large PNGs.
            # The RGB lookup is bounded to 64 MiB, independent of resolution.
            lookup = np.zeros(TRANSPARENT + 1, dtype=np.int32)
            lookup[pixels] = 1
            keys = np.flatnonzero(lookup).astype(np.int32)
            lookup[keys] = np.arange(len(keys), dtype=np.int32)
            ids = pixels
            for y in range(0, image.height, 64):
                ids[y:y + 64] = lookup[pixels[y:y + 64]]
            del lookup
        labs = np.empty((len(keys), 3))
        for start in range(0, len(keys), 32768):
            chunk = slice(start, start + 32768)
            labs[chunk] = rgb2lab(unpack(keys[chunk]) / 255)
        return cls(keys, ids, labs, visible)

    def distances(self, rgb, cancel):
        reference = rgb2lab(np.asarray([rgb]) / 255)
        distances = np.empty(len(self.keys))
        for start in range(0, len(self.keys), 32768):
            if cancel.is_set():
                return None
            chunk = slice(start, start + 32768)
            distances[chunk] = deltaE_ciede2000(self.labs[chunk], reference)
        # Match exact RGB even if the scalar and batch Lab conversions
        # differ by a rounding bit.
        distances[self.keys == int.from_bytes(bytes(map(int, rgb)), "big")] = 0
        distances[self.keys == TRANSPARENT] = np.inf
        return distances

    def mask(self, distances, tolerance):
        selected = distances <= tolerance
        mask = selected[self.ids]
        return mask, int(np.count_nonzero(mask))


def prepare(image, root):
    """Cache image analysis by decoded content, palette and analysis version."""
    digest = hashlib.sha256(repr((2, image.size, PAINTS)).encode())
    for y in range(0, image.height, 128):
        digest.update(image.crop((0, y, image.width, min(image.height, y + 128))).tobytes())
    path = root / (digest.hexdigest() + ".npz")
    try:
        with np.load(path, allow_pickle=False) as data:
            keys, ids, labs, visible, usage = (data[k] for k in ("keys", "ids", "labs", "visible", "usage"))
            if (ids.shape == (image.height, image.width) and ids.dtype == np.int32
                    and keys.ndim == 1 and len(keys) and keys.dtype == np.int32
                    and ids.min() >= 0 and ids.max() < len(keys)
                    and labs.shape == (len(keys), 3) and np.isfinite(labs).all()
                    and usage.shape == (len(PAINTS),) and (usage >= 0).all() and np.isclose(usage.sum(), 1)
                    and 0 < int(visible) <= ids.size):
                return ColorIndex(keys, ids, labs, int(visible)), usage
    except (BadZipFile, EOFError, OSError, ValueError, TypeError, KeyError):
        pass
    labs, weights, _ = summarize(image)
    usage, _ = fit_palette(labs, weights)
    index = ColorIndex.build(image)
    temp = None
    try:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as out:
            temp = Path(out.name)
            np.savez(out, keys=index.keys, ids=index.ids, labs=index.labs, visible=index.visible, usage=usage)
        temp.replace(path)
    except OSError:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
    return index, usage
