"""Area-weighted color matching for the bundled artist oil catalog."""
import io
from itertools import combinations
from math import ceil

import numpy as np
from PIL import Image, ImageCms
from skimage.color import deltaE_ciede2000, rgb2lab

from .catalog import PAINTS, TUBES, WHITE

THICKNESS = {"thin": 0.1, "standard": 0.2, "thick": 0.5}
ALLOWANCE = 0.20


def load_image(path):
    with Image.open(path) as image:
        if image.format != "PNG" or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Choose a single-frame PNG image.")
        color_image = image
        if image.mode.startswith("I;16"):
            gray = np.asarray(image)
            color_image = Image.fromarray(np.rint(gray / 257).astype("uint8"))
            rgba = color_image.convert("RGBA")
            if "transparency" in image.info:
                alpha = np.where(gray == image.info["transparency"], 0, 255).astype("uint8")
                rgba.putalpha(Image.fromarray(alpha))
        else:
            rgba = image.convert("RGBA")
        if profile := image.info.get("icc_profile"):
            source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
            mode = "L" if source.profile.xcolor_space.strip() == "GRAY" else "RGB"
            rgb = ImageCms.profileToProfile(color_image.convert(mode), source,
                                            ImageCms.createProfile("sRGB"), outputMode="RGB")
            rgb.putalpha(rgba.getchannel("A"))
            rgba = rgb

    return rgba


def image_colors(path):
    return summarize(load_image(path))


def summarize(rgba, *, labels=None):
    """Optionally fill a signed image-sized array with Lab cell IDs (-1 for transparent)."""
    # 12-unit Lab cells; accumulate actual centroids rather than bin centers.
    counts = np.zeros(10 * 24 * 24)
    sums = np.zeros((len(counts), 3))
    for y in range(0, rgba.height, 64):
        tile = rgba.crop((0, y, rgba.width, min(y + 64, rgba.height)))
        pixels = np.asarray(tile).reshape(-1, 4)
        visible = pixels[:, 3] > 0
        if labels is not None:
            region = labels[y:y + tile.height].reshape(-1)
            region.fill(-1)
        pixels = pixels[visible] / 255
        if not len(pixels):
            continue
        alpha = pixels[:, 3:]
        labs = rgb2lab(pixels[:, :3] * alpha + (1 - alpha))
        cells = np.floor((labs + [0, 132, 132]) / 12).astype(int)
        keys = np.ravel_multi_index(cells.T, (10, 24, 24))
        if labels is not None:
            region[visible] = keys
        counts += np.bincount(keys, minlength=len(counts))
        for channel in range(3):
            sums[:, channel] += np.bincount(keys, weights=labs[:, channel], minlength=len(counts))
    used = counts > 0
    total = counts.sum()
    if not total:
        raise ValueError("The PNG is fully transparent.")
    return sums[used] / counts[used, None], counts[used] / total, total / (rgba.width * rgba.height)


def ks_ratio(rgb):
    """Kubelka-Munk K/S of an opaque film, per linear-light sRGB channel."""
    # A quarter of an 8-bit step keeps black finite and still rounds to zero.
    value = np.maximum(rgb, 0.25) / 255
    light = np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
    return (1 - light) ** 2 / (2 * light)


def paint_constants():
    """Absorption K and scattering S per volume of paint, relative to white's S of 1.

    A pure swatch fixes K/S. A tint with a known share of white separates the two.
    """
    pure = ks_ratio(np.array([p.rgb for p in PAINTS]))
    tint = ks_ratio(np.array([p.tint or p.rgb for p in PAINTS]))
    white = pure[PAINTS.index(WHITE)]
    with np.errstate(divide="ignore", invalid="ignore"):
        scattering = (tint - white) / (PARTS[:, None] * (pure - tint))
    # Some yellow swatches photograph brighter than white, which has no physical
    # solution. No paint here scatters more than titanium white.
    scattering = np.where(scattering > 0, scattering, 1).clip(0.001, 1)
    return pure * scattering, scattering


# Volume of each paint per volume of white in its tint swatch.
PARTS = np.array([1 if p is WHITE else p.tint_share / (1 - p.tint_share) for p in PAINTS])
ABSORPTION, SCATTERING = paint_constants()


def mix_rgb(shares):
    """Two-constant Kubelka-Munk: K and S add by volume, unlike the colors themselves."""
    ratio = (shares @ ABSORPTION) / (shares @ SCATTERING)
    light = 1 + ratio - np.sqrt(ratio * (ratio + 2))
    rgb = np.where(light <= 0.0031308, 12.92 * light, 1.055 * light ** (1 / 2.4) - 0.055)
    return np.clip(rgb, 0, 1)


def mixture_library():
    # Eighth steps of tinting strength, converted to volume. Even volume steps
    # would skip most useful mixes with black, umber and the phthalos.
    # Pure colors come first to resolve equal-error ties.
    n = len(PAINTS)
    rows = list(np.eye(n))
    for size in (2, 3):
        for indices in combinations(range(n), size):
            for cuts in combinations(range(1, 8), size - 1):
                row = np.zeros(n)
                row[list(indices)] = np.diff((0, *cuts, 8)) / 8
                rows.append(row)
    shares = np.array(rows) * PARTS
    shares /= shares.sum(axis=1, keepdims=True)
    return shares, rgb2lab(mix_rgb(shares))


def fit_palette(labs, weights):
    shares, mixtures = mixture_library()
    distances = np.empty((len(mixtures), len(labs)), dtype=np.float32)
    for start in range(0, len(mixtures), 64):
        batch = mixtures[start:start + 64]
        distances[start:start + len(batch)] = deltaE_ciede2000(batch[:, None, :], labs[None, :, :])
    masks = (shares > 0) @ (1 << np.arange(len(PAINTS)))
    # Mild complexity cost makes a pure paint preferable for near-equal matches.
    distances += (0.1 * ((shares > 0).sum(axis=1) - 1))[:, None]
    # Start with every paint so a mixture can justify two accent paints together.
    # Compare each reduction to the full catalog to bound cumulative loss.
    palette = (1 << len(PAINTS)) - 1
    chosen = distances.argmin(axis=0)
    columns = np.arange(len(labs))
    baseline = distances[chosen, columns]
    while palette.bit_count() > 1:
        proposals = []
        for i in range(len(PAINTS)):
            bit = 1 << i
            if not palette & bit:
                continue
            candidate = palette ^ bit
            indices = np.flatnonzero((masks & candidate) == masks)
            best = indices[distances[indices].argmin(axis=0)]
            penalty = distances[best, columns] - baseline
            mean_loss = penalty @ weights
            if mean_loss <= 0.25 and penalty.max() <= 2:
                proposals.append((mean_loss, candidate, best))
        if not proposals:
            break
        _, palette, chosen = min(proposals, key=lambda item: item[0])
    return weights @ shares[chosen], mixtures[chosen]


def recommend(labs, weights):
    usage, _ = fit_palette(labs, weights)
    return usage


def volume(width, height, unit, style, coverage):
    scale = 2.54 if unit == "in" else 1
    return width * height * scale**2 * THICKNESS[style] / 10 * coverage * (1 + ALLOWANCE)


def tubes(amount):
    small, large = TUBES
    # Replacing 'large' small tubes by 'small' large tubes preserves volume.
    options = []
    for ns in range(large):
        nl = max(0, ceil((amount - ns * small) / large))
        options.append((ns * small + nl * large, ns + nl, ns, nl))
    return min(options)[2:]
