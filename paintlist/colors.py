"""Describe the range of visible image colors and compare their modeled matches."""
import colorsys
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from skimage.color import deltaE_ciede2000, lab2rgb


def hex_color(rgb):
    return "#" + "".join(f"{v:02X}" for v in np.rint(rgb * 255).astype(int))


def family(rgb):
    hue, _, value = colorsys.rgb_to_hsv(*rgb)
    spread = value - min(rgb)
    if spread < 0.055:
        if value < 0.30:
            return "Dark gray"
        return "Light gray" if value > 0.72 else "Gray"
    angle = hue * 360
    for limit, label in ((16, "Red"), (44, "Orange / brown"), (68, "Yellow / gold"),
                         (90, "Yellow-green / olive"), (160, "Green"), (196, "Teal / cyan"),
                         (252, "Blue"), (292, "Violet"), (340, "Pink / magenta"), (361, "Red")):
        if angle < limit:
            return ("Dark " + label.lower()) if value < 0.4 else label


@dataclass(frozen=True)
class ColorGroup:
    name: str
    area: float
    original: str
    modeled: str
    mean_error: float


def color_range(labs, weights, matches):
    rgb = lab2rgb(labs)
    modeled_rgb = lab2rgb(matches)
    errors = deltaE_ciede2000(labs, matches)
    groups = {}
    for index, color in enumerate(rgb):
        groups.setdefault(family(color), []).append(index)
    result = []
    for name, indices in groups.items():
        group_weights = weights[indices]
        area = group_weights.sum()
        # Show a common shade from the family and the model's match for that shade.
        sample = indices[group_weights.argmax()]
        result.append(ColorGroup(name, area, hex_color(rgb[sample]), hex_color(modeled_rgb[sample]),
                                 np.average(errors[indices], weights=group_weights)))
    return sorted(result, key=lambda group: -group.area)


def show_colors(groups):
    print("\nImage color range | representative sRGB swatches | lower ΔE00 = closer modeled match")
    print(f"{'Color family':<25} {'Area':>8}   Image     Modeled   Mean ΔE00")
    for g in groups:
        area = f"{g.area:.1%}" if g.area >= 0.0005 else "<0.1%"
        print(f"{g.name:<25} {area:>8}   {g.original}   {g.modeled}   {g.mean_error:>6.1f}")


def save_swatches(path, groups):
    canvas = Image.new("RGB", (560, 70 + 30 * len(groups)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), "Image colors and estimated oil-paint matches", fill="black")
    for x, title in ((12, "Color family"), (185, "Area"), (250, "Image"), (340, "Modeled"), (435, "Mean DE00")):
        draw.text((x, 40), title, fill="black")
    for i, group in enumerate(groups):
        y = 64 + i * 30
        area = f"{group.area:.1%}" if group.area >= 0.0005 else "<0.1%"
        for x, label in ((12, group.name), (185, area), (435, f"{group.mean_error:.1f}")):
            draw.text((x, y + 3), label, fill="black")
        for x, color in ((250, group.original), (340, group.modeled)):
            draw.rectangle((x, y, x + 67, y + 20), fill=color, outline="#999999")
    # Exclusive creation protects the source image and any existing chart.
    with open(path, "xb") as output:
        canvas.save(output, format="PNG")
