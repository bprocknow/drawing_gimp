"""Viewport rendering. Only the rendering worker touches the pyramid and frame cache."""
from collections import OrderedDict
import math

import numpy as np
from PIL import Image, ImageDraw


def project(mask, size):
    """Return highlight opacity: strong where matches fill a pixel, faint where they are sparse.

    Even isolated matches stay visible when zoomed out.
    """
    h, w = mask.shape
    width, height = size
    covered = None
    if width < w or height < h:
        covered = np.asarray(Image.fromarray(mask.astype("uint8") * 255).resize(size, Image.Resampling.BOX))
    if width < w:
        mask = np.logical_or.reduceat(mask, (np.arange(width) * w + width - 1) // width, axis=1)
    if height < h:
        mask = np.logical_or.reduceat(mask, (np.arange(height) * h + height - 1) // height, axis=0)
    hits = Image.fromarray(mask.astype("uint8") * 255).resize(size, Image.Resampling.NEAREST)
    if covered is None:
        return hits
    # Few levels keep highlighted views within a 256-color Sixel palette.
    levels = np.select([covered >= 128, covered >= 38], [255, 150], 75).astype("uint8")
    return Image.fromarray(np.where(np.asarray(hits), levels, 0).astype("uint8"))


def grid_lines(start, span, pixels, spacing):
    """Project interior grid lines from source pixels into the current crop."""
    if spacing * pixels <= span:
        return  # Zoom in to separate lines that would fill every pixel.
    first = max(1, math.ceil(start / spacing))
    for i in range(first, math.ceil((start + span) / spacing)):
        yield round((i * spacing - start) * pixels / span)


class Frames:
    def __init__(self, image, grid_spacing=None):
        self.source = image
        self.grid_spacing = grid_spacing
        self.levels = []
        self.cache = OrderedDict()

    def base(self, box, size):
        key = box, size
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if not self.levels:
            background = Image.new("RGB", self.source.size, "white")
            background.paste(self.source, mask=self.source.getchannel("A"))
            self.levels.append(background)
        left, top, w, h = box
        level = 0
        while w >= size[0] * (2 << level) and h >= size[1] * (2 << level):
            level += 1
            if level == len(self.levels):
                self.levels.append(self.levels[-1].reduce(2))
        image = self.levels[level]
        factor = 1 << level
        crop = (left / factor, top / factor, (left + w) / factor, (top + h) / factor)
        method = Image.Resampling.LANCZOS if size[0] < w or size[1] < h else Image.Resampling.NEAREST
        frame = image.resize(size, method, box=crop)
        self.cache[key] = frame
        while len(self.cache) > 8 or sum(f.width * f.height * 4 for f in self.cache.values()) > 32 * 1024**2:
            self.cache.popitem(last=False)
        return frame

    def render(self, box, size, mask):
        frame = self.base(box, size)
        x, y, w, h = box
        if mask is not None:
            hits = project(mask[y:y+h, x:x+w], size)
            frame = frame.convert("L").point(lambda v: v // 8 * 2).convert("RGB")
            frame.paste((255, 210, 32), (0, 0, *size), hits)
        if self.grid_spacing:
            if mask is None:
                frame = frame.copy()  # Keep the cached base free of grid lines.
            dx, dy = self.grid_spacing
            lines = Image.new("L", size)
            draw = ImageDraw.Draw(lines)
            for col in grid_lines(x, w, frame.width, dx):
                draw.line((col, 0, col, frame.height - 1), fill=105)
            for row in grid_lines(y, h, frame.height, dy):
                draw.line((0, row, frame.width - 1, row), fill=105)
            frame.paste((64, 190, 255), (0, 0, *size), lines)
        return frame
