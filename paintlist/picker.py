"""Interactive inspection of source pixels and their paint recipes."""
import asyncio
import math

import numpy as np
from PIL import Image
from rich.text import Text
from textual import events, work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widget import Widget
from textual.widgets import Static

from .analysis import fit_palette, load_image, summarize
from .catalog import PAINTS
from .recipe import RecipeFitter


def sample(image, x, y, side):
    """Average visible sRGB over white, retaining fractional composited values."""
    total = np.zeros(3)
    count = 0
    for top in range(y, y + side, 64):
        tile = np.asarray(image.crop((x, top, x + side, min(top + 64, y + side))))
        visible = tile[tile[:, :, 3] > 0]
        alpha = visible[:, 3:] / 255
        total += (visible[:, :3] * alpha + 255 * (1 - alpha)).sum(axis=0)
        count += len(visible)
    return (tuple(np.rint(total / count).astype(int)) if count else None), count


def swatch(title, rgb):
    value = "#%02x%02x%02x" % rgb
    return f"{title}\n[on {value}]      [/] {value}  RGB {', '.join(map(str, rgb))}"


class Preview(Widget):
    def geometry(self):
        app = self.app
        width, height = app.image.size
        columns, rows = max(1, self.size.width // 2), max(1, self.size.height)
        scale = min(columns / width, rows / height) * app.zoom
        w = min(width, max(1, math.ceil(columns / scale)))
        h = min(height, max(1, math.ceil(rows / scale)))
        left = min(max(0, app.x - w // 2), width - w)
        top = min(max(0, app.y - h // 2), height - h)
        return left, top, w, h, min(columns, max(1, round(w * scale))), min(rows, max(1, round(h * scale)))

    def render(self):
        app = self.app
        left, top, w, h, cols, rows = self.geometry()
        view = app.image.resize((cols, rows), Image.Resampling.NEAREST,
                                box=(left, top, left + w, top + h))
        background = Image.new("RGB", view.size, "white")
        background.paste(view, mask=view.getchannel("A"))
        x0 = (app.x - left) * cols // w
        y0 = (app.y - top) * rows // h
        x1 = math.ceil((app.x + app.side - left) * cols / w) - 1
        y1 = math.ceil((app.y + app.side - top) * rows / h) - 1
        output = Text()
        for row in range(rows):
            for col in range(cols):
                rgb = background.getpixel((col, row))
                edge = (x0 <= col <= x1 and y0 <= row <= y1 and
                        (col in (x0, x1) or row in (y0, y1)))
                ink = "black" if sum(rgb) > 382 else "white"
                output.append("··" if edge else "  ", style=f"{ink} on #%02x%02x%02x" % rgb)
            if row + 1 < rows:
                output.append("\n")
        return output

    def on_click(self, event: events.Click):
        left, top, w, h, cols, rows = self.geometry()
        col, row = event.x // 2, event.y
        if 0 <= col < cols and 0 <= row < rows:
            self.app.select(left + (2 * col + 1) * w // (2 * cols),
                            top + (2 * row + 1) * h // (2 * rows), self.app.side)


class Picker(App):
    CSS = """
    Preview { width: 2fr; height: 1fr; }
    VerticalScroll { width: 1fr; min-width: 27; padding: 0 1; }
    #help { height: auto; }
    """
    BINDINGS = [("q", "quit"), ("left", "move(-1,0)"), ("right", "move(1,0)"),
                ("up", "move(0,-1)"), ("down", "move(0,1)"), ("plus", "pool(1)"),
                ("minus", "pool(-1)"), ("z", "zoom(2)"), ("x", "zoom(0.5)")]

    def __init__(self, image, fitter):
        super().__init__()
        self.image = image
        self.fitter = fitter
        self.x = self.y = 0
        self.side = self.zoom = 1
        self.generation = 0
        self.pending = None
        self.fitting = False

    def compose(self) -> ComposeResult:
        with Horizontal():
            yield Preview()
            with VerticalScroll(can_focus=False):
                yield Static(id="target")
                yield Static(id="recipe")
        yield Static("Click or arrows: select   +/−: pool   Z/X: zoom in/out   Q: quit", id="help")

    def on_mount(self):
        self.select(0, 0, 1)

    def select(self, x, y, side):
        self.side = max(1, min(side, *self.image.size))
        self.x = max(0, min(x, self.image.width - self.side))
        self.y = max(0, min(y, self.image.height - self.side))
        self.query_one(Preview).refresh()
        rgb, count = sample(self.image, self.x, self.y, self.side)
        self.generation += 1
        self.pending = None
        info = f"({self.x}, {self.y})   {self.side}×{self.side}\n{count} painted pixels\n\n"
        self.query_one("#target", Static).update(info + (swatch("Target average", rgb) if count else "No painted pixels"))
        self.query_one("#recipe", Static).update("\nFinding mix…" if count else "")
        if count:
            self.pending = (self.generation, rgb)
            if not self.fitting:
                self.fitting = True
                self.solve()

    @work
    async def solve(self):
        try:
            while self.pending:
                generation, rgb = self.pending
                self.pending = None
                result = await asyncio.to_thread(self.fitter.fit, rgb)
                if generation == self.generation:
                    lines = [swatch("Predicted mix", result.rgb), f"ΔE00 {result.difference:.3f}"]
                    if result.rgb == rgb:
                        lines.append("Exact modeled match")
                    lines.extend(["", "Paint by volume"])
                    for i, tenths in zip(self.fitter.palette, result.tenths):
                        if tenths:
                            lines.append(f"{tenths / 10:.1f}%  {PAINTS[i].name}")
                    self.query_one("#recipe", Static).update("\n" + "\n".join(lines))
        finally:
            self.fitting = False

    def action_move(self, dx, dy):
        self.select(self.x + dx, self.y + dy, self.side)

    def action_pool(self, delta):
        self.select(self.x, self.y, self.side + delta)

    def action_zoom(self, factor):
        self.zoom = max(1, min(4 * max(self.image.size), self.zoom * factor))
        self.query_one(Preview).refresh()


def run_picker(path):
    image = load_image(path)
    labs, weights, _ = summarize(image)
    usage, _ = fit_palette(labs, weights)
    Picker(image, RecipeFitter(usage)).run()
