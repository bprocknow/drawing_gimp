"""Interactive inspection of source pixels and their paint recipes."""
import asyncio
import math
from threading import Event

from PIL import Image, ImageDraw
from textual import events, work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widget import Widget
from textual.widgets import Static
from textual_image.renderable import Image as AutoRenderer, HalfcellImage, SixelImage, UnicodeImage
from textual_image.widget import HalfcellImage as HalfcellWidget
from textual_image.widget import Image as TerminalImage, get_cell_size

from .analysis import fit_palette, load_image, summarize
from .cache import RecipeCache
from .catalog import PAINTS
from .recipe import FitCancelled, RecipeFitter
from .sampling import SquareSums, sample


def swatch(title, rgb):
    value = "#%02x%02x%02x" % rgb
    return f"{title}\n[on {value}]      [/] {value}  RGB {', '.join(map(str, rgb))}"


class Preview(Widget):
    viewport = None
    base_frame = None
    redraw_pending = False
    last_marker = None

    def compose(self) -> ComposeResult:
        # Use the color fallback for headless sessions as well.
        widget = HalfcellWidget if AutoRenderer is UnicodeImage else TerminalImage
        yield widget(id="bitmap")
        if AutoRenderer is not SixelImage:
            for i in range(4):
                yield Static(classes="marker", id=f"corner{i}")

    def geometry(self):
        app = self.app
        width, height = app.image.size
        columns, rows = max(1, self.size.width), max(1, self.size.height)
        cw, ch = get_cell_size()
        scale = min(columns * cw / width, rows * ch / height) * app.zoom
        w = min(width, max(1, math.ceil(columns * cw / scale)))
        h = min(height, max(1, math.ceil(rows * ch / scale)))
        def origin(pos, span, limit, previous):
            margin = span // 8
            if previous is not None and previous + margin <= pos < previous + span - margin:
                return previous
            return min(max(0, pos - span // 2), limit - span)

        same_size = self.viewport and self.viewport[2:4] == (w, h)
        left = origin(app.x, w, width, self.viewport[0] if same_size else None)
        top = origin(app.y, h, height, self.viewport[1] if same_size else None)
        cols = min(columns, max(1, round(w * scale / cw)))
        rows = min(rows, max(1, round(h * scale / ch)))
        return left, top, w, h, cols, rows

    def on_resize(self):
        self.request_update()

    def request_update(self):
        if not self.redraw_pending:
            self.redraw_pending = True
            if AutoRenderer is SixelImage and self.base_frame is not None:
                self.set_timer(1 / 24, self.update_image)
            else:
                self.call_later(self.update_image)

    def update_image(self):
        self.redraw_pending = False
        if not self.size.area:
            return
        app = self.app
        left, top, w, h, cols, rows = self.geometry()
        cw, ch = get_cell_size()
        if AutoRenderer in (HalfcellImage, UnicodeImage):
            cw, ch = 1, 2
        width, height = cols * cw, rows * ch
        geometry = (left, top, w, h, cols, rows)
        changed = geometry != self.viewport
        bitmap = self.query_one("#bitmap")
        if changed:
            method = Image.Resampling.LANCZOS if width < w or height < h else Image.Resampling.NEAREST
            view = app.image.resize((width, height), method, box=(left, top, left + w, top + h))
            self.base_frame = Image.new("RGB", view.size, "white")
            self.base_frame.paste(view, mask=view.getchannel("A"))
            self.viewport = geometry
            bitmap.styles.width = cols
            bitmap.styles.height = rows

        if AutoRenderer is not SixelImage:
            if changed:
                bitmap.image = self.base_frame
            x0 = (app.x - left) * cols // w
            y0 = (app.y - top) * rows // h
            x1 = min(cols - 1, (app.x + app.side - left - 1) * cols // w)
            y1 = min(rows - 1, (app.y + app.side - top - 1) * rows // h)
            corners = {(x0, y0): "┌", (x1, y0): "┐", (x0, y1): "└", (x1, y1): "┘"}
            if len(corners) == 1:
                corners[(x0, y0)] = "+"
            if corners != self.last_marker:
                self.last_marker = corners
                points = list(corners.items())
                for i, marker in enumerate(self.query(".marker")):
                    marker.display = i < len(points)
                    if marker.display:
                        point, glyph = points[i]
                        marker.styles.offset = point
                        marker.update(glyph)
            return

        # Sixel places the cursor directly in the bitmap.
        x = (app.x - left) * width // w
        y = (app.y - top) * height // h
        right = math.ceil((app.x + app.side - left) * width / w)
        bottom = math.ceil((app.y + app.side - top) * height / h)
        marker = (x, y, right, bottom)
        if not changed and marker == self.last_marker:
            return
        self.last_marker = marker
        frame = self.base_frame.copy()
        draw = ImageDraw.Draw(frame)
        draw.rectangle((x - 2, y - 2, right + 1, bottom + 1), outline="black")
        draw.rectangle((x - 1, y - 1, right, bottom), outline="white")
        bitmap.image = frame

    def on_click(self, event: events.Click):
        left, top, w, h, cols, rows = self.viewport or self.geometry()
        col, row = event.screen_x - self.region.x, event.screen_y - self.region.y
        if 0 <= col < cols and 0 <= row < rows:
            self.app.select(left + (2 * col + 1) * w // (2 * cols),
                            top + (2 * row + 1) * h // (2 * rows), self.app.side)


class Picker(App):
    CSS = """
    Preview { width: 2fr; height: 1fr; }
    Preview { layers: image cursor; }
    #bitmap { layer: image; }
    .marker { layer: cursor; position: absolute; width: 1; height: 1; color: white; background: black; }
    VerticalScroll { width: 1fr; min-width: 27; padding: 0 1; }
    #help { height: auto; }
    """
    BINDINGS = [("q", "quit"), ("left", "move(-1,0)"), ("right", "move(1,0)"),
                ("up", "move(0,-1)"), ("down", "move(0,1)"), ("plus", "pool(1)"),
                ("minus", "pool(-1)"), ("z", "zoom(2)"), ("x", "zoom(0.5)")]

    def __init__(self, image, fitter, cache_path=None):
        super().__init__()
        self.image = image
        self.fitter = fitter
        self.x = self.y = 0
        self.side = self.zoom = 1
        self.cache = RecipeCache(fitter.palette, cache_path)
        self.target = None
        self.cancel_fit = Event()
        self.square_sums = None
        self.index_requested = False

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
        self.query_one(Preview).request_update()
        if self.square_sums is not None:
            rgb, count = self.square_sums.sample(self.x, self.y, self.side)
        else:
            rgb, count = sample(self.image, self.x, self.y, self.side)
            if self.side >= 64 and not self.index_requested:
                self.index_requested = True
                # Bound the optional index to 128 MiB on very large images.
                if (self.image.width + 1) * (self.image.height + 1) * 32 <= 128 * 1024**2:
                    self.build_index()
        info = f"Source {self.image.width}×{self.image.height}\n({self.x}, {self.y})   {self.side}×{self.side}\n{count} painted pixels\n\n"
        self.query_one("#target", Static).update(info + (swatch("Target average", rgb) if count else "No painted pixels"))
        if rgb == self.target:
            return
        self.target = rgb
        self.cancel_fit.set()
        if rgb is None:
            self.query_one("#recipe", Static).update("")
            return
        cached = self.cache.get(rgb)
        if cached is not None:
            self.show_recipe(rgb, cached, "Predicted mix")
            return
        quick = self.fitter.quick(rgb)
        self.show_recipe(rgb, quick, "Quick mix")
        self.cancel_fit = Event()
        self.solve(rgb, self.cancel_fit)

    @work(group="sampling")
    async def build_index(self):
        try:
            self.square_sums = await asyncio.to_thread(SquareSums, self.image)
        except MemoryError:
            pass  # Direct sampling remains available.

    @work(exclusive=True, group="refinement")
    async def solve(self, rgb, cancel):
        await asyncio.sleep(0.15)
        if cancel.is_set():
            return
        try:
            result = await asyncio.to_thread(self.fitter.fit, rgb, cancel.is_set)
        except FitCancelled:
            return
        if not cancel.is_set():
            self.cache.put(rgb, result)
            self.show_recipe(rgb, result, "Predicted mix")

    def show_recipe(self, rgb, result, label):
        lines = [swatch(label, result.rgb), f"ΔE00 {result.difference:.3f}"]
        if result.rgb == rgb:
            lines.append("Exact modeled match")
        lines.extend(["", "Paint by volume"])
        for i, tenths in zip(self.fitter.palette, result.tenths):
            if tenths:
                lines.append(f"{tenths / 10:.1f}%  {PAINTS[i].name}")
        self.query_one("#recipe", Static).update("\n" + "\n".join(lines))

    def on_unmount(self):
        self.cancel_fit.set()
        self.cache.close()

    def action_move(self, dx, dy):
        self.select(self.x + dx, self.y + dy, self.side)

    def action_pool(self, delta):
        self.select(self.x, self.y, self.side + delta)

    def action_zoom(self, factor):
        self.zoom = max(1, min(4 * max(self.image.size), self.zoom * factor))
        self.query_one(Preview).request_update()


def run_picker(path):
    image = load_image(path)
    labs, weights, _ = summarize(image)
    usage, _ = fit_palette(labs, weights)
    Picker(image, RecipeFitter(usage)).run()
