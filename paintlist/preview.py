"""Terminal display and cursor navigation independent of paint fitting."""
import asyncio
import math
from functools import lru_cache

import numpy as np
from rich.control import Control
from rich.color import Color
from rich.segment import Segment
from rich.style import Style
from textual import events, work
from textual.app import ComposeResult
from textual.geometry import Region
from textual.strip import Strip
from textual.widget import Widget
from textual.widgets import Static

from .desktop import open_preview
from .render import Frames
from .sixel import encode_view, mintty_client


@lru_cache(maxsize=8192)
def halfcell(upper, lower):
    top = Color.from_rgb(*upper)
    bottom = Color.from_rgb(*lower)
    return Segment("▀", Style(color=top, bgcolor=bottom))


class HalfCells(Widget):
    """Two pixels per cell. Cache strips so cursor damage never re-encodes the bitmap."""
    _image = None
    strips = ()

    @property
    def image(self):
        return self._image

    @image.setter
    def image(self, frame):
        old = self._image
        self._image = frame
        same_size = old is not None and old.size == frame.size
        if same_size:
            changed = np.any(np.asarray(old) != np.asarray(frame), axis=2)
            changed = changed[::2] | changed[1::2]
        else:
            self.strips = [None] * (frame.height // 2)
        pixels = frame.load()
        for row in range(frame.height // 2):
            if same_size:
                dirty = np.flatnonzero(changed[row])
                if not len(dirty):
                    continue
                self.refresh(Region(int(dirty[0]), row, int(dirty[-1] - dirty[0] + 1), 1))
            y = row * 2
            segments = [halfcell(pixels[x, y], pixels[x, y + 1]) for x in range(frame.width)]
            self.strips[row] = Strip(segments, frame.width)
        if not same_size:
            self.refresh()

    def render_line(self, y):
        if 0 <= y < len(self.strips):
            return self.strips[y].adjust_cell_length(self.size.width, self.rich_style)
        return Strip.blank(self.size.width, self.rich_style)


class RowGuide(Widget):
    """Paint only the arrow cells that changed, without sweeping across the raster."""

    rows = range(0)

    def point(self, first, last):
        rows = range(first, last + 1)
        if self.rows != rows:
            previous, self.rows = self.rows, rows
            self.refresh(*(Region(0, y, 1, 1) for y in set(previous) ^ set(rows)))

    def render_line(self, y):
        return Strip([Segment("▶" if y in self.rows else " ", self.rich_style)], 1)


class SixelCanvas(Widget):
    """Reserve the entire preview without painting text over terminal graphics."""

    def render_lines(self, crop):
        # Textual calls this even for single-row mouse hit tests. Skip to
        # the next column without clearing pixels or sending a partial raster.
        region = self.region
        return [Strip([Control.move_to(region.x + crop.right, region.y + y).segment], crop.width)
                for y in range(crop.y, crop.bottom)]

    last_frame = None
    restore_on_click = False
    restore_timer = None

    async def on_mount(self):
        self.restore_on_click = await asyncio.to_thread(mintty_client)

    def after_click(self):
        # Mintty can lose rows when nearby text changes. Restore once after
        # the last click, without re-encoding or replaying superseded views.
        if self.restore_on_click and self.last_frame:
            if self.restore_timer:
                self.restore_timer.stop()
            self.restore_timer = self.set_timer(.25, self.restore)

    def restore(self):
        self.restore_timer = None
        self.parent.present_if_current(self.parent.base_frame, self.last_frame)

    def on_resize(self):
        self.parent.request_update()

    def present(self, data):
        if self.restore_timer:
            self.restore_timer.stop()
            self.restore_timer = None
        self.last_frame = data
        # Use the same output queue as Textual so escape sequences can't
        # interleave with sidebar updates.
        driver = self.app._driver
        if driver is not None and not self.app.is_headless:
            driver.write("\x1b7" + data + "\x1b8")
            driver.flush()


class Preview(Widget):
    window = None
    viewport = None
    base_frame = None
    redraw_pending = False
    last_marker = None
    displayed_pane = None
    displayed_canvas = None

    displayed_mask = None
    rendering = False

    def __init__(self, *, guide=False, on_position=None):
        super().__init__()
        self.guide = guide
        self.on_position = on_position
        self.pointer = None

    def compose(self) -> ComposeResult:
        self.frames = Frames(self.app.image, self.app.grid_spacing)
        self.sixel = False
        self.backend = "Text"
        self.cell = (1, 2)
        widget = HalfCells
        if not self.app.low_bandwidth:
            from textual_image.renderable import Image as Renderer, SixelImage, TGPImage
            from textual_image.widget import Image as TerminalImage, get_cell_size

            if Renderer in (TGPImage, SixelImage):
                self.cell = get_cell_size()
                self.sixel = Renderer is SixelImage
                self.backend = "Sixel" if self.sixel else "Kitty"
                widget = SixelCanvas if self.sixel else TerminalImage
            else:
                self.window = open_preview(self)
                if self.window:
                    self.backend = "Desktop"
        if self.sixel:
            # Text guides live outside the image. Some terminals replace an
            # existing Sixel image when even a tiny patch overlaps it.
            yield Static(id="guide-x", markup=False)
            yield RowGuide(id="guide-y")
        yield widget(id="bitmap")
        if not self.sixel:
            for i in range(4):
                yield Static(classes="marker", id=f"corner{i}")

    def close_window(self):
        self.clear_pointer()
        self.window.close()
        self.window = None
        self.backend = "Text"
        self.displayed_pane = None
        self.request_update()

    def on_unmount(self):
        if self.window:
            self.window.close()

    def pane(self):
        return self.query_one(SixelCanvas).region if self.sixel else self.region

    def canvas_size(self):
        if self.window:
            return self.window.size
        pane = self.pane()
        return max(1, pane.width) * self.cell[0], max(1, pane.height) * self.cell[1]

    def fit_scale(self):
        width, height = self.canvas_size()
        return min(width / self.app.image.width, height / self.app.image.height)

    def geometry(self):
        app = self.app
        width, height = app.image.size
        pane = self.pane()
        columns, rows = max(1, pane.width), max(1, pane.height)
        cw, ch = self.cell
        scale = self.fit_scale() * app.zoom
        if math.isclose(scale, 1):
            scale = 1
        available_width, available_height = self.canvas_size()
        w = min(width, max(1, math.ceil(available_width / scale)))
        h = min(height, max(1, math.ceil(available_height / scale)))
        def origin(pos, span, limit, previous):
            # A click inside the current crop only moves the marker. Pan
            # once an arrow key actually takes the selection out of view.
            if previous is not None and previous <= pos < previous + span:
                return previous
            return min(max(0, pos - span // 2), limit - span)

        same_size = self.viewport and self.viewport[2:4] == (w, h)
        left = origin(app.x, w, width, self.viewport[0] if same_size else None)
        top = origin(app.y, h, height, self.viewport[1] if same_size else None)
        if self.window:
            # Fit a thumbnail of the same crop into the terminal pane.
            scale = min(columns * cw / w, rows * ch / h)

        def cells(span, cell):
            # Sixel may stop partway through a cell.
            return max(1, math.ceil(round(span * scale) / cell) if self.sixel else round(span * scale / cell))

        cols = min(columns, cells(w, cw))
        rows = min(rows, cells(h, ch))
        return left, top, w, h, cols, rows

    def on_resize(self):
        self.request_update()

    def request_update(self):
        if not self.redraw_pending:
            self.redraw_pending = True
            self.call_later(self.update_image)

    def update_image(self):
        self.redraw_pending = False
        if self.rendering or not self.pane().area:
            return
        if (self.viewport == self.geometry() and self.displayed_mask is self.app.overlay
                and self.displayed_pane == self.pane() and self.displayed_canvas == self.canvas_size()):
            self.mark(False)
            return
        self.rendering = True
        self.render_latest()

    @work(group="render")
    async def render_latest(self):
        try:
            while self.pane().area:
                pane = self.pane()
                canvas = self.canvas_size()
                window = self.window
                geometry = self.geometry()
                mask = self.app.overlay
                cols, rows = geometry[4:]
                size = cols * self.cell[0], rows * self.cell[1]
                if self.sixel or window:
                    # Round to pixels to keep the source aspect ratio and 1:1 crop.
                    scale = self.fit_scale() * self.app.zoom
                    pixels = tuple(min(bound, max(1, round(span * scale)))
                                   for span, bound in zip(geometry[2:4], canvas))
                if self.sixel:
                    frame, data = await asyncio.to_thread(
                        encode_view, self.frames, geometry[:4], pixels, mask, canvas, pane.offset)
                else:
                    frame = await asyncio.to_thread(self.frames.render, geometry[:4], size, mask)
                    if window:
                        full = await asyncio.to_thread(self.frames.render, geometry[:4], pixels, mask)
                if not self.app.is_running:
                    return  # A quit can detach the bitmap while a frame is rendering.
                if (pane != self.pane() or geometry != self.geometry() or mask is not self.app.overlay
                        or window is not self.window or canvas != self.canvas_size()):
                    continue
                self.displayed_pane = pane
                self.displayed_canvas = canvas
                self.viewport = geometry
                self.base_frame = frame
                self.displayed_mask = mask
                if window:
                    window.show(full)
                if self.pointer is not None:
                    self.track(*self.pointer)
                self.mark(True)
                if self.sixel:
                    # Let Textual finish layout and guide/sidebar writes first.
                    self.call_after_refresh(self.present_if_current, frame, data)
                return
        finally:
            self.rendering = False

    def present_if_current(self, frame, data):
        if (frame is self.base_frame and self.displayed_pane == self.pane()
                and self.viewport == self.geometry() and self.displayed_mask is self.app.overlay):
            self.query_one(SixelCanvas).present(data)

    def mark(self, changed):
        app = self.app
        left, top, w, h, cols, rows = self.viewport
        mode = "Fit" if app.zoom == 1 else f"{app.zoom:.2g}× fit"
        if app.zoom != 1 and math.isclose(self.fit_scale() * app.zoom, 1):
            mode = "1:1"
        label = f"{self.backend} · {mode}"
        if label != getattr(self, "view_label", None):
            self.view_label = label
            app.query_one("#view").update(label)
        if self.window:
            self.window.mark()
        pw, ph = self.base_frame.size
        cw, ch = self.cell
        x0 = (app.x - left) * pw // (w * cw)
        y0 = (app.y - top) * ph // (h * ch)
        x1 = min(cols - 1, (app.x + app.side - left - 1) * pw // (w * cw))
        y1 = min(rows - 1, (app.y + app.side - top - 1) * ph // (h * ch))
        if self.sixel:
            marker = (x0, y0, x1, y1)
            if marker != self.last_marker:
                self.last_marker = marker
                self.query_one("#guide-x", Static).update(" " * (1 + x0) + "▼" * (x1 - x0 + 1))
                self.query_one(RowGuide).point(1 + y0, 1 + y1)
            return
        bitmap = self.query_one("#bitmap")
        if changed:
            if not isinstance(bitmap, HalfCells):
                bitmap.styles.width = cols
                bitmap.styles.height = rows
            bitmap.image = self.base_frame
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

    def on_mouse_down(self, event: events.MouseDown):
        # Direct widget events (including Textual Pilot) bypass App.on_event.
        if event.button == 1:
            self.select_at(event.screen_x, event.screen_y)

    def on_mouse_move(self, event: events.MouseMove):
        if self.on_position:
            self.track(event.screen_x, event.screen_y)

    def on_leave(self):
        # Moving the marker under a stationary mouse also sends a child Leave.
        if self.pointer is not None and not self.region.contains(*self.app.mouse_position):
            self.clear_pointer()

    def clear_pointer(self):
        if self.pointer is not None:
            self.pointer = None
            self.on_position(None)
            if self.window:
                self.window.update_title()

    def position_at(self, screen_x, screen_y, desktop=False):
        left, top, w, h, cols, rows = self.viewport or self.geometry()
        if desktop:
            window = self.window
            if window.photo is None:
                return None
            col, row = screen_x - window.x, screen_y - window.y
            pw, ph = window.photo.width(), window.photo.height()
            cw, ch = 1, 1
        else:
            pane = self.pane()
            col, row = screen_x - pane.x, screen_y - pane.y
            cw, ch = self.cell
            pw, ph = self.base_frame.size if self.base_frame else (cols * cw, rows * ch)
        if not (0 <= col * cw < pw and 0 <= row * ch < ph):
            return None
        # Use the visible cell center, including partial cells at the Sixel edges.
        x = (col * cw + min((col + 1) * cw, pw)) * w / (2 * pw)
        y = (row * ch + min((row + 1) * ch, ph)) * h / (2 * ph)
        return left + x, top + y

    def track(self, screen_x, screen_y, desktop=False):
        point = self.position_at(screen_x, screen_y, desktop)
        if self.on_position:
            self.pointer = screen_x, screen_y, desktop
            label = self.on_position(point)
            if self.window:
                self.window.update_title(label if point is not None else None)
        return point

    def select_at(self, screen_x, screen_y, desktop=False):
        point = self.track(screen_x, screen_y, desktop)
        if point is not None:
            x, y = point
            self.app.select(int(x), int(y), self.app.side)
            if self.sixel:
                self.query_one(SixelCanvas).after_click()
            return True
        return False
