"""Interactive inspection of source pixels and their paint recipes."""
import asyncio
import os
import sqlite3
from concurrent.futures import BrokenExecutor, ThreadPoolExecutor
from functools import partial
from threading import Event

from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Static

from .preview import Preview, SixelCanvas
from .mapping import ColorIndex, prepare
from .analysis import load_image
from .cache import RecipeCache, cache_root
from .catalog import PAINTS
from .places import find_places
from .plan import Canvas
from .recipe import FitCancelled, RecipeFitter
from .sampling import SquareSums, sample


def swatch(title, rgb):
    value = "#%02x%02x%02x" % rgb
    return f"{title}\n[on {value}]      [/] {value}  RGB {', '.join(map(str, rgb))}"


class Field(Static):
    """Send the same updates to the terminal and the optional desktop sidebar."""

    def update(self, content="", **kwargs):
        super().update(content, **kwargs)
        window = self.app.preview.window
        if window:
            window.sidebar.update(self.id, content)


class ImageApp(App):
    # Desktop buttons as rows of (title, key).
    VIEW_BUTTONS = (("Zoom out", "x"), ("Fit", "0"), ("Zoom in", "z"), ("1:1", "v"))
    BUTTONS = (VIEW_BUTTONS,)

    CSS = """
    Preview { width: 2fr; height: 1fr; }
    Preview { layers: image cursor; }
    #bitmap { layer: image; }
    #guide-x, #guide-y { layer: image; color: #ffd220; }
    #guide-x { dock: top; height: 1; width: 100%; }
    #guide-y { dock: left; width: 1; height: 1fr; }
    .marker { layer: cursor; position: absolute; width: 1; height: 1; color: white; background: black; }
    VerticalScroll { width: 1fr; min-width: 27; padding: 0 1; }
    #coordinates { dock: top; height: 1; color: #40beff; }
    #help { height: auto; }
    """
    # Apply navigation, sample changes and map requests at the same point
    # in Textual's input dispatch, in the order received from the terminal.
    BINDINGS = [Binding(key, action, priority=True) for key, action in (
        ("q,Q", "quit"), ("left", "move(-1,0)"), ("right", "move(1,0)"),
        ("up", "move(0,-1)"), ("down", "move(0,1)"),
        ("z,Z", "zoom(2)"), ("x,X", "zoom(0.5)"),
        ("0", "reset_zoom"), ("v,V", "native"), ("r,R", "redraw"),
    )]

    def __init__(self, image, fitter=None, cache_path=None, *, canvas=Canvas(), low_bandwidth=False,
                 precompute=False):
        super().__init__()
        self.image = image
        self.canvas = canvas
        self.grid_spacing = canvas.spacing(image.size)
        self.places = []
        self.place = self.visited = None
        self.fitter = fitter
        self.x = self.y = 0
        self.side = self.zoom = 1
        self.low_bandwidth = low_bandwidth
        self.pool = None
        if precompute:
            from .precompute import create_pool
            self.pool = create_pool()
        self.cache_path = cache_path
        self.cache = None
        self.io = ThreadPoolExecutor(max_workers=1)
        self.color_index = None

    def sidebar_text(self):
        """Markup for the scrolling part of the desktop sidebar."""
        raise NotImplementedError

    def position_text(self, point):
        if point is None:
            return f"X —   Y — {self.canvas.unit}"
        return self.canvas.position(point, self.image.size)

    def show_position(self, point):
        text = self.position_text(point)
        label = self.query_one("#coordinates")
        if label.content != text:
            label.update(text, layout=False)
        return text

    def canvas_text(self):
        w, h = self.canvas.size
        text = f"{w:g} × {h:g} {self.canvas.unit}"
        if self.canvas.grid:
            dx, dy = self.canvas.grid
            text += f"\nGrid {dx:g} × {dy:g} {self.canvas.unit}"
        return text

    def places_text(self):
        """List the places around the one being visited."""
        count = len(self.places)
        lines = [f"[bold]{count} place{'' if count == 1 else 's'}, most used first[/]"]
        shown = 8
        first = max(0, min((self.place or 0) - shown // 2, count - shown))
        for i, place in enumerate(self.places[first:first + shown], first):
            where = (self.canvas.position((place.x + .5, place.y + .5), self.image.size) if self.canvas.size
                     else f"({place.x}, {place.y})")
            if self.canvas.grid:
                where += f" · col {place.column} row {place.row}"
            share = f"{place.share:.1%}" if place.share >= .001 else "<0.1%"
            lines.append(f"{'▶' if i == self.place else ' '} {i + 1}. {where} · {share}")
        if count > shown:
            lines.append(f"  … {count - shown} more")
        lines.append("N next place   P previous")
        return "\n".join(lines)

    def visit(self, delta):
        """Move the cursor to the next place, panning if it is out of view."""
        if self.places:
            self.place = 0 if self.place is None else (self.place + delta) % len(self.places)
            place = self.places[self.place]
            self.select(place.x - self.side // 2, place.y - self.side // 2, self.side)
            self.visited = self.x, self.y

    def on_terminal_supports_synchronized_output(self, message):
        # In tmux, ending a synchronized text update repaints the entire pane,
        # including large Sixel images, on every sidebar or cursor change.
        if os.environ.get("TMUX") and not self.low_bandwidth:
            from textual_image.renderable import Image, SixelImage
            if Image is SixelImage:
                message.prevent_default()

    async def on_event(self, event):
        # Waiting for a Click to bubble through the bitmap can let a later
        # Space run first when SSH delivers both inputs in one read.
        if (isinstance(event, events.MouseDown) and not event.is_forwarded
                and event.button == 1 and not self.mouse_captured):
            preview = self.query_one(Preview)
            if preview.select_at(event.screen_x, event.screen_y):
                return
        await super().on_event(event)

    def on_mount(self):
        self.select(0, 0, 1)
        self.initialize()

    async def database(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self.io, fn, *args)

    @work(group="precompute")
    async def warm_cache(self):
        from .precompute import precompute

        status = self.query_one("#status")
        percent = -1
        try:
            async for done, total in precompute(self.color_index, self.cache, self.database, self.fitter.palette, self.pool):
                if done * 100 // total != percent:
                    percent = done * 100 // total
                    status.update(f"Recipes cached {percent}%")
        except (OSError, sqlite3.Error, BrokenExecutor) as error:
            status.update(f"Precompute stopped. {error}")

    def action_redraw(self):
        preview = self.query_one(Preview)
        if preview.sixel:
            canvas = preview.query_one(SixelCanvas)
            if (canvas.last_frame and preview.displayed_pane == canvas.region
                    and preview.displayed_mask is self.overlay and preview.viewport == preview.geometry()):
                canvas.present(canvas.last_frame)
                return
        preview.displayed_pane = None
        preview.request_update()

    def on_unmount(self):
        if self.cache:
            self.io.submit(self.cache.close)
        self.io.shutdown(wait=False)
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)

    def action_reset_zoom(self):
        self.zoom = 1
        self.query_one(Preview).request_update()

    def action_native(self):
        preview = self.query_one(Preview)
        self.zoom = 1 / preview.fit_scale()
        preview.request_update()

    def action_move(self, dx, dy):
        self.select(self.x + dx, self.y + dy, self.side)

    def action_zoom(self, factor):
        self.zoom = max(1, min(4 * max(self.image.size), self.zoom * factor))
        self.query_one(Preview).request_update()


class Picker(ImageApp):
    BINDINGS = [Binding(key, action, priority=True) for key, action in (
        ("plus", "pool(1)"), ("minus", "pool(-1)"), ("h,H", "pin"),
        ("escape", "clear_pin"), ("space", "toggle_map"),
        ("left_square_bracket", "adjust(-1)"), ("right_square_bracket", "adjust(1)"),
        ("e,E", "exact"), ("m,M", "reference"),
        ("w,W", "where"), ("n,N", "place(1)"), ("p,P", "place(-1)"),
    )]
    BUTTONS = (
        ImageApp.VIEW_BUTTONS,
        (("Where used", "w"), ("Clear", "escape")),
        (("Previous place", "p"), ("Next place", "n")),
        (("Narrower", "left_square_bracket"), ("Exact", "e"), ("Wider", "right_square_bracket")),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pinned = self.pin_recipe = None
        self.distances = self.matches = None
        self.match_count = 0
        self.exact = self.modeled = False
        self.tolerance = 2
        self.cancel_map = Event()
        self.cancel_pin = Event()
        self.target = None
        self.keep_pin = False
        self.locating = False
        self.sampling = False
        self.after_sample = None
        self.cancel_fit = Event()
        self.square_sums = None
        self.index_requested = False

    def compose(self) -> ComposeResult:
        self.preview = Preview(on_position=self.show_position if self.canvas.size else None)
        with Horizontal():
            yield self.preview
            with VerticalScroll(can_focus=False):
                if self.canvas.size:
                    yield Field(self.position_text(None), id="coordinates", markup=False)
                yield Field(id="view")
                yield Field(id="status")
                yield Field(id="hint")
                yield Field(id="places")
                yield Field(id="pinned")
                yield Field(id="target")
                yield Field(id="recipe")
        yield Static(self.help_text(), markup=False, id="help")

    def sidebar_text(self):
        fields = (self.query_one(f"#{name}").content for name in ("places", "pinned", "target", "recipe"))
        return "\n".join(text for text in fields if text)

    def help_text(self):
        if self.pinned is None:
            mode = "Map OFF   Space start map"
        elif self.pinned != self.target and self.target is not None:
            mode = "Map ON    Space replace  "
        else:
            mode = "Map ON    Space/Esc exit "
        return ("Click/arrows select   +/− sample   Z/X zoom   V 1:1   0 fit   R redraw   Q quit\n"
                f"{mode}   H pin   [ ] tolerance   E exact   M PNG/mix\n"
                "W where is this color used?   N/P next/previous place   Esc clear")

    @work(group="startup")
    async def initialize(self):
        if self.fitter is None:
            self.query_one("#status").update("Preparing palette and color map…")
            root = self.cache_path.parent if self.cache_path else cache_root()
            self.color_index, usage = await asyncio.to_thread(prepare, self.image, root / "images")
            self.fitter = await asyncio.to_thread(RecipeFitter, usage)
        else:
            self.color_index = await asyncio.to_thread(ColorIndex.build, self.image)
        self.cache = await self.database(RecipeCache, self.fitter.palette, self.cache_path)
        if not self.is_running:
            return
        self.query_one("#status").update("")
        if self.pinned is not None:
            self.start_pin()
        if self.pool:
            self.warm_cache()
        if self.target is not None:
            self.cancel_fit = Event()
            await self.solve(self.target, self.cancel_fit)

    def select(self, x, y, side):
        self.query_one("#hint").update("")
        self.sampling = False
        self.after_sample = None
        self.side = max(1, min(side, *self.image.size))
        self.x = max(0, min(x, self.image.width - self.side))
        self.y = max(0, min(y, self.image.height - self.side))
        self.query_one(Preview).request_update()
        if self.square_sums is not None:
            self.set_target(*self.square_sums.sample(self.x, self.y, self.side))
            return
        if self.side >= 64 and not self.index_requested:
            self.index_requested = True
            if (self.image.width + 1) * (self.image.height + 1) * 32 <= 128 * 1024**2:
                self.build_index()
        if self.side >= 256:
            if self.pinned is not None and not self.keep_pin:
                self.action_clear_pin()
            self.sampling = True
            self.target = None
            self.cancel_fit.set()
            self.query_one("#recipe").update("")
            self.query_one("#target").update(f"({self.x}, {self.y})   Sampling {self.side}×{self.side}…")
            self.large_sample(self.x, self.y, self.side)
        else:
            self.set_target(*sample(self.image, self.x, self.y, self.side))

    @work(group="large-sample", exclusive=True)
    async def large_sample(self, x, y, side):
        await asyncio.sleep(.025)
        if (x, y, side) != (self.x, self.y, self.side):
            return
        result = await asyncio.to_thread(sample, self.image, x, y, side)
        if self.is_running and (x, y, side) == (self.x, self.y, self.side):
            self.sampling = False
            self.set_target(*result)
            if self.after_sample:
                action, self.after_sample = self.after_sample, None
                self.query_one("#hint").update("")
                action()

    def set_target(self, rgb, count):
        info = f"Source {self.image.width}×{self.image.height}\n"
        if self.canvas.size:
            info += self.canvas_text() + "\n"
        info += f"({self.x}, {self.y})   {self.side}×{self.side}\n"
        if self.canvas.size:
            info += self.position_text((self.x + self.side / 2, self.y + self.side / 2)) + "\n"
        info += f"{count} painted pixels\n\n"
        self.query_one("#target", Static).update(info + (swatch("Target average", rgb) if count else "No painted pixels"))
        if rgb == self.target:
            return
        self.target = rgb
        if self.pinned is not None:
            if self.keep_pin:
                self.query_one("#help").update(self.help_text())
            elif self.pinned != rgb:
                self.action_clear_pin()
        self.cancel_fit.set()
        if rgb is None or self.cache is None:
            self.query_one("#recipe", Static).update("")
            return
        quick = self.fitter.quick(rgb)
        self.show_recipe(rgb, quick, "Quick mix")
        self.cancel_fit = Event()
        self.run_worker(partial(self.solve, rgb, self.cancel_fit), group="refinement", exclusive=True)

    @work(group="sampling")
    async def build_index(self):
        try:
            self.square_sums = await asyncio.to_thread(SquareSums, self.image)
        except MemoryError:
            pass  # Direct sampling remains available.

    async def solve(self, rgb, cancel):
        cached = await self.database(self.cache.get, rgb)
        if cached is not None:
            if self.is_running and not cancel.is_set():
                self.show_recipe(rgb, cached, "Predicted mix")
            return
        await asyncio.sleep(0.035)
        if not self.is_running or cancel.is_set():
            return
        try:
            result = await asyncio.to_thread(self.fitter.fit, rgb, cancel.is_set)
        except FitCancelled:
            return
        if self.is_running and not cancel.is_set():
            self.show_recipe(rgb, result, "Predicted mix")
            await self.database(self.cache.put, rgb, result)

    def recipe_text(self, rgb, result, label):
        lines = [swatch(label, result.rgb), f"ΔE00 {result.difference:.3f}"]
        if result.rgb == rgb:
            lines.append("Exact modeled match")
        lines.extend(["", "Paint by volume"])
        for i, tenths in zip(self.fitter.palette, result.tenths):
            if tenths:
                lines.append(f"{tenths / 10:.1f}%  {PAINTS[i].name}")
        return "\n".join(lines)

    def show_recipe(self, rgb, result, label):
        self.query_one("#recipe").update("\n" + self.recipe_text(rgb, result, label))

    @property
    def overlay(self):
        return self.matches if self.match_count else None

    def can_pin(self):
        if self.target is None:
            self.query_one("#hint").update("Select a painted pixel first.")
            return False
        return True

    def action_pin(self, keep=True):
        if not self.can_pin():
            return
        self.reset_pin()
        self.pinned = self.target
        self.keep_pin = keep
        self.query_one("#help").update(self.help_text())
        self.update_pin()
        if self.cache:
            self.start_pin()

    def start_pin(self):
        self.cancel_pin = Event()
        self.fit_pin(self.pinned, self.cancel_pin)
        if not self.modeled:
            self.start_map()

    @work(exclusive=True, group="pin")
    async def fit_pin(self, rgb, cancel):
        result = await self.database(self.cache.get, rgb)
        if result is None:
            try:
                result = await asyncio.to_thread(self.fitter.fit, rgb, cancel.is_set)
            except FitCancelled:
                return
            await self.database(self.cache.put, rgb, result)
        if self.is_running and not cancel.is_set():
            self.pin_recipe = result
            self.update_pin()
            if self.modeled:
                self.start_map()

    def reset_pin(self):
        self.cancel_pin.set()
        self.cancel_map.set()
        self.pinned = self.pin_recipe = self.distances = self.matches = None
        self.match_count = 0
        self.keep_pin = self.locating = False
        self.after_sample = None
        self.clear_places()

    def clear_places(self):
        self.places = []
        self.place = self.visited = None
        self.query_one("#places").update("Finding where this color is used…" if self.locating else "")

    def action_clear_pin(self):
        self.reset_pin()
        self.modeled = self.exact = False
        self.query_one("#help").update(self.help_text())
        self.query_one("#hint").update("")
        self.query_one("#pinned").update("")
        self.query_one(Preview).request_update()

    def start_map(self):
        self.cancel_map.set()
        self.cancel_map = Event()
        self.distances = self.matches = None
        self.update_pin()
        if self.color_index and (not self.modeled or self.pin_recipe):
            rgb = self.pin_recipe.rgb if self.modeled else self.pinned
            self.calculate_map(rgb, self.cancel_map)

    @work(exclusive=True, group="distances")
    async def calculate_map(self, rgb, cancel):
        distances = await asyncio.to_thread(self.color_index.distances, rgb, cancel)
        if self.is_running and not cancel.is_set():
            self.distances = distances
            self.refresh_mask()

    def refresh_mask(self):
        self.clear_places()
        if self.distances is None:
            self.update_pin()
        else:
            self.threshold(self.distances, 0 if self.exact else self.tolerance)

    @work(exclusive=True, group="mask")
    async def threshold(self, distances, tolerance):
        hits, count = await asyncio.to_thread(self.color_index.mask, distances, tolerance)
        if self.is_running and distances is self.distances:
            self.matches, self.match_count = hits, count
            self.update_pin()
            self.query_one(Preview).request_update()
            if self.locating:
                places = await asyncio.to_thread(find_places, hits, self.grid_spacing)
                if self.locating and hits is self.matches:
                    self.places = places
                    self.show_places()

    def show_places(self):
        # The pinned color below already reports when there are no matches.
        self.query_one("#places").update(self.places_text() + "\n" if self.places else "")

    def action_where(self):
        if self.sampling:
            self.queue_action(self.action_where, "Finding this color when sampled…")
            return
        # Visiting a place moves the cursor to a slightly different color.
        # Pressing W there closes the search instead of starting another.
        if self.locating and (self.target in (None, self.pinned) or self.visited == (self.x, self.y)):
            self.action_clear_pin()
        elif self.can_pin():
            self.modeled = False
            self.action_pin()
            self.locating = True
            self.clear_places()

    def action_place(self, delta):
        if self.places:
            self.visit(delta)
            self.show_places()
        elif not self.locating:
            self.query_one("#hint").update("Press W first to find where this color is used.")

    def queue_action(self, action, hint):
        """Wait for a large sample. Repeating the same key cancels."""
        self.after_sample = None if self.after_sample == action else action
        self.query_one("#hint").update(hint if self.after_sample else "")

    def update_pin(self):
        reference = "mix" if self.modeled else "PNG"
        label = "exact" if self.exact else f"ΔE00 ≤ {self.tolerance}"
        status = "Finding matches…" if self.matches is None else (
            f"{self.match_count:,} px ({self.match_count / self.color_index.visible:.2%})")
        if self.matches is not None and not self.match_count:
            status = "No matches. Widen with ]"
        color = "#%02x%02x%02x" % self.pinned
        title = "Pinned" if self.keep_pin else "Mapping"
        text = f"{title} [on {color}]  [/] {color}\n{reference} · {label}\n{status}"
        if self.pin_recipe:
            label = "Pinned mix" if self.keep_pin else "Mapped mix"
            text += "\n" + self.recipe_text(self.pinned, self.pin_recipe, label)
        self.query_one("#pinned").update(text + "\n")

    def change_map(self, action, delta=0):
        # A map shortcut may be the first thing the painter presses.
        if self.pinned is None and not self.can_pin():
            return
        if action == "adjust":
            value = max(0, min(100, (0 if self.exact else self.tolerance) + delta))
            self.exact = value == 0
            if value:
                self.tolerance = value
        elif action == "exact":
            self.exact = not self.exact
        elif action == "reference":
            self.modeled = not self.modeled

        if self.pinned is None:
            self.action_pin(keep=False)
            return
        if action == "reference":
            self.start_map()
        else:
            self.refresh_mask()

    def action_adjust(self, delta):
        self.change_map("adjust", delta)

    def action_exact(self):
        self.change_map("exact")

    def action_reference(self):
        self.change_map("reference")

    def action_toggle_map(self):
        if self.sampling:
            self.queue_action(self.action_toggle_map, "Mapping when sampled…")
        elif self.pinned is not None and (self.target is None or self.pinned == self.target):
            self.action_clear_pin()
        else:
            self.modeled = False
            self.action_pin(keep=False)

    def on_unmount(self):
        self.cancel_fit.set()
        self.cancel_map.set()
        self.cancel_pin.set()

    def action_pool(self, delta):
        self.select(self.x, self.y, self.side + delta)


def run_picker(path, renderer="auto", precompute=False, *, canvas=Canvas(), plan=False):
    image = load_image(path)
    if not image.getchannel("A").getbbox():
        raise ValueError("The PNG is fully transparent.")
    compact = renderer == "compact"
    if not compact:
        # Probe the client terminal before Textual takes over stdin, including over SSH.
        from textual_image.widget import get_cell_size
        get_cell_size()
    app = Picker
    if plan:
        from .guide import Guide as app
    app(image, canvas=canvas, low_bandwidth=compact, precompute=precompute).run()
