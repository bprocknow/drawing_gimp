"""Interactive, resumable painting guide using the picker's image renderers."""
import asyncio

import numpy as np
from textual import work
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Static

from .cache import RecipeCache
from .catalog import PAINTS
from .mapping import ColorIndex
from .picker import ImageApp
from .plan import Canvas, Progress, additions, analyze, plan_steps, state_path
from .preview import Preview


def chip(rgb):
    color = "#%02X%02X%02X" % rgb
    return f"[on {color}]    [/] {color}"


def percent(value):
    return f"{value * 100:.4f}".rstrip("0").rstrip(".") + "%"


class GuideField(Static):
    """Send the same guide updates to the terminal and the optional desktop sidebar."""

    def update(self, content="", **kwargs):
        super().update(content, **kwargs)
        window = self.app.preview.window
        if window:
            window.sidebar.update(self.id, content)


class Guide(ImageApp):
    CSS = ImageApp.CSS + """
    VerticalScroll { min-width: 39; }
    #coordinates { dock: top; height: 1; color: #40beff; }
    #warning { color: $warning; }
    #message { color: $warning; height: auto; }
    """
    BINDINGS = [Binding(key, action, priority=True) for key, action in (
        ("n,N", "guide('next')"), ("p,P", "guide('previous')"),
        ("enter", "guide('done')"), ("u,U", "guide('undo')"),
        ("b,B", "guide('base')"), ("l,L", "guide('list')"), ("i,I", "guide('inventory')"),
        ("space", "guide('highlight')"), ("c,C", "guide('completed')"),
        ("g,G", "guide('jump')"), ("escape", "guide('cancel')"),
        ("pageup", "page(-1)"), ("pagedown", "page(1)"),
    )]

    def __init__(self, *args, canvas=Canvas(), **kwargs):
        super().__init__(*args, **kwargs)
        self.canvas = canvas
        if canvas.grid:
            self.grid_spacing = tuple(step / length * pixels for step, length, pixels
                                      in zip(canvas.grid, canvas.size, self.image.size))
        self.steps = {}
        self.progress = Progress()
        self.overlay = None
        self.layer = "shade"
        self.panel = "step"
        self.jump = None
        self.base = False

    def compose(self):
        self.preview = Preview(guide=True, on_position=self.show_position if self.canvas.size else None)
        with Horizontal():
            yield self.preview
            with VerticalScroll(can_focus=False):
                if self.canvas.size:
                    yield GuideField(self.position_text(None), id="coordinates", markup=False)
                yield GuideField(id="view")
                yield GuideField(id="status")
                yield GuideField(id="warning", markup=False)
                yield GuideField(id="info")
        yield GuideField(id="message", markup=False)
        yield Static("P/N back/next   Enter done   U undo   G go to   B base/mix   L list   I stock\n"
                     "Space mark   C completed   PgUp/Dn scroll   Z/X zoom   0 fit   R redraw   Q quit",
                     markup=False, id="help")

    def position_text(self, point):
        if point is None:
            return f"X —   Y — {self.canvas.unit}"
        x, y = point
        width, height = self.canvas.size
        return f"X {x / self.image.width * width:.2f}   Y {y / self.image.height * height:.2f} {self.canvas.unit}"

    def show_position(self, point):
        text = self.position_text(point)
        label = self.query_one("#coordinates")
        if label.content != text:
            label.update(text, layout=False)
        return text

    def select(self, x, y, side):
        self.x = max(0, min(x, self.image.width - 1))
        self.y = max(0, min(y, self.image.height - 1))
        self.query_one(Preview).request_update()

    @work(group="startup")
    async def initialize(self):
        status = self.query_one("#status")
        self.query_one("#warning").display = False
        status.update("Finding shades and base paints…")
        shades = await asyncio.to_thread(analyze, self.image, self.canvas, self.fitter)
        self.fitter = shades.fitter
        self.labels = shades.labels
        self.painted_pixels = int(shades.counts.sum())
        self.cache = await self.database(RecipeCache, self.fitter.palette, self.cache_path)
        recipes = []
        for i, rgb in enumerate(shades.targets):
            if not self.is_running:
                return
            if i % 10 == 0:
                status.update(f"Planning mixes and reserves… {i}/{len(shades.targets)}")
            recipe = await self.database(self.cache.get, rgb)
            if recipe is None:
                recipe = await asyncio.to_thread(self.fitter.fit, rgb)
                await self.database(self.cache.put, rgb, recipe)
            recipes.append(recipe)
        self.steps = await asyncio.to_thread(plan_steps, shades, recipes)
        self.path = state_path(shades, self.cache.namespace)
        try:
            self.progress = Progress.load(self.path, self.steps)
        except (ValueError, OSError):
            self.query_one("#warning").display = True
            self.query_one("#warning").update("Could not load progress. Starting at C001.")
        status.update("")
        status.display = self.pool is not None
        self.base = self.progress.current in self.progress.base
        self.display_step()
        if self.pool:
            self.color_index = await asyncio.to_thread(ColorIndex.build, self.image)
            self.warm_cache()

    @property
    def step(self):
        return self.steps[self.progress.current]

    def step_text(self):
        step = self.step
        amount = self.canvas.amount
        done = self.progress.done
        area = sum(self.steps[i].pixels for i in done) / self.painted_pixels
        lines = []
        if self.canvas.size:
            w, h = self.canvas.size
            lines.append(f"{w:g} × {h:g} {self.canvas.unit} · {self.canvas.style}")
            if self.canvas.grid:
                dx, dy = self.canvas.grid
                lines.append(f"Grid {dx:g} × {dy:g} {self.canvas.unit}")
        else:
            lines.append("Whole painting = 100 parts")
        lines += [f"Step {step.number}/{len(self.steps)} · {len(done)} done · {area:.2%}",
                  f"[bold]{step.label} · {step.name}[/]" + (" ✓" if step.number in done else ""),
                  f"{chip(step.rgb)}  {step.pixels:,} px · {percent(step.pixels / self.painted_pixels)}",
                  "", f"[bold]Prepare {amount(step.batch)}[/]"]
        if step.source and not self.base:
            source = self.steps[step.source]
            lines.append(f"{amount(source.uses[step.number])}  {percent(step.fraction)}  {source.label} {source.name}")
            if step.source not in done:
                lines.append(f"[yellow]Need {source.label} first or B for tubes[/]")
        elif step.source:
            lines.append("Base paints only")
        for idx, share in zip(self.fitter.palette, additions(self.steps, step, self.base)):
            if share:
                lines.append(f"{amount(step.batch * share)}  {percent(share)}  {PAINTS[idx].name}")
        lines += ["", f"Paint now  [bold]{amount(step.paint)}[/]"]
        if step.uses:
            lines.append(f"Save [bold]{amount(step.reserve)}[/] as [bold]{step.label}[/]")
            lines.extend(f"  → {self.steps[i].label}  {amount(qty)}" for i, qty in step.uses.items())
        else:
            lines.append("No reserve needed")
        lines += ["", f"Mix {chip(step.recipe.rgb)}  ΔE00 {step.recipe.difference:.2f}"]
        if step.number < len(self.steps):
            nxt = self.steps[step.number + 1]
            lines.append(f"Next {nxt.label} {chip(nxt.rgb)} {nxt.name}")
        if len(done) == len(self.steps):
            lines.insert(0, "[bold green]Painting complete[/]")
        return "\n".join(lines)

    def panel_text(self):
        if self.panel == "step":
            return self.step_text()
        if self.panel == "list":
            lines = ["[bold]All shades · G to jump[/]"]
            for i, s in self.steps.items():
                marker = ">" if i == self.progress.current else " "
                tick = "✓" if i in self.progress.done else " "
                lines.append(f"{marker}{tick} {s.label} {chip(s.rgb)} {percent(s.pixels / self.painted_pixels)} {s.name}")
        else:
            lines = ["[bold]Estimated stock[/]"]
            for i, s in self.steps.items():
                left = self.progress.remaining(s)
                if left:
                    lines.append(f"{s.label} {chip(s.rgb)} {self.canvas.amount(left)}")
                    future = [self.steps[j].label for j in s.uses if j not in self.progress.done]
                    lines.append("  → " + (", ".join(future) or "Surplus"))
            if len(lines) == 1:
                lines.append("No stored mixes yet")
        return "\n".join(lines)

    def display_step(self):
        self.query_one("#info").update(self.panel_text())
        self.query_one(VerticalScroll).scroll_home(animate=False)
        message = {"shade": "", "off": "Highlight off", "completed": "Gold shows completed areas"}[self.layer]
        if self.panel != "step":
            message = "Esc returns to the recipe"
        self.query_one("#message").update(message)
        self.update_layer()

    @work(group="overlay", exclusive=True)
    async def update_layer(self):
        mask = None
        if self.layer == "shade":
            mask = await asyncio.to_thread(np.equal, self.labels, self.progress.current)
        elif self.layer == "completed":
            selected = np.zeros(len(self.steps) + 1, dtype=bool)
            selected[list(self.progress.done)] = True
            mask = await asyncio.to_thread(selected.__getitem__, self.labels)
        self.overlay = mask
        self.query_one(Preview).request_update()

    def action_page(self, direction):
        scroll = self.query_one(VerticalScroll)
        scroll.scroll_relative(y=direction * max(1, scroll.size.height - 1), animate=False)
        if self.preview.window:
            self.preview.window.sidebar.info.yview_scroll(direction, "pages")

    def action_reset_zoom(self):
        if self.jump is not None:
            self.jump_digit("0")
        else:
            super().action_reset_zoom()

    def jump_digit(self, char):
        self.jump = (self.jump + char)[:5]
        self.query_one("#message").update(f"Step 1–{len(self.steps)}  {self.jump}   Enter go   Esc cancel")

    def on_key(self, event):
        if self.jump is not None:
            if event.key == "backspace":
                self.jump = self.jump[:-1]
                self.jump_digit("")
            elif event.character and event.character in "123456789":
                self.jump_digit(event.character)

    def action_guide(self, command):
        if not self.steps:
            return
        progress = self.progress
        current = progress.current
        number = current
        message = self.query_one("#message")
        if command == "cancel":
            self.jump = None
            self.panel = "step"
        elif self.jump is not None:
            if command != "done":
                return
            number = int(self.jump or 0)
            if number not in self.steps:
                self.jump = ""
                self.jump_digit("")
                return
            self.jump = None
        elif command == "jump":
            self.jump = ""
            self.jump_digit("")
            return
        elif command in ("list", "inventory"):
            self.panel = "step" if self.panel == command else command
        elif command in ("highlight", "completed"):
            toggle = "off" if command == "highlight" else "completed"
            self.layer = "shade" if self.layer == toggle else toggle
        elif command in ("next", "previous"):
            number += 1 if command == "next" else -1
            number = min(len(self.steps), max(1, number))
        elif self.panel != "step":
            self.panel = "step"
            self.display_step()
            return
        elif command == "base":
            if self.step.source:
                self.base = not self.base
        elif command == "undo":
            progress.done.discard(current)
            progress.base.discard(current)
        elif command == "done":
            if current not in progress.done:
                if self.step.source and not self.base and self.step.source not in progress.done:
                    message.update(f"Prepare C{self.step.source:03} first or press B to mix from tubes.")
                    return
                progress.done.add(current)
                if self.base:
                    progress.base.add(current)
            number = min(len(self.steps), current + 1)
        if number != current or command in ("done", "undo", "next", "previous"):
            progress.current = number
            self.panel = "step"
            self.layer = "shade"
            self.base = number in progress.base
            try:
                progress.save(self.path)
                self.query_one("#warning").update("")
                self.query_one("#warning").display = False
            except OSError:
                self.query_one("#warning").display = True
                self.query_one("#warning").update("Progress not saved. Check state directory permissions.")
        self.display_step()
