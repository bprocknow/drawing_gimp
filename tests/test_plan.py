from contextlib import redirect_stderr
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from paintlist.__main__ import main
from paintlist.analysis import mix_rgb, volume
from paintlist.catalog import PAINTS
from paintlist.desktop import DesktopPreview
from paintlist.guide import Guide
from paintlist.plan import Canvas, Progress, additions, analyze, plan_steps
from paintlist.preview import Preview, SixelCanvas
from paintlist.recipe import Recipe, RecipeFitter
from paintlist.render import Frames


def sample_image():
    image = Image.new("RGBA", (9, 1), "red")
    for x in (0, 1, 2):
        image.putpixel((x, 0), (0, 0, 255, 255))
    image.putpixel((4, 0), (0, 0, 0, 128))
    image.putpixel((6, 0), (0, 0, 0, 0))
    return image


def fitter():
    return RecipeFitter(np.array([1, 1, 1, 1] + [0] * (len(PAINTS) - 4)))


def recipes():
    # C003 needs half of C002, which requires half of C001.
    return [Recipe(np.array(row), (0, 0, 0), 0) for row in
            ((500, 500, 0, 0), (250, 250, 500, 0), (125, 125, 250, 500))]


class PlanTests(unittest.TestCase):
    def test_cli(self):
        with (patch("sys.argv", ["paintlist", "image.png", "--tui", "--plan",
                                 "--canvas", "24x18", "--unit", "in", "--style", "thin"]),
              patch("paintlist.picker.run_picker") as run):
            main()
            self.assertEqual(run.call_args.kwargs, {"canvas": Canvas((24, 18), "in", "thin"), "plan": True})
        for args in [["--plan"], ["--tui", "--canvas", "0x1"], ["--tui", "--plan", "--canvas", "0x1"],
                     ["--tui", "--plan", "--colors-only"]]:
            with (patch("sys.argv", ["paintlist", "image.png", *args]),
                  redirect_stderr(io.StringIO()), self.assertRaises(SystemExit)):
                main()

    def test_grid_cli(self):
        args = ["paintlist", "--canvas", "24x18", "--tui", "--plan", "image.png"]
        for units, expected in [([], "in"), (["--unit", "inch"], "in"), (["--unit", "cm"], "cm")]:
            with (patch("sys.argv", args + units + ["--grid", "0.5x1"]),
                  patch("paintlist.picker.run_picker") as run):
                main()
                self.assertEqual(run.call_args.kwargs["canvas"], Canvas((24, 18), expected, grid=(.5, 1)))
        with (patch("sys.argv", [a for a in args if a != "--plan"] + ["--grid", "1x1"]),
              patch("paintlist.picker.run_picker") as run):
            main()
            self.assertEqual(run.call_args.kwargs, {"canvas": Canvas((24, 18), grid=(1, 1)), "plan": False})
        for argv in [args + ["--grid", value] for value in ("0x1", "1x-2", "1", "infx1")] + [
            ["paintlist", "image.png", "--tui", "--plan", "--grid", "1x1"],
            ["paintlist", "image.png", "--tui", "--grid", "1x1"],
            ["paintlist", "image.png", "--canvas", "24x18", "--grid", "1x1"],
        ]:
            with (patch("sys.argv", argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit)):
                main()

    def test_grid_on_cropped_and_highlighted_views(self):
        image = Image.new("RGBA", (100, 80), "white")
        frames = Frames(image, grid_spacing=(25, 12.5))
        box = (20, 10, 80, 70)
        size = (160, 140)
        expected = np.zeros((140, 160), dtype=bool)
        expected[:, [10, 60, 110]] = True
        expected[[5, 30, 55, 80, 105, 130], :] = True
        for mask in (None, np.ones((80, 100), dtype=bool), None):
            plain = Frames(image).render(box, size, mask)
            gridded = frames.render(box, size, mask)
            changed = np.any(np.asarray(plain) != np.asarray(gridded), axis=2)
            np.testing.assert_array_equal(changed, expected)
        self.assertEqual(frames.base(box, size).getpixel((10, 5)), (255, 255, 255))

    def test_partition(self):
        image = sample_image()
        canvas = Canvas((24, 18))
        shades = analyze(image, canvas, fitter())
        np.testing.assert_equal(shades.labels, [[2, 2, 2, 1, 3, 1, 0, 1, 1]])
        np.testing.assert_equal(shades.counts, [4, 3, 1])
        self.assertEqual(shades.targets[2], (127, 127, 127))
        self.assertAlmostEqual(shades.total, volume(24, 18, "in", "standard", 8/9))
        self.assertEqual(shades.identity, analyze(image, Canvas((60.96, 45.72), "cm"), fitter()).identity)
        self.assertEqual(shades.identity, analyze(image, Canvas((24, 18), grid=(1, 1)), fitter()).identity)
        self.assertNotEqual(shades.identity, analyze(image, Canvas(), fitter()).identity)

    def test_whole_image(self):
        with self.assertRaises(ValueError):
            analyze(Image.new("RGBA", (2, 1)), Canvas())
        image = Image.new("RGBA", (2, 1), "white")
        shades = analyze(image, Canvas())
        single = plan_steps(shades, [shades.fitter.fit(shades.targets[0])])
        self.assertEqual(single[1].batch, 100)
        self.assertEqual(single[1].reserve, 0)
        self.assertEqual(single[1].source, None)
        image.putpixel((0, 0), (25, 35, 45, 255))
        one = analyze(image, Canvas())
        two = analyze(image, Canvas())
        self.assertEqual(one.targets, two.targets)
        np.testing.assert_equal(one.labels, two.labels)

    def test_reserves_and_inventory(self):
        shades = analyze(sample_image(), Canvas(), fitter())
        steps = plan_steps(shades, recipes())
        a, b, c = steps.values()
        self.assertEqual([a.source, b.source, c.source], [None, 1, 2])
        self.assertEqual(c.batch, 12.5)
        self.assertEqual(b.batch, 43.75)
        self.assertEqual(a.reserve, 21.875)
        self.assertEqual(sum(s.batch * additions(steps, s).sum() for s in steps.values()), 100)
        state = Progress(2, {1})
        self.assertEqual(state.remaining(a), a.reserve)
        state.done.add(2)
        self.assertEqual(state.remaining(a), 0)
        self.assertEqual(state.remaining(b), b.reserve)
        state.base.add(2)
        self.assertEqual(state.remaining(a), a.reserve)
        state.done.remove(1)
        self.assertEqual(state.remaining(a), 0)

    def test_mixes_preserve_pigment_shares(self):
        shades = analyze(sample_image(), Canvas(), fitter())
        rows = recipes()
        rows[0].tenths[:] = [333, 667, 0, 0]
        rows[2].tenths[:] = [1, 1, 0, 998]
        steps = plan_steps(shades, rows)
        self.assertAlmostEqual(steps[2].fraction, .374)
        self.assertIsNone(steps[3].source)
        actual = {}
        for i, step in steps.items():
            fresh = additions(steps, step)
            self.assertTrue((fresh >= 0).all())
            actual[i] = fresh + (actual[step.source] * step.fraction if step.source else 0)
            base = additions(steps, step, base=True)
            np.testing.assert_allclose(actual[i], base)
            shares = np.zeros((2, len(PAINTS)))
            shares[:, shades.fitter.palette] = [actual[i], base]
            rgb = mix_rgb(shares)
            np.testing.assert_allclose(rgb[0], rgb[1])


class GuideTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name) / "recipes.db"
        env = patch.dict(os.environ, XDG_STATE_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)

    def guide(self, compact=True):
        fit = fitter()
        fit.fit = unittest.mock.Mock(side_effect=recipes())
        return Guide(sample_image(), fit, self.cache, low_bandwidth=compact, canvas=Canvas((24, 18)))

    async def test_desktop_grid_and_highlights(self):
        from textual_image.renderable import HalfcellImage

        image = Image.new("RGBA", (480, 360), "red")
        window = unittest.mock.Mock(size=(320, 240))
        with (patch("textual_image.renderable.Image", HalfcellImage),
              patch("paintlist.preview.open_preview", return_value=window)):
            app = Guide(image, fitter(), self.cache, canvas=Canvas((24, 18), grid=(1, 1)))
            async with app.run_test() as pilot:
                await app.workers.wait_for_complete()
                # Startup schedules a separate worker for the first shade.
                await pilot.pause()
                await app.workers.wait_for_complete()
                frame = window.show.call_args.args[0]
                self.assertEqual(frame.size, (320, 240))
                self.assertEqual(frame.getpixel((0, 0)), (255, 210, 32))
                preview = app.query_one(Preview)
                window.x, window.y = 0, 0
                window.photo.width.return_value, window.photo.height.return_value = frame.size
                preview.track(100, 50, desktop=True)
                self.assertEqual(app.query_one("#coordinates").content, "X 7.54   Y 3.79 in")
                window.sidebar.update.assert_called_with("coordinates", "X 7.54   Y 3.79 in")
                window.update_title.assert_called_with("X 7.54   Y 3.79 in")
                self.assertEqual((app.x, app.y), (0, 0))
                await pilot.press("space")
                await app.workers.wait_for_complete()
                frame = window.show.call_args.args[0]
                self.assertEqual(frame.getpixel((0, 0)), (255, 0, 0))
                lines = np.any(np.asarray(frame)[0] != (255, 0, 0), axis=1)
                np.testing.assert_array_equal(np.flatnonzero(lines), np.rint(np.arange(1, 24) * 320 / 24))
            window.close.assert_called_once()

    async def test_desktop_sidebar(self):
        from textual_image.renderable import HalfcellImage

        try:
            import tkinter as tk
            from PIL import _imagingtk
        except ImportError:
            self.skipTest("Tk image support unavailable")
        try:
            root = tk.Tk()
        except tk.TclError:
            self.skipTest("No local display")
        root.withdraw()
        with (patch("textual_image.renderable.Image", HalfcellImage),
              patch("paintlist.preview.open_preview", lambda preview: DesktopPreview(preview, root))):
            app = self.guide(False)
            async with app.run_test() as pilot:
                await app.workers.wait_for_complete()
                await pilot.pause()
                window = app.query_one(Preview).window
                sidebar = window.sidebar
                self.assertIn("C001", sidebar.info.get("1.0", "end"))
                self.assertEqual(sidebar.labels["view"]["text"], "Desktop · Fit")
                window.motion(SimpleNamespace(x=window.x + 5, y=window.y + 5))
                coordinates = sidebar.labels["coordinates"]
                self.assertEqual(coordinates["text"], app.query_one("#coordinates").content)
                self.assertNotIn("—", coordinates["text"])
                window.leave(None)
                self.assertEqual(coordinates["text"], "X —   Y — in")

                def buttons(parent):
                    for child in parent.winfo_children():
                        if isinstance(child, tk.Button):
                            yield child["text"], child
                        yield from buttons(child)

                controls = dict(buttons(root))
                controls["Next"].invoke()
                await pilot.pause()
                self.assertEqual(app.step.number, 2)
                self.assertIn("C002", sidebar.info.get("1.0", "end"))
                controls["Highlight"].invoke()
                await pilot.pause()
                self.assertEqual(sidebar.labels["message"]["text"], "Highlight off")
                controls["Where used"].invoke()
                await pilot.pause()
                self.assertIn("Where C00", sidebar.info.get("1.0", "end"))
                await pilot.press("l")
                self.assertIn("All shades", sidebar.info.get("1.0", "end"))
                app.query_one(Preview).close_window()
                await pilot.press("escape", "p")
                self.assertEqual(app.step.number, 1)
                self.assertIn("C001", app.query_one("#info").content)

    async def test_canvas_hover_and_zoom(self):
        image = Image.new("RGBA", (240, 180), "red")
        app = Guide(image, fitter(), self.cache, low_bandwidth=True, canvas=Canvas((32, 24), "cm"))
        async with app.run_test(size=(120, 48)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            preview = app.query_one(Preview)
            label = app.query_one("#coordinates")
            frame = preview.base_frame
            await pilot.hover(Preview, offset=(60, 27))
            self.assertEqual(label.content, "X 24.20   Y 22.00 cm")
            self.assertEqual((app.x, app.y), (0, 0))
            self.assertIs(preview.base_frame, frame)
            await pilot.hover(Preview, offset=(60, 31))  # Below the fitted image.
            self.assertEqual(label.content, "X —   Y — cm")
            await pilot.click(Preview, offset=(60, 27))
            await pilot.press("z")
            await app.workers.wait_for_complete()
            self.assertEqual(label.content, "X 28.10   Y 17.40 cm")
            await pilot.hover("#view")
            self.assertEqual(label.content, "X —   Y — cm")

    async def test_one_inch_grid(self):
        image = Image.new("RGBA", (240, 180), "red")
        app = Guide(image, fitter(), self.cache, low_bandwidth=True, canvas=Canvas((24, 18), grid=(1, 1)))
        async with app.run_test(size=(160, 48)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.press("space")
            await app.workers.wait_for_complete()
            preview = app.query_one(Preview)
            frame = np.asarray(preview.base_frame)
            lines = np.any(frame != (255, 0, 0), axis=2)
            np.testing.assert_array_equal(np.flatnonzero(lines[0]), np.rint(np.arange(1, 24) * frame.shape[1] / 24))
            np.testing.assert_array_equal(np.flatnonzero(lines[:, 0]), np.rint(np.arange(1, 18) * frame.shape[0] / 18))
            self.assertIn("Grid 1 × 1 in", app.step_text())

    async def test_navigation_and_resume(self):
        app = self.guide()
        async with app.run_test() as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            self.assertLess(app.query_one("#info").region.x, 80)
            np.testing.assert_equal(app.overlay, app.labels == 1)
            self.assertIn("Save", app.step_text())
            await pilot.press("n", "enter")
            self.assertFalse(app.progress.done)  # Need C001 first.
            await pilot.press("p", "enter", "i")
            self.assertIn("C001", app.panel_text())
            await pilot.press("escape", "b", "enter", "p", "c")
            self.assertEqual(app.progress, Progress(2, {1, 2}, {2}))
            np.testing.assert_equal(app.overlay, (app.labels == 1) | (app.labels == 2))
            await pilot.press("space")
            self.assertIsNone(app.overlay)
        app = self.guide()
        async with app.run_test() as pilot:
            await app.workers.wait_for_complete()
            self.assertEqual(app.progress, Progress(2, {1, 2}, {2}))
            self.assertIn("Base paints only", app.step_text())
            await pilot.press("u", "enter")
            self.assertEqual(app.progress, Progress(3, {1, 2}, set()))
            self.assertEqual(app.progress.remaining(app.steps[1]), 0)
            await pilot.press("l", "g", "0", "1", "enter", "z")
            self.assertEqual(app.step.number, 1)
            self.assertEqual(app.zoom, 2)
            await pilot.press("0", "n", "n", "enter")
            self.assertIn("Painting complete", app.step_text())
            self.assertEqual(app.zoom, 1)
            self.assertEqual(app.progress.done, {1, 2, 3})

    async def test_graphics_overlays(self):
        from textual_image.renderable import SixelImage, TGPImage
        for renderer, name in [(SixelImage, "Sixel"), (TGPImage, "Kitty")]:
            with (patch("textual_image.renderable.Image", renderer),
                  patch("textual_image.widget.get_cell_size", return_value=(4, 8)),
                  patch.object(SixelCanvas, "present")):
                app = self.guide(False)
                async with app.run_test() as pilot:
                    await app.workers.wait_for_complete()
                    await pilot.press("g", "2", "enter")
                    await app.workers.wait_for_complete()
                    view = app.query_one(Preview)
                    self.assertEqual(view.backend, name)
                    np.testing.assert_equal(view.displayed_mask, app.labels == 2)
                    # The last Sixel row covers only the last two pixels of the frame.
                    await pilot.hover("#bitmap", offset=(0, view.viewport[5] - 1))
                    expected = "X 0.30   Y 17.00 in" if view.sixel else "X 0.29   Y 13.50 in"
                    self.assertEqual(app.query_one("#coordinates").content, expected)
