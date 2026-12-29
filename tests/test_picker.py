from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from paintlist.analysis import mix_rgb
from paintlist.catalog import PAINTS
from paintlist.desktop import DesktopPreview, open_preview
from paintlist.picker import Picker, Preview, sample
from paintlist.recipe import RecipeFitter
from paintlist.preview import RowGuide, SixelCanvas
from paintlist.render import Frames
from paintlist.sixel import encode_view


class PickerTests(unittest.IsolatedAsyncioTestCase):
    def test_no_desktop_over_ssh_or_in_multiplexer(self):
        preview = Mock()
        preview.app.is_headless = False
        for name in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY", "TMUX", "STY"):
            with self.subTest(name=name), patch.dict("os.environ", {name: "test", "DISPLAY": ":0"}, clear=True):
                self.assertIsNone(open_preview(preview))

    async def test_desktop_fit_and_navigation(self):
        from textual_image.renderable import HalfcellImage

        image = Image.new("RGBA", (900, 600), "navy")
        image.putpixel((450, 300), (255, 0, 0, 255))
        window = Mock(size=(600, 480))
        with (tempfile.TemporaryDirectory() as tmp,
              patch("textual_image.renderable.Image", HalfcellImage),
              patch("paintlist.preview.open_preview", return_value=window)):
            app = Picker(image, RecipeFitter(np.eye(len(PAINTS))[0]), Path(tmp) / "db")
            async with app.run_test(size=(100, 32)) as pilot:
                preview = app.query_one(Preview)
                await app.workers.wait_for_complete()
                self.assertEqual(preview.view_label, "Desktop · Fit")
                self.assertEqual(preview.viewport[:4], (0, 0, *image.size))
                self.assertEqual(window.show.call_args.args[0].size, (600, 400))
                self.assertEqual(preview.base_frame.size, (66, 44))
                window.size = (750, 600)
                preview.request_update()
                await pilot.pause()
                await app.workers.wait_for_complete()
                self.assertEqual(window.show.call_args.args[0].size, (750, 500))
                window.preview = preview
                window.x, window.y = 0, 50
                window.photo.width.return_value = 750
                window.photo.height.return_value = 500
                DesktopPreview.click(window, SimpleNamespace(x=375, y=10))
                self.assertEqual((app.x, app.y), (0, 0))
                DesktopPreview.click(window, SimpleNamespace(x=375, y=300))
                self.assertEqual((app.x, app.y), (450, 300))
                self.assertEqual(app.target, (255, 0, 0))
                await pilot.press("v")
                await app.workers.wait_for_complete()
                frame = window.show.call_args.args[0]
                self.assertEqual(preview.viewport[:4], (75, 0, 750, 600))
                self.assertEqual(frame.size, (750, 600))
                self.assertEqual(frame.getpixel((375, 300)), app.target)
                await pilot.press("0", "e")
                await app.workers.wait_for_complete()
                self.assertEqual(window.show.call_args.args[0].getpixel((375, 250)), (255, 210, 32))
                preview.close_window()
                await pilot.pause()
                await app.workers.wait_for_complete()
                self.assertEqual(preview.view_label, "Text · Fit")
                self.assertEqual(app.target, (255, 0, 0))
            window.close.assert_called_once()

    def test_average(self):
        image = Image.new("RGBA", (3, 3), "red")
        image.putpixel((0, 0), (0, 0, 0, 0))
        image.putpixel((1, 1), (0, 0, 0, 128))
        self.assertEqual(sample(image, 0, 0, 1), (None, 0))
        self.assertEqual(sample(image, 0, 0, 2), ((212, 42, 42), 3))
        self.assertEqual(sample(image, 0, 0, 3), ((239, 16, 16), 8))

    def test_recipe(self):
        shares = np.zeros((1, len(PAINTS)))
        shares[0, [0, 3]] = [0.311, 0.689]
        target = np.rint(mix_rgb(shares)[0] * 255)
        fitter = RecipeFitter(shares[0])
        recipe = fitter.fit(target)
        self.assertLess(recipe.difference, 0.5)
        self.assertEqual(recipe.tenths.sum(), 1000)
        shares[0, fitter.palette] = recipe.tenths / 1000
        np.testing.assert_equal(recipe.rgb, np.rint(mix_rgb(shares)[0] * 255))
        self.assertEqual(fitter.fit(PAINTS[3].rgb).rgb, PAINTS[3].rgb)
        self.assertGreater(fitter.fit((0, 255, 0)).difference, 1)

    async def test_navigation(self):
        image = Image.new("RGBA", (10, 10), PAINTS[0].rgb)
        image.putpixel((9, 9), (0, 0, 0, 0))
        usage = np.eye(len(PAINTS))[0]
        with_cache = tempfile.TemporaryDirectory()
        self.addCleanup(with_cache.cleanup)
        app = Picker(image, RecipeFitter(usage), Path(with_cache.name) / "recipes.db")
        async with app.run_test() as pilot:
            await pilot.press("plus", "right", "down", "z")
            self.assertEqual((app.x, app.y, app.side, app.zoom), (1, 1, 2, 2))
            await pilot.resize_terminal(90, 30)
            left, top, w, h, cols, rows = app.query_one(Preview).geometry()
            await pilot.click(Preview, offset=(cols - 1, rows - 1))
            self.assertEqual(app.x, min(8, left + (2 * cols - 1) * w // (2 * cols)))
            app.select(9, 9, 2)
            self.assertEqual((app.x, app.y), (8, 8))
            await app.workers.wait_for_complete()
            self.assertIn("Exact modeled match", str(app.query_one("#recipe").content))
            app.select(0, 0, 1)
            app.select(9, 9, 1)
            await app.workers.wait_for_complete()
            self.assertEqual(str(app.query_one("#recipe").content), "")

    async def test_zoom_fit_and_resize(self):
        data = np.random.default_rng(12).integers(0, 256, (119, 221, 3), dtype=np.uint8)
        image = Image.fromarray(data).convert("RGBA")
        fitter = RecipeFitter(np.eye(len(PAINTS))[0])
        with tempfile.TemporaryDirectory() as tmp:
            app = Picker(image, fitter, Path(tmp) / "db", low_bandwidth=True)
            async with app.run_test() as pilot:
                preview = app.query_one(Preview)
                await app.workers.wait_for_complete()
                app.select(220, 118, 1)
                await pilot.press("z")
                for size in [(90, 32), (120, 44)]:
                    await pilot.resize_terminal(*size)
                    await pilot.pause()
                    await app.workers.wait_for_complete()
                    x, y, w, h, cols, rows = preview.viewport
                    self.assertLess(w, image.width)
                    self.assertEqual(preview.base_frame.size, (cols, rows * 2))
                    self.assertEqual((x + w, y + h), image.size)
                    self.assertEqual(app.target, tuple(data[-1, -1]))
                await pilot.press("0")
                self.assertEqual(app.zoom, 1)
                self.assertEqual(preview.viewport[:4], (0, 0, *image.size))
                self.assertEqual(app.target, tuple(data[-1, -1]))

    def test_large_sixel_stays_one_complete_image_in_tmux(self):
        data = np.random.default_rng(1).integers(0, 256, (80, 171, 3), dtype=np.uint8)
        frames = Frames(Image.fromarray(data).convert("RGBA"))
        args = frames, (0, 0, 171, 80), (171, 80), None, (171, 85), (2, 3)
        with patch("paintlist.sixel._MAX_SEQUENCE", 24000):
            with patch.dict("os.environ", TMUX=""):
                original, direct = encode_view(*args)
            with patch.dict("os.environ", TMUX="test"):
                frame, encoded = encode_view(*args)
        self.assertGreater(len(direct), 24000)
        self.assertNotIn("\x1b[X", direct)
        self.assertIs(frame, original)
        self.assertLess(len(encoded), 24000)
        self.assertTrue(encoded.startswith("\x1b[4;3H\x1b[X\x1bP"))
        self.assertIn('"1;1;171;85#', encoded)
        self.assertEqual(encoded.count("\x1bP"), 1)
        self.assertEqual(encoded.count("\x1b\\"), 1)

    async def test_tmux_avoids_synchronized_redraws_only_for_sixel(self):
        from textual.messages import TerminalSupportsSynchronizedOutput
        from textual_image.renderable import SixelImage

        with (patch.dict("os.environ", TMUX="test"),
              patch("textual_image.renderable.Image", SixelImage)):
            app = Picker(Image.new("RGBA", (2, 2), "red"))
            self.addCleanup(app.io.shutdown)
            message = TerminalSupportsSynchronizedOutput()
            with patch.object(message, "prevent_default") as prevent:
                app.on_terminal_supports_synchronized_output(message)
                prevent.assert_called_once()
                app.low_bandwidth = True
                app.on_terminal_supports_synchronized_output(message)
                prevent.assert_called_once()

    async def test_sixel_hover_zoom_and_reset(self):
        from textual_image.renderable import SixelImage

        image = Image.new("RGBA", (400, 120), "red")
        fitter = RecipeFitter(np.eye(len(PAINTS))[0])
        with (tempfile.TemporaryDirectory() as tmp,
              patch("textual_image.renderable.Image", SixelImage),
              patch("textual_image.widget.get_cell_size", return_value=(4, 8)),
              patch.object(SixelCanvas, "present") as present):
            app = Picker(image, fitter, Path(tmp) / "db")
            async with app.run_test(size=(100, 32)) as pilot:
                preview = app.query_one(Preview)
                await app.workers.wait_for_complete()
                self.assertEqual(preview.viewport[:4], (0, 0, *image.size))
                self.assertEqual(present.call_count, 1)
                first = present.call_args.args[0]
                header = f'"1;1;{preview.pane().width * 4};{preview.pane().height * 8}'
                self.assertIn(header, first)
                for offset in [(2, 3), (15, 10), (8, 25)]:
                    await pilot.hover(SixelCanvas, offset=offset)
                self.assertEqual(present.call_count, 1)
                await pilot.press("z")
                await pilot.pause(.1)
                await app.workers.wait_for_complete()
                self.assertEqual(present.call_count, 2)
                self.assertNotEqual(present.call_args.args[0], first)
                self.assertIn(header, present.call_args.args[0])
                await pilot.press("0")
                await pilot.pause(.1)
                await app.workers.wait_for_complete()
                self.assertEqual(present.call_count, 3)
                self.assertEqual(present.call_args.args[0], first)
                self.assertEqual(preview.viewport[:4], (0, 0, *image.size))

    async def test_sixel_native_pixels_and_guide_updates(self):
        from textual_image.renderable import SixelImage

        image = Image.new("RGBA", (860, 645), "navy")
        fitter = RecipeFitter(np.eye(len(PAINTS))[0])
        with (tempfile.TemporaryDirectory() as tmp,
              patch("textual_image.renderable.Image", SixelImage),
              patch("textual_image.widget.get_cell_size", return_value=(9, 17))):
            app = Picker(image, fitter, Path(tmp) / "db")
            async with app.run_test(size=(100, 32)) as pilot:
                await app.workers.wait_for_complete()
                preview = app.query_one(Preview)
                width, height = preview.base_frame.size
                self.assertLessEqual(abs(width * .75 - height), 1)
                guide = preview.query_one(RowGuide)
                with patch.object(guide, "refresh", wraps=guide.refresh) as refresh:
                    await pilot.click(SixelCanvas, offset=(30, 14))
                    self.assertEqual(guide.rows, range(15, 16))
                    regions = refresh.call_args_list[0].args
                    self.assertEqual({r.y for r in regions}, {1, 15})
                    self.assertTrue(all(r.area == 1 for r in regions))
                await pilot.press("v")
                await app.workers.wait_for_complete()
                left, top, w, h = preview.viewport[:4]
                self.assertEqual(preview.base_frame.size, (w, h))
                self.assertLess(w, image.width)
                self.assertLess(h, image.height)
                await pilot.click(SixelCanvas, offset=(3, 5))
                self.assertEqual((app.x, app.y), (left + 3 * 9 + 4, top + 5 * 17 + 8))
                await pilot.press("0")
                await app.workers.wait_for_complete()
                self.assertEqual(preview.base_frame.size, (width, height))

    async def test_space_and_escape_exit_map_and_restore_sixel(self):
        from textual_image.renderable import SixelImage

        image = Image.new("RGBA", (200, 100), "red")
        fitter = RecipeFitter(np.eye(len(PAINTS))[0])
        with (tempfile.TemporaryDirectory() as tmp,
              patch("textual_image.renderable.Image", SixelImage),
              patch("textual_image.widget.get_cell_size", return_value=(4, 8)),
              patch.object(SixelCanvas, "present") as present):
            app = Picker(image, fitter, Path(tmp) / "db")
            async with app.run_test() as pilot:
                await app.workers.wait_for_complete()
                await pilot.press("plus", "right", "z")
                await app.workers.wait_for_complete()
                original = present.call_args.args[0]
                for enter, leave in [("space", "space"), ("h", "escape")]:
                    await pilot.press(enter)
                    await pilot.pause()
                    await app.workers.wait_for_complete()
                    self.assertIn("Map ON", str(app.query_one("#help").content))
                    self.assertNotEqual(present.call_args.args[0], original)
                    await pilot.press(leave)
                    await pilot.pause()
                    await app.workers.wait_for_complete()
                    self.assertIn("Map OFF", str(app.query_one("#help").content))
                    self.assertEqual(app.query_one("#pinned").content, "")
                    self.assertIsNone(app.pinned)
                    self.assertIsNone(app.query_one(Preview).displayed_mask)
                    self.assertEqual(present.call_args.args[0], original)
                    self.assertEqual((app.x, app.y, app.side, app.zoom), (1, 0, 2, 2))

    async def test_mintty_restores_only_the_current_image_after_clicks(self):
        from textual_image.renderable import SixelImage

        image = Image.new("RGBA", (300, 250), "orange")
        fitter = RecipeFitter(np.eye(len(PAINTS))[0])
        with (tempfile.TemporaryDirectory() as tmp,
              patch("textual_image.renderable.Image", SixelImage),
              patch("textual_image.widget.get_cell_size", return_value=(4, 8)),
              patch("paintlist.preview.mintty_client", return_value=True)):
            app = Picker(image, fitter, Path(tmp) / "db")
            async with app.run_test() as pilot:
                await app.workers.wait_for_complete()
                await pilot.pause()
                preview = app.query_one(Preview)
                canvas = preview.query_one(SixelCanvas)
                first = canvas.last_frame
                self.assertTrue(first)
                with patch.object(canvas, "present", wraps=canvas.present) as present:
                    for x in (5, 9, 12):
                        self.assertTrue(preview.select_at(x, 5))
                    await pilot.pause(.4)
                    present.assert_called_once_with(first)
                    present.reset_mock()
                    preview.select_at(7, 5)
                    await pilot.press("z")
                    await pilot.pause(.4)
                    present.assert_called_once()
                    self.assertNotEqual(first, canvas.last_frame)

    async def test_sixel_sampling_does_not_write_to_picture(self):
        from textual_image.renderable import SixelImage

        image = Image.new("RGBA", (600, 420), "orange")
        fitter = RecipeFitter(np.eye(len(PAINTS))[0])
        with (tempfile.TemporaryDirectory() as tmp,
              patch("textual_image.renderable.Image", SixelImage),
              patch("textual_image.widget.get_cell_size", return_value=(8, 16)),
              patch("paintlist.preview.mintty_client", return_value=False),
              patch.object(SixelCanvas, "present", autospec=True,
                           side_effect=SixelCanvas.present) as present):
            app = Picker(image, fitter, Path(tmp) / "db")
            async with app.run_test(size=(100, 32)) as pilot:
                preview = app.query_one(Preview)
                await app.workers.wait_for_complete()
                for offset in [(30, 10), (1, 1)]:
                    view, base = preview.viewport, preview.base_frame
                    present.reset_mock()
                    await pilot.click(SixelCanvas, offset=offset)
                    await pilot.press("plus", "plus", "minus", "right")
                    await app.workers.wait_for_complete()
                    self.assertEqual(preview.viewport, view)
                    self.assertIs(preview.base_frame, base)
                    self.assertGreater(app.side, 1)
                    present.assert_not_called()
                    x0, y0, x1, y1 = preview.last_marker
                    self.assertIn("▼", str(app.query_one("#guide-x").content))
                    self.assertEqual(app.query_one("#guide-y").render_line(1 + y0).text, "▶")
                    self.assertLessEqual(x0, x1)
                    self.assertLessEqual(y0, y1)
                    await pilot.press("R")
                    present.assert_called_once()
                    if app.zoom == 1:
                        await pilot.press("Z")
                        await app.workers.wait_for_complete()
                        self.assertIsNot(preview.base_frame, base)

    def test_ssh_does_not_force_text_mode(self):
        from paintlist.picker import run_picker

        image = Image.new("RGBA", (100, 100), "red")
        with patch.dict("os.environ", SSH_CONNECTION="remote", SSH_TTY="/dev/pts/1"), \
                patch("paintlist.picker.load_image", return_value=image), \
                patch("paintlist.picker.Picker") as picker:
            run_picker("test.png")
            self.assertFalse(picker.call_args.kwargs["low_bandwidth"])
            run_picker("test.png", renderer="compact")
            self.assertTrue(picker.call_args.kwargs["low_bandwidth"])
