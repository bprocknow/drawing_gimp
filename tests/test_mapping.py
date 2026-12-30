from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab
from textual import events

from paintlist.analysis import mix_rgb
from paintlist.cache import RecipeCache
from paintlist.catalog import PAINTS
from paintlist.mapping import ColorIndex, prepare
from paintlist.picker import Picker, Preview
from paintlist.precompute import create_pool, precompute
from paintlist.recipe import RecipeFitter
from paintlist.render import Frames, project
from paintlist.sampling import sample


class IndexTests(unittest.TestCase):
    def test_full_resolution_matches(self):
        rgba = np.random.default_rng(6).integers(0, 256, (12, 13, 4), dtype=np.uint8)
        rgba[0, 0] = (0, 0, 0, 0)
        rgba[1, 0] = (0, 0, 0, 128)
        rgba[2, 0] = (127, 127, 127, 255)
        image = Image.fromarray(rgba)
        index = ColorIndex.build(image)
        rgb = (127, 127, 127)
        distances = index.distances(rgb, Event())
        expected = np.full(index.ids.shape, np.inf)
        for y, x in np.ndindex(expected.shape):
            target, count = sample(image, x, y, 1)
            if count:
                expected[y, x] = deltaE_ciede2000(rgb2lab(np.array(target) / 255),
                                                 rgb2lab(np.array(rgb) / 255))
        self.assertEqual(index.visible, np.isfinite(expected).sum())
        for threshold in (0, 2, 10, 30, 100):
            mask, count = index.mask(distances, threshold)
            np.testing.assert_array_equal(mask, expected <= threshold)
            self.assertEqual(count, mask.sum())
        cancel = Event()
        cancel.set()
        self.assertIsNone(index.distances(rgb, cancel))

    def test_image_cache(self):
        image = Image.new("RGBA", (8, 8), PAINTS[3].rgb)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index, usage = prepare(image, root)
            with patch.object(ColorIndex, "build", side_effect=AssertionError):
                warm, palette = prepare(image, root)
            np.testing.assert_equal(usage, palette)
            np.testing.assert_equal(index.ids, warm.ids)
            next(root.glob("*.npz")).write_bytes(b"broken")
            self.assertEqual(prepare(image, root)[0].visible, 64)
            image.putpixel((0, 0), (0, 0, 0, 0))
            self.assertEqual(prepare(image, root)[0].visible, 63)

    def test_isolated_pixels_survive_zoom_out(self):
        mask = np.zeros((101, 303), dtype=bool)
        mask[-1, -1] = True
        small = np.array(project(mask, (7, 3)))
        self.assertTrue(small[-1, -1])
        self.assertEqual(np.count_nonzero(small), 1)
        frames = Frames(Image.new("RGBA", (303, 101), "white"))
        box = (300, 98, 3, 3)
        base = frames.render(box, (9, 9), None)
        overlay = frames.render(box, (9, 9), mask)
        self.assertEqual(overlay.getpixel((8, 8)), (255, 210, 32))
        self.assertIs(frames.render(box, (9, 9), None), base)

    def test_inverse_solver(self):
        for ids in ([0], [6], [0, 6], [2, 4, 8], [0, 2, 5, 7], range(len(PAINTS))):
            usage = np.zeros(len(PAINTS))
            usage[list(ids)] = 1
            fitter = RecipeFitter(usage)
            for target in ((86, 112, 122), (140, 132, 162), (255, 0, 255), (174, 134, 121)):
                recipe = fitter.fit(target)
                self.assertLessEqual(recipe.difference, fitter.quick(target).difference + 1e-9)
                self.assertEqual(recipe.tenths.sum(), 1000)
                self.assertTrue((recipe.tenths >= 0).all())
                shares = np.zeros((1, len(usage)))
                shares[usage[None, :] > 0] = recipe.tenths / 1000
                predicted = mix_rgb(shares)[0]
                np.testing.assert_equal(recipe.rgb, np.rint(predicted * 255))
                self.assertAlmostEqual(recipe.difference,
                                       deltaE_ciede2000(rgb2lab(predicted), rgb2lab(np.array(target) / 255)))
                if usage.all() and target != (255, 0, 255):
                    self.assertLess(recipe.difference, .1)


class PaintingTests(unittest.IsolatedAsyncioTestCase):
    async def test_pinning(self):
        image = Image.new("RGBA", (100, 80), "red")
        image.putpixel((0, 0), (127, 127, 127, 255))
        image.putpixel((1, 0), (128, 128, 128, 255))
        image.putpixel((2, 0), (0, 0, 0, 0))
        with tempfile.TemporaryDirectory() as tmp:
            app = Picker(image, cache_path=Path(tmp) / "recipes.db")
            async with app.run_test() as pilot:
                await app.workers.wait_for_complete()
                await pilot.press("h", "right", "z")
                await pilot.pause()
                self.assertEqual(app.target, (128, 128, 128))
                self.assertEqual(app.pinned, (127, 127, 127))
                self.assertEqual(app.match_count, 2)
                self.assertIsNotNone(app.pin_recipe)
                distances = app.distances
                await pilot.press("left_square_bracket", "e")
                self.assertEqual(app.tolerance, 1)
                self.assertEqual(app.match_count, 1)
                await pilot.press("right_square_bracket", "0")
                self.assertIs(app.distances, distances)
                self.assertEqual(app.match_count, 2)
                self.assertEqual(app.zoom, 1)
                # Space replaces the held color with the new sample.
                await pilot.press("space")
                self.assertEqual(app.pinned, app.target)
                self.assertFalse(app.keep_pin)
                await pilot.press("space")
                self.assertIsNone(app.overlay)
                await pilot.press("space", "m")
                self.assertTrue(app.modeled)
                await pilot.press("m", "h")
                self.assertEqual(app.pinned, app.target)
                await pilot.press("escape")
                self.assertIsNone(app.pinned)
                self.assertIsNone(app.query_one(Preview).displayed_mask)

    async def test_map_shortcuts_work_without_setup(self):
        image = Image.new("RGBA", (4, 4), "red")
        image.putpixel((0, 0), (0, 0, 0, 0))
        image.putpixel((1, 0), (0, 0, 255, 255))
        fitter = RecipeFitter(np.eye(len(PAINTS))[0])
        with tempfile.TemporaryDirectory() as tmp:
            app = Picker(image, fitter, Path(tmp) / "recipes.db")
            async with app.run_test() as pilot:
                await app.workers.wait_for_complete()
                await pilot.press("space")
                self.assertIn("painted pixel", str(app.query_one("#hint").content))
                await pilot.press("right", "E")
                await app.workers.wait_for_complete()
                self.assertEqual(app.pinned, (0, 0, 255))
                self.assertTrue(app.exact)
                self.assertEqual(app.match_count, 1)
                await pilot.press("space")
                self.assertIsNone(app.overlay)
                self.assertIsNone(app.pinned)
                self.assertFalse(app.exact)
                await pilot.press("e")
                self.assertTrue(app.exact)
                self.assertIsNotNone(app.overlay)
                await pilot.press("escape", "M")
                await app.workers.wait_for_complete()
                self.assertTrue(app.modeled)
                self.assertIn("No matches", str(app.query_one("#pinned").content))
                self.assertIsNone(app.overlay)
                await pilot.press("escape", "space")
                self.assertEqual(app.pinned, app.target)
                self.assertFalse(app.modeled)
                self.assertIsNotNone(app.overlay)
                await pilot.press("escape", "right_square_bracket")
                self.assertEqual(app.pinned, app.target)
                self.assertEqual(app.tolerance, 3)
                await pilot.press("right")
                self.assertIsNone(app.pinned)
                await pilot.press("H")
                self.assertEqual(app.pinned, (255, 0, 0))

    async def test_quick_double_space_cancels_pending_map(self):
        image = Image.new("RGBA", (32, 24), "red")
        with tempfile.TemporaryDirectory() as tmp:
            app = Picker(image, RecipeFitter(np.eye(len(PAINTS))[0]), Path(tmp) / "recipes.db")
            async with app.run_test() as pilot:
                await app.workers.wait_for_complete()
                app.action_toggle_map()
                cancel = app.cancel_map
                app.action_toggle_map()
                self.assertTrue(cancel.is_set())
                await app.workers.wait_for_complete()
                await pilot.pause()
                self.assertIsNone(app.pinned)
                self.assertIsNone(app.matches)
                self.assertIsNone(app.pin_recipe)
                self.assertIsNone(app.query_one(Preview).displayed_mask)
                self.assertIn("Map OFF", str(app.query_one("#help").content))

    async def test_map_uses_latest_input_in_one_terminal_read(self):
        image = Image.new("RGBA", (90, 30), "red")
        image.paste("green", (30, 0, 60, 30))
        image.paste("blue", (60, 0, 90, 30))
        fitter = RecipeFitter(np.eye(len(PAINTS))[0])
        with tempfile.TemporaryDirectory() as tmp:
            app = Picker(image, fitter, Path(tmp) / "recipes.db", low_bandwidth=True)
            async with app.run_test() as pilot:
                await app.workers.wait_for_complete()
                preview = app.query_one(Preview)
                cols = preview.viewport[4]
                # Pilot.click pauses between events. Send raw events back to
                # back to exercise the same ordering as batched SSH input.
                for column, expected in [(cols // 2, (0, 128, 0)), (2, (255, 0, 0)),
                                         (cols - 2, (0, 0, 255))]:
                    for mouse in (events.MouseDown, events.MouseUp):
                        await app.on_event(mouse(None, column, 2, 0, 0, 1, False, False, False))
                    await app.on_event(events.Key("space", " "))
                    self.assertEqual(app.pinned, expected)
                await pilot.pause(.15)
                await app.workers.wait_for_complete()
                self.assertEqual(app.target, (0, 0, 255))
                self.assertIs(preview.displayed_mask, app.matches)
                self.assertEqual(app.match_count, 900)
                self.assertTrue(app.matches[:, 60:].all())
                self.assertFalse(app.matches[:, :60].any())
                app.select(29, 0, 1)
                self.assertIsNone(app.pinned)
                await app.on_event(events.Key("right", None))
                await app.on_event(events.Key("space", " "))
                self.assertEqual(app.pinned, (0, 128, 0))
                await pilot.pause(.1)
                await app.workers.wait_for_complete()
                self.assertIs(preview.displayed_mask, app.matches)
                self.assertEqual(app.match_count, 900)
                self.assertTrue(app.matches[:, 30:60].all())

    async def test_map_waits_for_current_large_sample(self):
        image = Image.new("RGBA", (512, 256), "red")
        image.paste("blue", (256, 0, 512, 256))
        fitter = RecipeFitter(np.eye(len(PAINTS))[0])
        with tempfile.TemporaryDirectory() as tmp:
            app = Picker(image, fitter, Path(tmp) / "recipes.db")
            async with app.run_test() as pilot:
                await app.workers.wait_for_complete()
                app.select(0, 0, 256)
                app.action_toggle_map()
                app.select(256, 0, 256)
                app.action_toggle_map()
                await pilot.pause(.2)
                await app.workers.wait_for_complete()
                self.assertEqual(app.pinned, (0, 0, 255))
                self.assertEqual(app.target, app.pinned)

    async def test_parallel_cache_resume(self):
        image = Image.new("RGBA", (3, 1), "red")
        image.putpixel((1, 0), (0, 0, 0, 0))
        image.putpixel((2, 0), (0, 0, 255, 255))
        index = ColorIndex.build(image)
        palette = np.array([3, 7])

        async def db(fn, *args):
            return fn(*args)

        with tempfile.TemporaryDirectory() as tmp:
            cache = RecipeCache(palette, Path(tmp) / "recipes.db")
            self.addCleanup(cache.close)
            pool = create_pool()
            self.addCleanup(pool.shutdown)
            async for done, total in precompute(index, cache, db, palette, pool):
                self.assertEqual((done, total), (2, 2))
            self.assertIsNotNone(cache.get((255, 0, 0)))
            self.assertIsNotNone(cache.get((0, 0, 255)))
            with patch.object(cache, "store_batch", side_effect=AssertionError):
                async for _ in precompute(index, cache, db, palette, pool):
                    pass
