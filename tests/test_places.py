from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab

from paintlist.catalog import PAINTS
from paintlist.guide import Guide
from paintlist.mapping import ColorIndex
from paintlist.picker import Picker
from paintlist.places import find_places
from paintlist.plan import Canvas
from paintlist.preview import Preview
from paintlist.recipe import RecipeFitter
from paintlist.render import project
from paintlist.shades import find_shades


def two_places():
    """Blue in two corners of a red 24 × 18 inch canvas at 10 pixels per inch."""
    image = Image.new("RGBA", (240, 180), "red")
    image.paste("blue", (0, 0, 8, 8))
    image.paste("blue", (225, 162, 230, 167))
    return image


class PlaceTests(unittest.TestCase):
    def test_squares(self):
        mask = np.zeros((180, 240), dtype=bool)
        self.assertEqual(find_places(mask, (10, 10)), [])
        mask[:8, :8] = True
        mask[162:167, 225:230] = True
        big, small = find_places(mask, (10, 10))
        self.assertEqual((big.column, big.row, small.column, small.row), (1, 1, 23, 17))
        self.assertAlmostEqual(big.share, 64 / 89)
        self.assertEqual((small.x, small.y), (227, 164))
        # A ring's center does not match, so point to the ring itself.
        mask[:] = False
        mask[20:29, 20:29] = True
        mask[21:28, 21:28] = False
        ring, = find_places(mask)
        self.assertTrue(mask[ring.y, ring.x])

    def test_highlight_shows_coverage(self):
        mask = np.zeros((100, 100), dtype=bool)
        mask[:, :50] = True
        mask[0, 99] = True
        mask[90:100, 90:93] = True
        opacity = np.asarray(project(mask, (10, 10)))
        self.assertTrue((opacity[:, :5] == 255).all())
        self.assertEqual((opacity[0, 9], opacity[9, 9], opacity[5, 9]), (75, 150, 0))


class ShadeTests(unittest.TestCase):
    def test_similar_colors_share_a_shade(self):
        # These neighbors fell on both sides of a fixed bin edge at L* = 48.
        image = Image.new("RGBA", (10, 10), (114, 114, 114))
        image.paste((113, 113, 113), (0, 0, 10, 4))
        targets, counts, numbers = find_shades(ColorIndex.build(image))
        self.assertEqual((targets, counts.tolist()), ([(114, 114, 114)], [100]))
        self.assertEqual(set(numbers), {1})

    def test_accents_and_specks(self):
        image = Image.new("RGBA", (200, 200), (60, 90, 160))
        image.putpixel((0, 0), (255, 150, 20, 255))  # A distinct accent.
        image.putpixel((1, 0), (60, 113, 160, 255))  # Close enough to share the blue.
        image.putpixel((2, 0), (0, 0, 0, 0))
        index = ColorIndex.build(image)
        targets, counts, numbers = find_shades(index)
        self.assertEqual(targets, [(60, 90, 160), (255, 150, 20)])
        self.assertEqual(counts.tolist(), [39998, 1])
        np.testing.assert_equal(numbers[index.ids][0, :4], [2, 1, 0, 1])

    def test_gradient_accuracy(self):
        x, y = np.meshgrid(np.linspace(0, 255, 256), np.linspace(0, 255, 256))
        pixels = np.stack([x, y, 255 - (x + y) / 2, np.full_like(x, 255)], axis=2).astype("uint8")
        index = ColorIndex.build(Image.fromarray(pixels))
        targets, counts, numbers = find_shades(index)
        self.assertEqual(counts.sum(), 256 * 256)
        self.assertTrue((np.diff(counts) <= 0).all())
        errors = deltaE_ciede2000(index.labs, rgb2lab(np.array(targets) / 255)[numbers - 1])[index.ids]
        self.assertLess(errors.mean(), 3.5)
        self.assertLess(np.percentile(errors, 95), 6)


class WhereTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, XDG_STATE_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        usage = np.zeros(len(PAINTS))
        usage[[0, 3, 7]] = 1
        self.args = two_places(), RecipeFitter(usage), Path(tmp.name) / "recipes.db"

    async def settle(self, app, pilot):
        for _ in range(3):  # Workers can start another worker.
            await app.workers.wait_for_complete()
            await pilot.pause()

    async def test_picker(self):
        app = Picker(*self.args, low_bandwidth=True, canvas=Canvas((24, 18), grid=(1, 1)))
        async with app.run_test(size=(160, 48)) as pilot:
            await self.settle(app, pilot)
            text = lambda name: app.query_one(name).content
            self.assertEqual(app.query_one(Preview).frames.grid_spacing, (10, 10))
            self.assertIn("Grid 1 × 1 in", text("#target"))
            self.assertIn("X 0.05   Y 0.05 in", text("#target"))
            await pilot.hover(Preview, offset=(1, 1))
            self.assertRegex(text("#coordinates"), r"X 0\.\d\d   Y 0\.\d\d in")
            await pilot.press("n")
            self.assertIn("Press W", text("#hint"))
            await pilot.press("w")
            await self.settle(app, pilot)
            self.assertEqual(app.match_count, 89)
            np.testing.assert_equal(app.overlay, np.asarray(app.image)[:, :, 2] == 255)
            self.assertIn("2 places", text("#places"))
            self.assertIn("col 23 row 17", text("#places"))
            await pilot.press("n", "n")
            self.assertEqual((app.x, app.y), (227, 164))
            self.assertIn("▶ 2.", text("#places"))
            self.assertEqual(app.pinned, (0, 0, 255))
            await pilot.press("w")
            self.assertEqual((app.pinned, app.overlay, app.places, text("#places")), (None, None, [], ""))
            # A larger sample is centered on the place.
            await pilot.press("plus", "plus", "w")
            await self.settle(app, pilot)
            await pilot.press("n", "n")
            self.assertEqual((app.x, app.y, app.side), (226, 163, 3))
            await pilot.press("escape")
            self.assertIsNone(app.pinned)
            self.assertFalse(app.locating)

    async def test_plan(self):
        app = Guide(*self.args, low_bandwidth=True, canvas=Canvas((24, 18), grid=(1, 1)))
        async with app.run_test(size=(160, 48)) as pilot:
            await self.settle(app, pilot)
            text = lambda name: app.query_one(name).content
            self.assertEqual(app.steps[2].rgb, (0, 0, 255))
            app.select(1, 1, 1)
            self.assertIn("C002", text("#message"))
            await pilot.press("w")
            await self.settle(app, pilot)
            np.testing.assert_equal(app.overlay, app.labels == 2)
            self.assertIn("Where C002", text("#info"))
            self.assertIn("2 places", text("#info"))
            await pilot.press("n", "n")
            self.assertEqual((app.x, app.y), (227, 164))
            self.assertIn("▶ 2.", text("#info"))
            self.assertEqual((app.progress.current, app.progress.done), (1, set()))
            app.select(100, 100, 1)
            await self.settle(app, pilot)
            self.assertIn("Where C001", text("#info"))
            np.testing.assert_equal(app.overlay, app.labels == 1)
            await pilot.press("escape")
            self.assertIn("Step 1/2", text("#info"))
            app.select(1, 1, 1)
            await pilot.press("w", "enter")
            self.assertEqual((app.panel, app.progress.current, app.progress.done), ("step", 2, set()))


if __name__ == "__main__":
    unittest.main()
