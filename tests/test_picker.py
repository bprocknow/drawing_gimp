from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from paintlist.analysis import mix_rgb
from paintlist.catalog import PAINTS
from paintlist.picker import Picker, Preview, sample
from paintlist.recipe import RecipeFitter


class PickerTests(unittest.IsolatedAsyncioTestCase):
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
