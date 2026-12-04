from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from paintlist.cache import RecipeCache
from paintlist.catalog import PAINTS
from paintlist.picker import Picker, Preview
from paintlist.recipe import FitCancelled, RecipeFitter
from paintlist.sampling import SquareSums, sample


class SamplingTests(unittest.TestCase):
    def test_square_index_matches_direct_samples(self):
        rgba = np.random.default_rng(5).integers(0, 256, (142, 130, 4), dtype=np.uint8)
        rgba[:65, :65, 3] = 0
        image = Image.fromarray(rgba)
        index = SquareSums(image)
        for x, y, side in [(0, 0, 64), (0, 0, 130), (60, 72, 70), (129, 141, 1), (64, 64, 2)]:
            self.assertEqual(index.sample(x, y, side), sample(image, x, y, side))

    def test_quick_mix_and_cancellation(self):
        fitter = RecipeFitter(np.ones(len(PAINTS)))
        target = (72, 31, 140)
        quick = fitter.quick(target)
        self.assertEqual(quick.tenths.sum(), 1000)
        with self.assertRaises(FitCancelled):
            fitter.fit(target, lambda: True)
        self.assertLessEqual(fitter.fit(target).difference, quick.difference + 1e-9)


class CacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_selection_cache_and_viewport(self):
        image = Image.new("RGBA", (300, 200), PAINTS[0].rgb)
        image.putpixel((1, 0), (20, 10, 30, 255))
        image.putpixel((2, 0), (0, 0, 0, 0))
        fitter = RecipeFitter(np.eye(len(PAINTS))[0])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "recipes.db"
            app = Picker(image, fitter, path)
            with patch.object(fitter, "fit", wraps=fitter.fit) as fit:
                async with app.run_test() as pilot:
                    await app.workers.wait_for_complete()
                    preview = app.query_one(Preview)
                    frame = preview.query_one("#bitmap").image
                    calls = fit.call_count
                    app.select(1, 0, 1)
                    self.assertIn("Quick mix", str(app.query_one("#recipe").content))
                    app.select(2, 0, 1)
                    app.select(0, 0, 1)
                    await pilot.pause(0.20)
                    self.assertIs(preview.query_one("#bitmap").image, frame)
                    self.assertEqual(fit.call_count, calls)
                    app.select(1, 0, 1)
                    await app.workers.wait_for_complete()
                    self.assertEqual(fit.call_count, calls + 1)
                reopened = Picker(image, fitter, path)
                async with reopened.run_test():
                    reopened.select(1, 0, 1)
                    await reopened.workers.wait_for_complete()
                    self.assertIn("Predicted mix", str(reopened.query_one("#recipe").content))
                    self.assertEqual(fit.call_count, calls + 1)
            other = RecipeCache([2], path)
            self.assertIsNone(other.get((20, 10, 30)))
            other.close()
