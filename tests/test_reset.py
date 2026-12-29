from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from paintlist.__main__ import main
from paintlist.cache import RecipeCache
from paintlist.mapping import prepare
from paintlist.plan import Canvas, analyze
from paintlist.recipe import Recipe
from paintlist.reset import reset_cache


class ResetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "paintlist"

    def store(self, palette, *colors):
        cache = RecipeCache(palette, self.root / "recipes.sqlite3")
        for rgb in colors:
            cache.put(rgb, Recipe(np.array([1000] + [0] * (len(palette) - 1)), rgb, 0))
        cache.close()

    def stored(self, palette, rgb):
        cache = RecipeCache(palette, self.root / "recipes.sqlite3")
        try:
            return cache.get(rgb) is not None
        finally:
            cache.close()

    def test_removes_only_this_image(self):
        image = Image.new("RGBA", (4, 4), (200, 100, 50))
        image.putpixel((0, 0), (201, 101, 53, 255))
        image.putpixel((1, 0), (0, 0, 0, 0))
        other = Image.new("RGBA", (4, 4), (10, 20, 30))
        shade = analyze(image, Canvas()).targets[0]
        images = self.root / "images"
        prepare(image, images)
        next(images.iterdir()).rename(images / "older-version.npz")
        prepare(image, images)
        prepare(other, images)
        for palette in ([0, 1], [0, 2, 3]):
            self.store(palette, (200, 100, 50), (201, 101, 53), shade, (10, 20, 30))
        count = len({(200, 100, 50), (201, 101, 53), shade})
        self.assertEqual(reset_cache(image, self.root), (2 * count, 2))
        self.assertEqual(len(list(images.iterdir())), 1)
        for palette in ([0, 1], [0, 2, 3]):
            self.assertFalse(self.stored(palette, (200, 100, 50)))
            self.assertFalse(self.stored(palette, shade))
            self.assertTrue(self.stored(palette, (10, 20, 30)))
        self.assertEqual(reset_cache(image, self.root), (0, 0))

    def test_missing_and_busy_cache(self):
        image = Image.new("RGBA", (2, 2), (200, 100, 50))
        self.assertEqual(reset_cache(image, self.root), (0, 0))
        self.assertFalse(self.root.exists())
        self.store([0, 1], (200, 100, 50))
        busy = sqlite3.connect(self.root / "recipes.sqlite3", isolation_level=None)
        self.addCleanup(busy.close)
        busy.execute("BEGIN IMMEDIATE")
        with self.assertRaisesRegex(OSError, "Close paintlist"):
            reset_cache(image, self.root)
        busy.execute("ROLLBACK")
        self.assertTrue(self.stored([0, 1], (200, 100, 50)))

    def test_cli(self):
        path = self.root.parent / "image.png"
        Image.new("RGB", (2, 2), (200, 100, 50)).save(path)
        self.store([0, 1], (200, 100, 50))
        output = io.StringIO()
        with (patch.dict(os.environ, XDG_CACHE_HOME=str(self.root.parent)),
              patch("sys.argv", ["paintlist", "--reset-cache", str(path)]), redirect_stdout(output)):
            main()
        self.assertIn("removed 1 saved recipe and 0 image analyses", output.getvalue())
        for args in (["catalog"], [str(path), "--tui"], [str(path), "--canvas", "2x2"]):
            with (patch("sys.argv", ["paintlist", "--reset-cache", *args]),
                  redirect_stderr(io.StringIO()), self.assertRaises(SystemExit)):
                main()


if __name__ == "__main__":
    unittest.main()
