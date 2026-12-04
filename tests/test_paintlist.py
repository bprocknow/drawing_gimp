import io
import unittest

import numpy as np
from PIL import Image
from skimage.color import rgb2lab

from paintlist.analysis import image_colors, recommend, tubes, volume
from paintlist.colors import color_range
from paintlist.catalog import PAINTS


def analyze(image):
    data = io.BytesIO()
    image.save(data, format="PNG")
    data.seek(0)
    return image_colors(data)


class PaintListTests(unittest.TestCase):
    def test_pure_colors(self):
        for i, paint in enumerate(PAINTS):
            labs, weights, _ = analyze(Image.new("RGB", (8, 8), paint.rgb))
            usage = recommend(labs, weights)
            self.assertEqual(usage[i], 1, paint.name)

    def test_blue_tint(self):
        blue = next(p for p in PAINTS if p.name == "Ultramarine Blue")
        labs, weights, _ = analyze(Image.new("RGB", (5, 5), blue.tint))
        usage = recommend(labs, weights)
        self.assertGreater(usage[0], 0)
        self.assertGreater(usage[PAINTS.index(blue)], 0)

    def test_area_weighting(self):
        image = Image.new("RGB", (100, 1), PAINTS[3].rgb)
        image.putpixel((0, 0), PAINTS[2].rgb)
        labs, weights, _ = analyze(image)
        usage = recommend(labs, weights)
        self.assertAlmostEqual(usage[3], 0.99)
        self.assertAlmostEqual(usage[2], 0.01)
        self.assertEqual(np.count_nonzero(usage), 2)

    def test_full_resolution_accent(self):
        image = Image.new("RGB", (1438, 1000), PAINTS[0].rgb)
        image.putpixel((1437, 999), PAINTS[3].rgb)
        labs, weights, coverage = analyze(image)
        self.assertEqual(coverage, 1)
        usage = recommend(labs, weights)
        self.assertAlmostEqual(usage[3], 1 / (1438 * 1000), places=12)

    def test_alpha(self):
        image = Image.new("RGBA", (10, 1))
        with self.assertRaisesRegex(ValueError, "transparent"):
            analyze(image)
        image.putpixel((0, 0), (0, 0, 0, 128))
        labs, weights, coverage = analyze(image)
        self.assertEqual(coverage, 0.1)
        np.testing.assert_allclose(labs, rgb2lab(np.array([[127, 127, 127]]) / 255))
        self.assertEqual(weights[0], 1)

    def test_color_range_preserves_small_accents_and_dark_shades(self):
        labs = rgb2lab(np.array([[80, 150, 80], [10, 20, 60], [95, 145, 85]]) / 255)
        weights = np.array([0.9, 0.01, 0.09])
        matches = labs.copy()
        matches[2] = labs[1]
        green, dark = color_range(labs, weights, matches)
        self.assertEqual((green.name, dark.name), ("Green", "Dark blue"))
        self.assertAlmostEqual(green.area, 0.99)
        self.assertEqual(green.original, "#509650")
        self.assertEqual(green.modeled, green.original)
        self.assertGreater(green.mean_error, 0)
        self.assertAlmostEqual(dark.mean_error, 0)

    def test_quantities(self):
        amount = volume(20, 14, "in", "standard", 1)
        self.assertAlmostEqual(amount, volume(50.8, 35.56, "cm", "standard", 1))
        self.assertAlmostEqual(amount * 2, volume(40, 14, "in", "standard", 1))
        self.assertEqual(tubes(37), (1, 0))
        self.assertEqual(tubes(149), (0, 1))
        self.assertEqual(tubes(186), (1, 1))
