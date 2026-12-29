import io
import unittest

import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab

from paintlist.analysis import image_colors, mix_rgb, recommend, tubes, volume
from paintlist.colors import color_range
from paintlist.catalog import PAINTS
from paintlist.recipe import RecipeFitter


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

    def test_mixing_matches_swatches(self):
        eye = np.eye(len(PAINTS))
        for i, paint in enumerate(PAINTS):
            np.testing.assert_equal(np.rint(mix_rgb(eye[[i]])[0] * 255), paint.rgb)
            if paint.tint:
                tint = eye[[0]] * (1 - paint.tint_share) + eye[[i]] * paint.tint_share
                error = deltaE_ciede2000(rgb2lab(mix_rgb(tint)[0]), rgb2lab(np.array(paint.tint) / 255))
                # Hansa Yellow photographs brighter than the white it is mixed with.
                self.assertLess(error, 6 if paint.card == "HYL" else 0.5, paint.name)

    def test_black_is_strong(self):
        cards = [p.card for p in PAINTS]
        for other in ("TW", "HYL", "YO"):
            lightness = []
            for black in (0, 0.05, 0.1, 0.25, 0.5):
                shares = np.zeros((1, len(PAINTS)))
                shares[0, [cards.index(other), cards.index("CHB")]] = 1 - black, black
                lightness.append(rgb2lab(mix_rgb(shares))[0, 0])
            self.assertTrue((np.diff(lightness) < 0).all())
            # The first 5% must darken at least twice as much as an even blend.
            self.assertGreater(lightness[0] - lightness[1], 0.2 * (lightness[0] - lightness[-1]))

    def test_muted_yellow_needs_little_black(self):
        # The second shade in chicago_monet/image_v2.png once asked for 26% black.
        target = (166, 165, 129)
        cards = [p.card for p in PAINTS]
        old = np.zeros((1, len(PAINTS)))
        old[0, [cards.index(c) for c in ("TW", "HYL", "BU", "PG", "CHB")]] = 0.5, 0.198, 0.033, 0.009, 0.26
        self.assertLess(rgb2lab(mix_rgb(old))[0, 0], rgb2lab(np.array(target) / 255)[0] - 15)
        recipe = RecipeFitter(np.ones(len(PAINTS))).fit(target)
        self.assertLess(recipe.difference, 0.5)
        self.assertLess(recipe.tenths[cards.index("CHB")], 100)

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
