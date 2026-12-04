# Oil paint shopping list

From the project directory, use Python 3.11 or newer.

```sh
python -m venv venv
./venv/bin/pip install .
./venv/bin/paintlist chicago_monet/image_v1.png --tui
./venv/bin/paintlist chicago_monet/image_v1.png --canvas 20x14 --unit in --style standard
./venv/bin/paintlist catalog
```

The shopping list analyzes every visible pixel at the PNG’s original resolution. The TUI renders a fitted bitmap on terminals supporting Kitty graphics or Sixel, and two vertically stacked colors per character cell on text-only terminals. Zoom reveals finer detail. Both individual pixels and square samples come directly from the source image.

In the TUI, click the image or use the arrow keys to move by one source pixel. Press `+` or `-` to change the sample from one pixel to a 2×2, 3×3, or larger square. Press `z` to zoom in around the selection, `x` to zoom out, and `q` to quit.

**Target average** shows the mean sRGB color of the painted pixels in the square, with partial transparency composited over white. On a new target, **Quick mix** shows the closest recipe in the palette’s mixture library. After you pause for 150 ms, paintlist refines that recipe in the background. Finished recipes are cached by target RGB, palette, and paint model in `$XDG_CACHE_HOME/paintlist/recipes.sqlite3` (default `~/.cache/paintlist/recipes.sqlite3`). Revisiting a color can reuse its recipe across pixels, sample sizes, images, and sessions. For squares of 64×64 or larger, the picker builds an in-memory index in the background when it fits within 128 MiB.

**Predicted mix** shows the result of the displayed recipe using only paints from this image’s shopping list. Measure the percentages by volume. For a 10 mL batch, for example, 25% means 2.5 mL. Smaller ΔE00 means a closer modeled match. “Exact modeled match” means the two swatches have identical 8-bit RGB values. Physical paint can differ from the prediction.

Supply the dimensions of the area receiving the image. A path alone prompts for dimensions in inches. Use `--unit cm` for centimeters. Paint volume assumes one layer at 0.1 mm (thin), 0.2 mm (standard), or 0.5 mm (thick), plus 20% for handling. Edit the defaults in `paintlist/analysis.py` to reflect your practice. Transparent areas are skipped. Partially transparent pixels count as painted area at their color over white.

The offline US catalog lists ten Gamblin Artist’s Oil Colors. Eligibility uses the manufacturer’s general artist oil color SDS classification for normal fine-art use. The catalog excludes lines and pigments assigned separate hazard sheets. Check the label on the specific tube. Run `catalog` for pigments, sources, digital color references, and sizes.

Pure paint and tint values are per-channel sRGB medians from the manufacturer’s photographed swatches, sampled at 45–53% and 85–93% of image width respectively, both at 5–14% of height. Embedded ICC profiles were converted to sRGB. The tool compares approximate subtractive mixtures to population-weighted CIELAB colors using CIEDE2000. The tint midpoint assumes equal volumes and uses the manufacturer’s Titanium Zinc White tint as a proxy for Titanium White. Actual tint strength, surface, and application affect paint usage.

Tube counts minimize surplus volume, then the number of tubes. Prices and local shop inventory are outside the calculation.

Run the checks with `python -m unittest discover -s tests -v`.

Every shopping list includes an image color breakdown. To inspect colors without entering canvas dimensions, run:

```sh
python -m paintlist chicago_monet/image_v1.png --colors-only --swatches chicago-swatches.png
```

The table groups the image’s Lab bins into approximate hue families and sorts by visible area. Each row shows the most common bin’s representative sRGB hex and the modeled paint swatch for that shade. Mean ΔE00 measures the area-weighted color difference across the whole family, with zero indicating a perfect digital match. The optional PNG shows both swatches side by side. Use a new output filename for each chart.

Selection starts with all ten paints. A paint can be dropped only while the average match score stays within 0.25 points of the full catalog and every individual shade bin stays within 2 points. These tolerances apply to the modeled color difference with a small mixture-complexity cost. This preserves useful accent paints even for very small areas. Milliliter estimates use the actual area of each shade.
