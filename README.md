# Oil paint shopping list

From the project directory, use Python 3.11 or newer.

```sh
python -m venv venv
./venv/bin/pip install .
./venv/bin/paintlist chicago_monet/image_v1.png --tui
./venv/bin/paintlist chicago_monet/image_v1.png --tui --plan --canvas 24x18 --unit in
./venv/bin/paintlist --canvas 24x18 --unit inch --grid 1x1 --tui chicago_monet/image_v2.png
./venv/bin/paintlist --canvas 24x18 --unit inch --grid 1x1 --tui --plan chicago_monet/image_v2.png
./venv/bin/paintlist chicago_monet/image_v1.png --canvas 20x14 --unit in --style standard
./venv/bin/paintlist catalog
```

## Canvas size and grid

`--canvas` and `--grid` work with `--tui`, both with and without `--plan`.

Add `--grid WIDTHxHEIGHT` to draw a grid over the preview. Spacing uses the same units as `--canvas` (inches by default, `--unit inch` or `--unit in`, or centimeters with `--unit cm`). On a 24 × 18 inch canvas, `--grid 1x1` gives 24 columns and 18 rows. Use `--grid 0.5x1` for half-inch widths and one-inch heights. Lines stay anchored to the top-left of the image as you zoom and pan. Zoom in if lines are too close together to display.

With `--canvas`, hover over the image to see the pointer position at the top of the sidebar. For example, `X 6.25   Y 3.50 in` means 6.25 inches from the left and 3.50 inches down from the top of the full canvas. The readout works with or without a grid. The desktop preview uses the mouse position on the high-resolution image. The terminal uses the center of the character cell, so zoom in for finer measurements.

## Finding where a color is used

Click a color and press `w`, or use **Where used** in the desktop window. Gold marks show everywhere that color appears. The sidebar lists the places, those with the most of the color first, with canvas coordinates and grid squares when you supply them. Press `n` and `p` to move the cursor through the places. Press `w` or Esc to finish.

Each place is one grid square, or about a twelfth of the longer side without a grid. The cursor lands on a matching pixel near the middle of the matches in that square.

- In the picker, a place contains pixels within the tolerance of the selected color (ΔE00 ≤ 2 at first). Change it with `[` and `]`. The color stays pinned while you visit places.
- In `--plan` mode, places show the numbered shade that covers the selected pixel. Click another color to switch, or press Enter to open that shade’s step.

Marks are brightest where the color fills an area and dimmer where it covers only part of it. Zoom in to see the exact pixels.

## Painting one numbered shade at a time

Run `--tui --plan` with a PNG. Add `--canvas 24x18 --unit in` for milliliters or omit the canvas to work in 100 relative parts for the whole painting. The default `--style standard` uses a 0.2 mm layer and includes 20% for handling. Use `thin` or `thick` to change the layer estimate.

The guide groups similar colors into shades and sorts them by area, largest first. Each painted pixel belongs to exactly one numbered shade, normally the one closest to it by ΔE00. On the Chicago PNGs, 95% of pixels are within ΔE00 4.5 of their shade. Shades covering less than 0.02% of the painting join a similar shade, unless they are distinct accents. To trade accuracy against the number of steps, change `REACH` in `paintlist/shades.py`. Gold marks show everywhere to apply the current shade. Zoom in to see individual spots. Press Space to compare with the original.

1. **Prepare** the whole batch using the listed ingredients. Each percentage is a share of this batch. Small amounts may round to less than 0.01 mL, so use the percentages for proportions.
2. **Save** the indicated reserve in a container marked with the color ID, such as `C001`. The arrows show how much goes to each later shade. The guide calculates reserves backward through the full sequence before displaying the first recipe.
3. **Paint now** with the rest. Press Enter when finished. Later recipes refer to stored containers by ID. A recipe uses one earlier mix when it can supply at least 10% of the batch while preserving the modeled tube proportions.

For example, `image_v1.png` on a 24 × 18 inch canvas at standard thickness has 131 steps. Prepare about 3.69 mL of C001, set aside 1.87 mL for C007 and C020, and paint with 1.81 mL. The painting takes about 66.9 mL in total. Adding all the “Prepare” amounts would count reused paint more than once.

| Key | Action |
| --- | --- |
| Enter | Record the displayed recipe as used, mark the step complete and advance |
| `p` / `n` | Browse backward or forward without changing completion |
| `u` | Reopen the current step and reverse its inventory entry |
| `g` | Type a step number and press Enter to jump |
| `l` / `i` | View the shade list or estimated stored mixes and their upcoming uses |
| Esc | Close a list or cancel a jump |
| `w` | Show where the color under the cursor is used. `p` / `n` then visit the places |
| `b` | Switch between using a stored mix and mixing entirely from tubes |
| Space / `c` | Toggle highlighting or show completed areas |
| Click / arrows | Choose where to zoom or move the cursor |
| `z` / `x` / `0` | Zoom in, zoom out or fit the whole image |
| Page Up / Page Down | Scroll the sidebar |
| `r` / `q` | Redraw or quit |

If a stored color is unavailable, press `b` before completing the step. The planned batch sizes stay fixed and the inventory leaves the unused reserve in stock. Inventory estimates assume the planned amounts and cannot account for spills or drying. To change a completed step's recorded recipe, reopen it first.

Progress saves automatically under `$XDG_STATE_HOME/paintlist/plans` (default `~/.local/state/paintlist/plans`). Reopen the same PNG with the same canvas size and style to resume. Progress belongs to one exact set of shades, so a version that groups colors differently starts a new plan. The plan uses decoded image content, so moving the file preserves progress. Recipe caches can be cleared separately.

## Painting with the interactive picker

Click the PNG or use the arrow keys to select a source pixel. Press `h` to pin the color before mixing paint. Gold marks show where you can use that color, even when you move the cursor or zoom. Press `0` to see the entire composition. The sidebar keeps the pinned recipe and reports the matching pixel count and percentage of the painted area.

| Key | Action |
| --- | --- |
| Click or arrows | Select a point or move one original pixel |
| `+` / `-` | Enlarge or shrink the square sample |
| `z` / `x` | Zoom in or out |
| `v` | View the selection at 1:1 source pixel scale |
| `0` | Fit the entire image |
| `w` | Pin the current color and list where it is used |
| `n` / `p` | Visit the next or previous place |
| `h` | Pin the current PNG sample or replace the previous pin |
| `[` / `]` | Narrow or widen the tolerance by one ΔE00 unit |
| `e` | Toggle exact RGB matching |
| `m` | Switch the reference between the pinned sample and its predicted paint mix |
| Space | Map the current PNG sample. Press again on the same color to exit |
| Esc | Exit map mode and clear the pin |
| `r` | Redraw the current view without changing the sample or zoom |
| `q` | Quit |

Space maps only the current sample. Selecting a different color clears this map. Press Space again to map the new color. To keep a color mapped while inspecting other pixels, use `h`. Space on a different sample replaces the held color. Esc always clears the map and the pin without changing your selection, sample size or zoom.

Letter shortcuts work in either case. If there is no active map, `e`, `m`, `[` and `]` start a map of the current painted sample. Only `h` and `w` keep it pinned when you select a different color. If no pixels match, the picture stays visible and the sidebar suggests increasing the tolerance.

The initial tolerance is ΔE00 ≤ 2. Start there and widen it until the highlighted areas include the shades you would paint together. The map compares individual source pixels with the pinned reference, even when you sampled a square. A square average can have zero exact matches. A dim zoomed-out mark can represent a single matching pixel, so zoom in to see its actual extent. Coverage is always calculated at the original resolution.

**Image resolution.** The picker detects Kitty or Sixel graphics both locally and over SSH. The sidebar identifies the active renderer. The picker opens with the entire PNG fitted to the preview. Select an area and press `z` to zoom in around it. Press `x` to zoom out or `0` to fit the full picture again.

On a local desktop where the terminal cannot show graphics, the picker and painting guide automatically open a resizable **Desktop** preview using Python's Tkinter. Its title shows the rendered pixel dimensions. The terminal shows a thumbnail of the same crop. Click in either view to select a point, use the same keyboard shortcuts in either window, or press `v` for one source pixel per desktop pixel. Closing the preview keeps the terminal session running. Use `--renderer compact` to stay in text mode from the start.

The desktop window has its own sidebar beside the image. Canvas coordinates stay visible above the scrollable recipe. Use the buttons below it to zoom and to show where the selected color is used. In `--plan` mode they also toggle highlighting, navigate steps and mark a step done. Both windows share the same state. If no desktop window opens, check that Python has Tkinter (`python3-tkinter` on Fedora).

In **Sixel** mode, gold arrows above the picture and along its left edge mark the sampled columns and rows. Follow them to their intersection. The guides move independently of the image so changing the sample size does not overwrite terminal graphics. Press `r` to restore the picture if your terminal clears it.

Inside **tmux**, the picker sends each Sixel preview as one complete image. It fits a palette of up to 256 colors to the visible image. If the result exceeds the default 1 MiB buffer, it can reduce the palette and detail. Sampling and recipes still use the original PNG. On Mintty, the picker restores the cached preview after a pause in clicking to repair lost rows. Use `--renderer compact` to avoid graphics transfers on slow SSH connections.

**Text** mode displays two vertically stacked colors per character cell. It remains available when Tkinter or the display is unavailable. The desktop window is disabled over SSH and inside tmux or screen. For high-resolution graphics in those sessions, the terminal must report Kitty graphics or Sixel. Sampling, recipe fitting and highlighting always use original PNG pixels.

## Performance and cache

You can navigate during initial palette analysis. **Target average** shows mean sRGB over the painted pixels, with partial transparency composited over white. **Quick mix** gives a mixture-library estimate while you navigate. The picker looks up saved results and refines new targets in the background after a 35 ms pause.

For a fixed target color the Kubelka-Munk mixing equations are linear in the paint volumes, so the solver computes the proportions for every group of four paints directly. It scores rounded recipes with CIEDE2000 and tries additional paint transfers for larger errors. It is an approximate search. Different mixtures can give nearly identical digital colors.

Image indexes and palettes are saved by decoded image content in `$XDG_CACHE_HOME/paintlist/images`. Recipes are shared by target RGB, palette, catalog and solver version in `$XDG_CACHE_HOME/paintlist/recipes.sqlite3`. The default cache root is `~/.cache`. Each solver version and paint setting has its own recipes, so changes to either recalculate automatically. The optional in-memory index for large square averages is limited to 128 MiB.

For a long painting session you can also prepare every distinct visible RGB in the background. This uses up to four additional processes and more disk space. It skips saved colors, so you can quit and resume with the same command. Ordinary selection works without waiting for this step.

```sh
./venv/bin/paintlist chicago_monet/image_v1.png --tui --precompute
```

To redo the calculations for one image, quit paintlist and reset its cache:

```sh
./venv/bin/paintlist --reset-cache chicago_monet/image_v2.png
```

This removes the image’s saved analysis and the recipes for its colors, including those from older versions. Painting progress is kept. Images share recipes for identical colors, so another image may recalculate a few. Recipes for averaged squares larger than one pixel can remain. To clear everything, delete the `paintlist` cache folder.

Run `./venv/bin/python -m tests.benchmark_picker` to measure the solver, map, cache and preview on the Chicago PNG. These timings exclude network and terminal output.

## Interpreting recipes and the shopping list

**Predicted mix** shows the result of the displayed recipe using only paints from this image’s shopping list. Measure the percentages by volume. For a 10 mL batch, for example, 25% means 2.5 mL. Smaller ΔE00 means a closer modeled match. “Exact modeled match” means the two swatches have identical 8-bit RGB values. Physical paint can differ from the prediction.

Supply the dimensions of the area receiving the image. A path alone prompts for dimensions in inches. Use `--unit cm` for centimeters. Paint volume assumes one layer at 0.1 mm (thin), 0.2 mm (standard), or 0.5 mm (thick), plus 20% for handling. Edit the defaults in `paintlist/analysis.py` to reflect your practice. Transparent areas are skipped. Partially transparent pixels count as painted area at their color over white.

The offline US catalog lists ten Gamblin Artist’s Oil Colors. Eligibility uses the manufacturer’s general artist oil color SDS classification for normal fine-art use. The catalog excludes lines and pigments assigned separate hazard sheets. Check the label on the specific tube. Run `catalog` for pigments, sources, digital color references, and sizes.

Pure paint and tint values are per-channel sRGB medians from the manufacturer’s photographed swatches, sampled at 45–53% and 85–93% of image width respectively, both at 5–14% of height. Embedded ICC profiles were converted to sRGB. The tool compares modeled mixtures to population-weighted CIELAB colors using CIEDE2000.

### Paint strength

Mixtures use the two-constant [Kubelka-Munk model](https://en.wikipedia.org/wiki/Kubelka%E2%80%93Munk_theory), the usual basis for paint matching. Each paint has an absorption K and a scattering S per volume. These add up in a mixture and their ratio gives the color, so a little black or phthalo darkens white far more than its volume suggests. The model works on three linear sRGB channels because no spectral measurements are available for these tubes.

K and S come from each paint’s pure and tint swatches plus `tint_share` in `paintlist/catalog.py`, the volume share of paint in the tint. Gamblin does not publish that share. The values are estimates: the concentration at which the closest pigment in Berns’ [artist acrylic dataset](https://grayskyimaging.com/wp-content/uploads/2022/06/Berns_Archiving_2022.pdf) reaches the same tint. Chromatic Black uses a mixture of its two component pigments. The acrylics stand in for oils, and Hansa Yellow Light for a different Hansa pigment, so expect strengths to be off by a noticeable factor for some tubes.

You can calibrate a paint with one test. Mix it into Titanium White until it matches the Tint patch on its swatch page (run `catalog` for links), then set `tint_share` to its share of the total volume. Chromatic Black is listed at 0.22, or about 1 part black to 3.5 parts white. **Add strong colors gradually and check the mix by eye.**

Tube counts minimize surplus volume, then the number of tubes. Prices and local shop inventory are outside the calculation.

Run the checks with `python -m unittest discover -s tests -v`.

Every shopping list includes an image color breakdown. To inspect colors without entering canvas dimensions, run:

```sh
python -m paintlist chicago_monet/image_v1.png --colors-only --swatches chicago-swatches.png
```

The table groups the image’s Lab bins into approximate hue families and sorts by visible area. Each row shows the most common bin’s representative sRGB hex and the modeled paint swatch for that shade. Mean ΔE00 measures the area-weighted color difference across the whole family, with zero indicating a perfect digital match. The optional PNG shows both swatches side by side. Use a new output filename for each chart.

Selection starts with all ten paints. A paint can be dropped only while the average match score stays within 0.25 points of the full catalog and every individual shade bin stays within 2 points. These tolerances apply to the modeled color difference with a small mixture-complexity cost. This preserves useful accent paints even for very small areas. Milliliter estimates use the actual area of each shade.
