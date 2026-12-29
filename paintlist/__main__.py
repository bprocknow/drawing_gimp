import argparse
import math
import re

from PIL import Image, ImageCms

from .analysis import ALLOWANCE, THICKNESS, image_colors, fit_palette, load_image, tubes, volume
from .colors import color_range, save_swatches, show_colors
from .catalog import MANUFACTURER, PAINTS, TUBES, show_catalog


def dimensions(value, name="canvas"):
    parts = re.split(r"\s*[x×]\s*", value.lower().strip())
    if len(parts) == 2:
        try:
            width, height = map(float, parts)
            if min(width, height) > 0 and math.isfinite(width * height):
                return width, height
        except ValueError:
            pass
    raise ValueError(f"Enter positive {name} dimensions such as {'1x1' if name == 'grid' else '20x14'}.")


def main():
    parser = argparse.ArgumentParser(description="Estimate a shopping list of artist oil paints from a PNG.")
    parser.add_argument("image", help="PNG path, or 'catalog' to inspect the paints")
    parser.add_argument("--canvas", metavar="WIDTHxHEIGHT")
    parser.add_argument("--unit", choices=["in", "inch", "cm"], default="in",
                        help="Units for canvas size and grid spacing (default: inches).")
    parser.add_argument("--grid", metavar="WIDTHxHEIGHT",
                        help="Overlay a grid in --tui --plan with --canvas. Use 1x1 for one-unit squares.")
    parser.add_argument("--style", choices=THICKNESS, default="standard")
    parser.add_argument("--colors-only", action="store_true", help="Show the image colors without canvas sizing.")
    parser.add_argument("--swatches", metavar="NEW.png", help="Save a side-by-side PNG color chart.")
    parser.add_argument("--tui", action="store_true", help="Explore pixel colors and paint mixing recipes.")
    parser.add_argument("--plan", action="store_true",
                        help="Guide --tui through numbered shades. Add --canvas for paint volumes.")
    parser.add_argument("--renderer", choices=("auto", "compact", "graphics"),
                        help="Prefer Kitty or Sixel, then a local desktop preview if available. "
                             "Use compact for text only.")
    parser.add_argument("--precompute", action="store_true",
                        help="Cache every visible color recipe in the background during --tui.")
    parser.add_argument("--reset-cache", action="store_true",
                        help="Remove the saved recipes and analysis for this image, then exit. "
                             "Painting progress is kept.")
    args = parser.parse_args()
    if args.unit == "inch":
        args.unit = "in"
    if args.grid is not None and (not args.plan or not args.tui or args.canvas is None):
        parser.error("--grid requires --tui --plan and --canvas WIDTHxHEIGHT")
    if (args.renderer or args.precompute) and not args.tui:
        parser.error("--renderer and --precompute require --tui")
    if args.plan and not args.tui:
        parser.error("--plan requires --tui")
    if args.tui and (args.image == "catalog" or args.colors_only or args.swatches
                     or (args.canvas is not None and not args.plan)):
        parser.error("--tui takes an image without report options.")
    if args.reset_cache and (args.image == "catalog" or args.tui or args.colors_only or args.swatches
                             or args.canvas is not None):
        parser.error("--reset-cache takes only an image.")
    if args.image == "catalog":
        show_catalog()
        return
    try:
        if args.reset_cache:
            from .cache import cache_root
            from .reset import reset_cache
            recipes, analyses = reset_cache(load_image(args.image), cache_root())
            print(f"{args.image}: removed {recipes:,} saved recipe{'' if recipes == 1 else 's'} "
                  f"and {analyses} image {'analysis' if analyses == 1 else 'analyses'}. Painting progress was kept.")
            return
        if args.tui:
            from .picker import run_picker
            plan = None
            if args.plan:
                from .plan import Canvas
                size = dimensions(args.canvas) if args.canvas is not None else None
                grid = dimensions(args.grid, "grid") if args.grid is not None else None
                plan = Canvas(size, args.unit, args.style, grid)
                if not 0 < plan.total(1) < math.inf:
                    raise ValueError("Canvas dimensions exceed the supported range.")
            run_picker(args.image, args.renderer or "auto", args.precompute, plan=plan)
            return
        labs, weights, coverage = image_colors(args.image)
        usage, matches = fit_palette(labs, weights)
        groups = color_range(labs, weights, matches)
        if args.swatches:
            save_swatches(args.swatches, groups)
        if args.colors_only:
            show_colors(groups)
            return
        size = args.canvas or input(f"Canvas width x height ({args.unit}): ")
        width, height = dimensions(size)
        total = volume(width, height, args.unit, args.style, coverage)
        if not math.isfinite(total) or total <= 0:
            raise ValueError("Canvas dimensions exceed the supported range.")
    except EOFError:
        parser.error("Supply --canvas WIDTHxHEIGHT when running without interactive input.")
    except (ValueError, OSError, ImageCms.PyCMSError, Image.DecompressionBombError) as error:
        parser.error(str(error))
    print(f"{args.image} | {width:g} × {height:g} {args.unit} | {coverage:.1%} painted area")
    print(f"Estimated {total:.1f} mL at {THICKNESS[args.style]} mm ({args.style}), "
          f"including {ALLOWANCE:.0%} handling allowance. Assumes a white ground.")
    print(f"\n{MANUFACTURER} — Artist’s Oil Colors\n")
    print(f"{'Paint':<23} {'Estimated mL':>12}   Tubes to buy")
    for index in usage.argsort()[::-1]:
        amount = usage[index] * total
        if amount > 0:
            purchase = " + ".join(f"{count} × {size} mL" for count, size in zip(tubes(amount), TUBES) if count)
            estimate = f"{amount:.2f}" if amount >= 0.01 else "<0.01"
            print(f"{PAINTS[index].name:<23} {estimate:>12}   {purchase}")

    show_colors(groups)


if __name__ == "__main__":
    main()
