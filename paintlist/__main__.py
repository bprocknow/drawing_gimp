import argparse
import math
import re

from PIL import Image, ImageCms

from .analysis import ALLOWANCE, THICKNESS, image_colors, fit_palette, tubes, volume
from .colors import color_range, save_swatches, show_colors
from .catalog import MANUFACTURER, PAINTS, TUBES, show_catalog


def dimensions(value):
    parts = re.split(r"\s*[x×]\s*", value.lower().strip())
    if len(parts) == 2:
        try:
            width, height = map(float, parts)
            if min(width, height) > 0 and math.isfinite(width * height):
                return width, height
        except ValueError:
            pass
    raise ValueError("Enter positive canvas dimensions such as 20x14.")


def main():
    parser = argparse.ArgumentParser(description="Estimate a shopping list of artist oil paints from a PNG.")
    parser.add_argument("image", help="PNG path, or 'catalog' to inspect the paints")
    parser.add_argument("--canvas", metavar="WIDTHxHEIGHT")
    parser.add_argument("--unit", choices=["in", "cm"], default="in")
    parser.add_argument("--style", choices=THICKNESS, default="standard")
    parser.add_argument("--colors-only", action="store_true", help="Show the image colors without canvas sizing.")
    parser.add_argument("--swatches", metavar="NEW.png", help="Save a side-by-side PNG color chart.")
    parser.add_argument("--tui", action="store_true", help="Explore pixel colors and paint mixing recipes.")
    args = parser.parse_args()
    if args.tui and (args.image == "catalog" or args.colors_only or args.swatches or args.canvas):
        parser.error("--tui takes an image without report options.")
    if args.image == "catalog":
        show_catalog()
        return
    try:
        if args.tui:
            from .picker import run_picker
            run_picker(args.image)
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
