"""Gamblin Artist's Oil Colors, US catalog, checked 2026-12-01."""
from dataclasses import dataclass

PRODUCTS = "https://gamblincolors.com/oil-painting/color/artist-grade-oil-colors/"
SDS = "https://gamblincolors.com/wp-content/uploads/2023/05/SDS-Gamblin-Artist-Oil-Color-General-2023.pdf"
SIZES = "https://www.gamblincolors.com/wp-content/uploads/2023/06/Gamblin-Catalog-and-Materials-Resource-2023.pdf"
MANUFACTURER = "Gamblin Artists Colors"
TUBES = (37, 150)


@dataclass(frozen=True)
class Paint:
    name: str
    pigments: str
    card: str
    rgb: tuple
    tint: tuple | None
    # Estimated volume share of this paint in its tint swatch (rest is white).
    # Lower means a stronger paint. See "Paint strength" in the README.
    tint_share: float = 1

    @property
    def swatch_url(self):
        return f"https://gamblincolors.com/wp-content/uploads/2016/01/{self.card}-1200x857.jpg"


WHITE = Paint("Titanium White", "PW6", "TW", (232, 230, 225), None)
PAINTS = (
    WHITE,
    Paint("Yellow Ochre", "PY43", "YO", (150, 99, 1), (204, 160, 87), 0.57),
    Paint("Hansa Yellow Light", "PY3", "HYL", (254, 220, 1), (253, 231, 133), 0.06),
    Paint("Burnt Sienna", "PBr7", "BS", (106, 53, 40), (194, 134, 110), 0.31),
    Paint("Burnt Umber", "PBr7", "BU", (80, 55, 43), (216, 190, 173), 0.05),
    Paint("Quinacridone Magenta", "PR122", "QM", (95, 0, 40), (214, 104, 183), 0.17),
    Paint("Phthalo Blue", "PB15:2", "PB", (15, 18, 30), (53, 123, 194), 0.22),
    Paint("Ultramarine Blue", "PB29", "UB", (18, 17, 26), (117, 145, 193), 0.21),
    Paint("Phthalo Green", "PG7", "PG", (14, 25, 28), (53, 178, 142), 0.31),
    Paint("Chromatic Black", "PG36, PV19", "CHB", (7, 2, 1), (121, 125, 121), 0.22),
)


def show_catalog():
    print(f"{MANUFACTURER} — Artist’s Oil Colors (US), checked 2026-12-01")
    print("General Artist Oil Color SDS classification for fine art painting: not classified as hazardous.")
    print(f"Products: {PRODUCTS}\nSafety: {SDS}\nTube sizes: {SIZES}")
    for paint in PAINTS:
        print(f"{paint.name} | {paint.pigments} | digital sRGB {paint.rgb} | "
              f"tint {paint.tint or '—'} | 37, 150 mL\n  {paint.swatch_url}")
