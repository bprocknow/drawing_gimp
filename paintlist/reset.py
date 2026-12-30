"""Remove one image's saved calculations, including those from older versions."""
from contextlib import closing
import sqlite3
from zipfile import BadZipFile

import numpy as np
from skimage.color import lab2rgb

from .analysis import summarize
from .mapping import TRANSPARENT, ColorIndex
from .shades import find_shades


def reset_cache(image, root):
    """Return the number of recipes and image analyses removed."""
    index = ColorIndex.build(image)
    labs, _, _ = summarize(image)
    # Plans use average shades, which need not occur as exact pixels.
    # Older versions averaged the bins from summarize.
    shades = np.vstack([np.rint(lab2rgb(labs) * 255).astype(int), find_shades(index)[0]]) @ [65536, 256, 1]
    targets = np.union1d(index.keys[index.keys != TRANSPARENT], shades).tolist()
    recipes = _remove_recipes(root / "recipes.sqlite3", targets)
    analyses = 0
    for path in (root / "images").glob("*.npz"):
        # File names depend on the version, so compare the pixels instead.
        try:
            with np.load(path, allow_pickle=False) as data:
                same = np.array_equal(data["keys"], index.keys) and np.array_equal(data["ids"], index.ids)
        except (BadZipFile, EOFError, OSError, ValueError, KeyError):
            continue
        if same:
            path.unlink()
            analyses += 1
    return recipes, analyses


def _remove_recipes(path, targets):
    if not path.exists():
        return 0
    try:
        with closing(sqlite3.connect(path, timeout=2, isolation_level=None)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='recipes'").fetchone():
                return 0
            db.execute("BEGIN IMMEDIATE")
            removed = 0
            for (palette,) in db.execute("SELECT DISTINCT palette FROM recipes").fetchall():
                removed += db.executemany("DELETE FROM recipes WHERE palette=? AND target=?",
                                          ((palette, target) for target in targets)).rowcount
            db.execute("COMMIT")
            if removed:
                db.execute("VACUUM")  # Return the space to the file system.
            return removed
    except sqlite3.Error as error:
        raise OSError(f"Could not reset {path}: {error}. Close paintlist and try again.") from error
