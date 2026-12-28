"""Session and on-disk cache of finished paint recipes."""
from collections import OrderedDict
from dataclasses import astuple
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import numpy as np

from .catalog import PAINTS
from .recipe import Recipe


def cache_root():
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "paintlist"


class RecipeCache:
    def __init__(self, palette, path=None):
        # Bump the version for changes to fitting, mixing, or rounding.
        signature = [2, [astuple(p) for p in PAINTS], list(map(int, palette))]
        self.namespace = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
        self.size = len(palette)
        self.memory = OrderedDict()
        self.db = None
        if path is None:
            path = cache_root() / "recipes.sqlite3"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(path, timeout=0, isolation_level=None)
            self.db.execute("CREATE TABLE IF NOT EXISTS recipes "
                            "(palette TEXT, target INTEGER, shares BLOB, rgb BLOB, error REAL, "
                            "PRIMARY KEY (palette, target)) WITHOUT ROWID")
        except (OSError, sqlite3.Error):
            self.close()

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None

    def _remember(self, rgb, recipe):
        self.memory[rgb] = recipe
        self.memory.move_to_end(rgb)
        if len(self.memory) > 4096:
            self.memory.popitem(last=False)

    def get(self, rgb):
        if rgb in self.memory:
            self.memory.move_to_end(rgb)
            return self.memory[rgb]
        if self.db is None:
            return None
        try:
            row = self.db.execute("SELECT shares, rgb, error FROM recipes WHERE palette=? AND target=?",
                                  (self.namespace, int.from_bytes(bytes(map(int, rgb)), "big"))).fetchone()
        except sqlite3.Error:
            return None
        if (row and isinstance(row[0], bytes) and len(row[0]) == 2 * self.size
                and isinstance(row[1], bytes) and len(row[1]) == 3
                and isinstance(row[2], (int, float))):
            recipe = Recipe(np.frombuffer(row[0], dtype="<u2").astype(int), tuple(row[1]), row[2])
            if recipe.tenths.sum() != 1000 or not 0 <= recipe.difference < np.inf:
                return None
            self._remember(rgb, recipe)
            return recipe

    def put(self, rgb, recipe):
        self._remember(rgb, recipe)
        if self.db is not None:
            try:
                self.db.execute("INSERT OR REPLACE INTO recipes VALUES (?, ?, ?, ?, ?)",
                                (self.namespace, int.from_bytes(bytes(map(int, rgb)), "big"),
                                 recipe.tenths.astype("<u2").tobytes(), bytes(map(int, recipe.rgb)),
                                 recipe.difference))
            except sqlite3.Error:
                pass  # Read-only or busy database; the session cache still works.

    def missing(self, keys):
        """Check one bounded chunk of packed RGBs without loading all recipes."""
        if self.db is None:
            raise sqlite3.OperationalError("Persistent recipe cache unavailable")
        placeholders = ",".join("?" for _ in keys)
        rows = self.db.execute(
            f"SELECT target FROM recipes WHERE palette=? AND target IN ({placeholders})",
            (self.namespace, *map(int, keys)))
        known = {row[0] for row in rows}
        return [int(key) for key in keys if key not in known]

    def store_batch(self, rows):
        if self.db is None:
            raise sqlite3.OperationalError("Persistent recipe cache unavailable")
        with self.db:
            self.db.execute("BEGIN")
            self.db.executemany("INSERT OR IGNORE INTO recipes VALUES (?, ?, ?, ?, ?)",
                                ((self.namespace, *row) for row in rows))
