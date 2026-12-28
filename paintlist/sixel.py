"""Encode each preview as a single Sixel raster."""

import os
import subprocess

import numpy as np
from PIL import Image
from rich.control import Control

# tmux discards a control sequence when it reaches its default input-buffer-size.
_MAX_SEQUENCE = 1 << 20


def mintty_client():
    """tmux masks the SSH client's terminal name in TERM."""
    if not os.environ.get("TMUX"):
        return False
    try:
        client = subprocess.check_output(
            ["tmux", "display-message", "-p", "#{client_termtype}"],
            stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=.5)
    except (OSError, subprocess.SubprocessError):
        return False
    return client.lower().startswith(b"mintty")


def _painting_palette(canvas):
    """Cover the color range, then fit each entry to the pixels that use it."""
    # Use evenly spaced source pixels to bound the cost of palette selection.
    # Dithering adds noise and makes Sixel runs much harder to compress.
    sample = canvas.resize((min(448, canvas.width), min(336, canvas.height)),
                           Image.Resampling.NEAREST)
    palette = sample.quantize(method=Image.Quantize.MAXCOVERAGE)
    indexed = canvas.quantize(palette=palette, dither=Image.Dither.NONE)
    ids = np.asarray(indexed).ravel()
    counts = np.maximum(1, np.bincount(ids, minlength=256))
    channels = np.asarray(canvas).reshape(-1, 3).T
    means = [np.bincount(ids, weights=c, minlength=256) / counts for c in channels]
    indexed.putpalette(np.rint(np.array(means).T).astype("uint8").tobytes())
    return indexed


def encode_view(frames, box, size, mask, canvas_size, origin):
    from textual_image._sixel import SixelOptions, image_to_sixels

    frame = frames.render(box, size, mask)
    # Cover unused space after zoom, too. Separate rasters can replace each
    # other on the client, even when they occupy adjacent columns.
    canvas = Image.new("RGB", canvas_size, "black")
    canvas.paste(frame)
    move = Control.move_to(*origin).segment.text
    if not os.environ.get("TMUX"):
        return frame, move + image_to_sixels(canvas)

    # Erasing one cell at the image origin retires tmux's previous raster.
    # Otherwise it can replay every old zoom and overlay on the next redraw.
    prefix = move + "\x1b[X"
    # Keep the highlight color exact on maps, including isolated pixels
    # which would not necessarily appear in a palette sample.
    indexed = _painting_palette(canvas) if mask is None and not canvas.getcolors(256) else canvas
    data = image_to_sixels(indexed)
    if len(data) < _MAX_SEQUENCE:
        return frame, prefix + data

    # Try a smaller palette first. For unusually noisy or large views, render
    # at coarser resolution and expand back to the same terminal footprint.
    # Re-render from the mask so isolated gold highlights survive this step.
    detail = size
    while True:
        data = image_to_sixels(canvas, SixelOptions(colors=128))
        if len(data) < _MAX_SEQUENCE:
            return frame, prefix + data
        if detail == (1, 1):
            raise ValueError("Sixel preview exceeds tmux's buffer. Try --renderer compact.")
        detail = tuple(max(1, n // 2) for n in detail)
        reduced = frames.render(box, detail, mask)
        canvas.paste(reduced.resize(size, Image.Resampling.NEAREST))
