"""Pixel preview for local desktops with text-only terminals."""
import os
import sys

from rich.text import Text
from textual import events


def open_preview(preview):
    if preview.app.is_headless:
        return None
    if any(os.environ.get(name) for name in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY", "TMUX", "STY")):
        return None
    if sys.platform not in ("win32", "darwin") and not os.environ.get("DISPLAY"):
        return None
    try:
        import tkinter as tk
        from PIL import ImageTk, _imagingtk  # ImageTk loads its optional extension on first use.
    except ImportError:
        return None
    try:
        root = tk.Tk()
    except tk.TclError:
        return None  # The display may be unavailable even with DISPLAY set.
    return DesktopPreview(preview, root)


class GuideSidebar:
    """Keep canvas coordinates and controls in view while the recipe scrolls."""

    def __init__(self, root, app):
        import tkinter as tk
        from tkinter import font, ttk

        background, foreground, accent = "#19212b", "#edf2f7", "#6bd1ff"
        self.bold = font.Font(root=root, font="TkDefaultFont")
        self.bold.configure(weight="bold")
        self.large = font.Font(root=root, font="TkFixedFont")
        self.large.configure(size=16, weight="bold")
        self.width = min(self.bold.measure("0" * 34) + 40, root.winfo_screenwidth() * 2 // 5)
        panel = tk.Frame(root, width=self.width, background=background)
        panel.pack(side="right", fill="y")
        panel.grid_propagate(False)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(3, weight=1)
        self.labels = {}
        fields = ((0, "coordinates", accent), (1, "view", "#b5c4d5"), (2, "warning", "#ffcf75"),
                  (4, "message", "#ffcf75"), (5, "status", "#b5c4d5"))
        for row, name, color in fields:
            label = tk.Label(panel, anchor="w", justify="left", bg=background, fg=color,
                             font=self.large if name == "coordinates" else "TkDefaultFont",
                             wraplength=self.width - 28, pady=5)
            label.grid(row=row, column=0, sticky="ew", padx=12)
            label.grid_remove()
            self.labels[name] = label
        if app.canvas.size:
            self.update("coordinates", app.position_text(None))

        body = tk.Frame(panel, bg=background)
        body.grid(row=3, column=0, sticky="nsew", pady=6)
        self.info = tk.Text(body, width=1, height=1, wrap="word", state="disabled",
                            font="TkDefaultFont", bg=background, fg=foreground, relief="flat",
                            highlightthickness=0, padx=14, spacing3=4, takefocus=False)
        scroll = ttk.Scrollbar(body, command=self.info.yview)
        scroll.pack(side="right", fill="y")
        self.info.configure(yscrollcommand=scroll.set)
        self.info.pack(fill="both", expand=True)
        self.info.tag_configure("bold", font=self.bold)
        self.info.tag_configure("yellow", foreground="#ffcf75")
        self.info.tag_configure("bold green", font=self.bold, foreground="#7edca5")

        actions = tk.Frame(panel, bg=background)
        actions.grid(row=6, column=0, sticky="ew", padx=10, pady=10)
        rows = (
            (("Zoom out", "x"), ("Fit", "0"), ("Zoom in", "z"), ("1:1", "v")),
            (("Highlight", "space"), ("Shades", "l"), ("Stock", "i"), ("Undo", "u")),
            (("Previous", "p"), ("Done", "enter"), ("Next", "n")),
        )
        for items in rows:
            bar = tk.Frame(actions, bg=background)
            bar.pack(fill="x")
            for col, (title, key) in enumerate(items):
                bar.columnconfigure(col, weight=1, uniform="button")
                button = tk.Button(bar, text=title, takefocus=False, relief="flat", bd=0,
                                   highlightthickness=0, cursor="hand2", padx=0,
                                   bg="#176286" if key == "enter" else "#304053", fg=foreground,
                                   activebackground="#46627c", activeforeground=foreground, pady=6,
                                   command=lambda key=key: app.post_message(events.Key(key, None)))
                button.grid(row=0, column=col, sticky="ew", padx=2, pady=2)

    def update(self, name, content):
        if name != "info":
            label = self.labels[name]
            label.configure(text=content)
            if content and not label.winfo_manager():
                label.grid()
            elif not content:
                label.grid_remove()
            return

        # Reuse the guide's formatted recipe, including its color swatches.
        text = Text.from_markup(content)
        self.info.configure(state="normal")
        self.info.delete("1.0", "end")
        self.info.insert("1.0", text.plain)
        for span in text.spans:
            if span.style.startswith("on #"):
                self.info.tag_configure(span.style, background=span.style[3:])
            self.info.tag_add(span.style, f"1.0+{span.start}c", f"1.0+{span.end}c")
        self.info.yview_moveto(0)
        self.info.configure(state="disabled")


class DesktopPreview:
    def __init__(self, preview, root):
        import tkinter as tk

        self.preview = preview
        self.root = root
        self.photo = None
        width = root.winfo_screenwidth() * 2 // 3
        if preview.guide:
            self.sidebar = GuideSidebar(root, preview.app)
            width = min(width, root.winfo_screenwidth() - self.sidebar.width - 40)
            root.minsize(self.sidebar.width + 160, 320)
        self.size = width, root.winfo_screenheight() * 3 // 4
        root.title("Paintlist")
        self.canvas = tk.Canvas(root, background="black", highlightthickness=0,
                                width=self.size[0], height=self.size[1])
        self.canvas.pack(fill="both", expand=True)
        self.picture = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<Configure>", self.resize)
        self.canvas.bind("<Button-1>", self.click)
        if preview.on_position:
            self.canvas.bind("<Motion>", self.motion)
            self.canvas.bind("<Leave>", self.leave)
        root.bind("<KeyPress>", self.key)
        root.protocol("WM_DELETE_WINDOW", preview.close_window)
        # Keep all Tk operations on Textual's main thread.
        self.timer = preview.set_interval(1 / 30, root.update)

    def close(self):
        self.timer.stop()
        self.photo = None
        self.root.destroy()

    def resize(self, event):
        if self.size != (event.width, event.height):
            self.size = event.width, event.height
            self.preview.request_update()

    def key(self, event):
        key = event.keysym.lower()
        key = {"return": "enter", "prior": "pageup", "next": "pagedown",
               "bracketleft": "left_square_bracket", "bracketright": "right_square_bracket"}.get(key, key)
        self.preview.app.post_message(events.Key(key, event.char or None))

    def click(self, event):
        self.preview.select_at(event.x, event.y, desktop=True)

    def motion(self, event):
        self.preview.track(event.x, event.y, desktop=True)

    def leave(self, event):
        self.preview.clear_pointer()

    def update_title(self, coordinates=None):
        if self.photo is not None:
            title = f"Paintlist · {self.photo.width()}×{self.photo.height()}"
            self.root.title(f"{title} · {coordinates}" if coordinates else title)

    def show(self, frame):
        from PIL import ImageTk

        self.photo = ImageTk.PhotoImage(frame, master=self.root)
        self.x = (self.size[0] - frame.width) // 2
        self.y = (self.size[1] - frame.height) // 2
        self.canvas.coords(self.picture, self.x, self.y)
        self.canvas.itemconfigure(self.picture, image=self.photo)
        self.update_title()

    def mark(self):
        app = self.preview.app
        left, top, w, h = self.preview.viewport[:4]
        sx, sy = self.photo.width() / w, self.photo.height() / h
        x = self.x + (app.x - left) * sx
        y = self.y + (app.y - top) * sy
        self.canvas.delete("marker")
        for color, width in (("black", 3), ("white", 1)):
            self.canvas.create_rectangle(x - 2, y - 2, x + app.side * sx + 2, y + app.side * sy + 2,
                                         outline=color, width=width, tags="marker")
