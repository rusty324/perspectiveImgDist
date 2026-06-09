#!/usr/bin/env python3.12
"""Perspective distance measurement tool using homography."""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import math
import os

# ── Visual constants ────────────────────────────────────────────────────────
REF_COLORS  = ['#FF4444', '#44CC44', '#4488FF', '#FFCC00']
MEAS_COLOR  = '#FF8800'
POINT_R     = 6
LINE_W      = 2
ZOOM_STEP   = 1.25
MIN_ZOOM    = 0.05
MAX_ZOOM    = 20.0
LABEL_BG    = '#111111'
LABEL_FG    = '#FFFF00'
HIT_THRESH  = 10   # pixels


class PerspectiveMeasureApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Perspective Distance Measurer")
        self.root.geometry("1280x800")
        self.root.minsize(900, 600)

        # Image
        self.orig_image: Image.Image | None = None

        # Zoom / pan
        self.zoom  = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._pan_origin_mouse  = None   # (mx, my) at pan start
        self._pan_origin_offset = None   # (pan_x, pan_y) at pan start

        # Reference points – list of dicts:
        #   img_x, img_y  – position in original-image pixels
        # World coords are read live from self._ref_wx[i] / self._ref_wy[i] StringVars
        self.ref_pts: list[dict] = []
        self.H: np.ndarray | None = None   # homography (img → world)

        # Measurement lines – list of dicts:
        #   p1, p2 : (img_x, img_y)
        #   dist   : float
        self.meas_lines: list[dict] = []

        # Interaction
        self.mode         = 'idle'   # 'idle' | 'add_ref' | 'add_meas'
        self._meas_p1     = None     # first click of in-progress measure line
        self._drag_target = None     # {'type': 'ref'|'meas', 'idx': int, 'ep': 0|1}

        self._photo = None           # keep PhotoImage reference alive

        self._build_ui()
        self._bind_events()

    # ── UI construction ──────────────────────────────────────────────────────

    def _build_ui(self):
        # Menu bar
        menubar = tk.Menu(self.root)
        file_menu = tk.Menu(menubar, tearoff=False)
        file_menu.add_command(label="Open Image…",  command=self.open_image,  accelerator="Ctrl+O")
        file_menu.add_command(label="Clear",        command=self.clear_image, accelerator="Ctrl+W")
        file_menu.add_separator()
        file_menu.add_command(label="Exit",         command=self.root.quit,   accelerator="Ctrl+Q")
        menubar.add_cascade(label="File", menu=file_menu)
        self.root.config(menu=menubar)
        self.root.bind_all("<Control-o>", lambda _: self.open_image())
        self.root.bind_all("<Control-w>", lambda _: self.clear_image())
        self.root.bind_all("<Control-q>", lambda _: self.root.quit())

        # Outer frame
        outer = ttk.Frame(self.root)
        outer.pack(fill=tk.BOTH, expand=True)

        # ── Left column: toolbar + canvas + status ────────────────────────
        left = ttk.Frame(outer)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Toolbar
        tb = ttk.Frame(left, relief=tk.RAISED, borderwidth=1)
        tb.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(tb, text="Open",       command=self.open_image ).pack(side=tk.LEFT, padx=2, pady=3)
        ttk.Button(tb, text="Clear",      command=self.clear_image).pack(side=tk.LEFT, padx=2, pady=3)
        ttk.Separator(tb, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=3)
        ttk.Button(tb, text="Zoom +",     command=self.zoom_in    ).pack(side=tk.LEFT, padx=2, pady=3)
        ttk.Button(tb, text="Zoom −",     command=self.zoom_out   ).pack(side=tk.LEFT, padx=2, pady=3)
        ttk.Button(tb, text="Reset Zoom", command=self.reset_zoom ).pack(side=tk.LEFT, padx=2, pady=3)
        ttk.Separator(tb, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=3)

        # Mode-toggle buttons (keep references to update their look)
        self._btn_ref  = tk.Button(tb, text="Add Ref Points",     relief=tk.RAISED,
                                   command=self._toggle_add_ref)
        self._btn_ref.pack(side=tk.LEFT, padx=2, pady=3)

        self._btn_meas = tk.Button(tb, text="Add Measurement Line", relief=tk.RAISED,
                                   state=tk.DISABLED, command=self._toggle_add_meas)
        self._btn_meas.pack(side=tk.LEFT, padx=2, pady=3)

        ttk.Label(tb, text="  Esc = cancel mode", foreground='gray').pack(side=tk.LEFT, padx=6)

        # Canvas
        self.canvas = tk.Canvas(left, bg='#2b2b2b', cursor='crosshair')
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Status bar
        self._status = tk.StringVar(value="Open an image to begin.")
        ttk.Label(left, textvariable=self._status, anchor=tk.W,
                  relief=tk.SUNKEN, padding=(4, 2)).pack(side=tk.BOTTOM, fill=tk.X)

        # ── Right panel ───────────────────────────────────────────────────
        rp = ttk.Frame(outer, width=270, relief=tk.SUNKEN, borderwidth=1)
        rp.pack(side=tk.RIGHT, fill=tk.Y, padx=(3, 0))
        rp.pack_propagate(False)

        ttk.Label(rp, text="Reference Points",
                  font=('TkDefaultFont', 10, 'bold')).pack(pady=(10, 4))
        ttk.Label(rp, text="Enter world-space (X, Y) for each point.",
                  foreground='gray', wraplength=245, justify=tk.LEFT).pack(padx=8, pady=(0, 6))

        ref_container = ttk.Frame(rp)
        ref_container.pack(fill=tk.X, padx=8)

        self._ref_wx: list[tk.StringVar] = []
        self._ref_wy: list[tk.StringVar] = []
        self._ref_placed: list[tk.StringVar] = []

        for i in range(4):
            row = ttk.Frame(ref_container)
            row.pack(fill=tk.X, pady=3)
            color = REF_COLORS[i]

            # Colored label badge
            tk.Label(row, text=f"P{i+1}", bg=color, fg='#111',
                     width=3, relief=tk.RAISED, font=('TkDefaultFont', 9, 'bold')
                     ).pack(side=tk.LEFT, padx=(0, 6))

            ttk.Label(row, text="X:").pack(side=tk.LEFT)
            wx = tk.StringVar(value="0")
            ttk.Entry(row, textvariable=wx, width=6).pack(side=tk.LEFT, padx=(1, 5))

            ttk.Label(row, text="Y:").pack(side=tk.LEFT)
            wy = tk.StringVar(value="0")
            ttk.Entry(row, textvariable=wy, width=6).pack(side=tk.LEFT, padx=(1, 0))

            placed = tk.StringVar(value=" ○")
            ttk.Label(row, textvariable=placed, foreground='gray').pack(side=tk.LEFT, padx=(4, 0))

            self._ref_wx.append(wx)
            self._ref_wy.append(wy)
            self._ref_placed.append(placed)

        self._btn_compute = ttk.Button(rp, text="Compute Homography",
                                       command=self.compute_homography, state=tk.DISABLED)
        self._btn_compute.pack(pady=8, padx=8, fill=tk.X)

        self._h_status = tk.StringVar(value="")
        ttk.Label(rp, textvariable=self._h_status, foreground='#44AA44',
                  font=('TkDefaultFont', 9, 'bold')).pack(padx=8)

        ttk.Separator(rp, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=8, pady=10)

        ttk.Label(rp, text="Measurements",
                  font=('TkDefaultFont', 10, 'bold')).pack(pady=(0, 4))

        mf = ttk.Frame(rp)
        mf.pack(fill=tk.BOTH, expand=True, padx=8)
        sb = ttk.Scrollbar(mf, orient=tk.VERTICAL)
        self._meas_list = tk.Listbox(mf, height=10, yscrollcommand=sb.set, selectmode=tk.SINGLE)
        sb.config(command=self._meas_list.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self._meas_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ttk.Button(rp, text="Delete Selected", command=self._delete_meas).pack(pady=6, padx=8, fill=tk.X)
        ttk.Button(rp, text="Clear All Measurements", command=self._clear_meas).pack(padx=8, fill=tk.X)

    def _bind_events(self):
        c = self.canvas
        c.bind("<ButtonPress-1>",   self._on_click)
        c.bind("<B1-Motion>",       self._on_drag)
        c.bind("<ButtonRelease-1>", self._on_release)
        c.bind("<Motion>",          self._on_motion)
        c.bind("<MouseWheel>",      self._on_scroll)   # Windows / macOS
        c.bind("<Button-4>",        self._on_scroll)   # Linux scroll-up
        c.bind("<Button-5>",        self._on_scroll)   # Linux scroll-down
        self.root.bind("<Escape>",  lambda _: self._set_mode('idle'))
        self.canvas.bind("<Configure>", self._on_canvas_resize)

    # ── Image open / clear ────────────────────────────────────────────────

    def open_image(self):
        path = filedialog.askopenfilename(
            title="Open Image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tiff *.tif *.webp"),
                       ("All files", "*.*")])
        if not path:
            return
        try:
            img = Image.open(path).convert("RGB")
        except Exception as exc:
            messagebox.showerror("Error", f"Cannot open image:\n{exc}")
            return
        self.orig_image = img
        self._clear_overlays()
        self.canvas.update_idletasks()
        self._fit_to_canvas()
        self.redraw()
        self._status.set(f"Opened: {os.path.basename(path)}  ({img.width} × {img.height} px)")

    def clear_image(self):
        if self.orig_image and not messagebox.askyesno("Clear", "Clear the image and all annotations?"):
            return
        self.orig_image = None
        self._clear_overlays()
        self.canvas.delete('all')
        self._status.set("Cleared.")

    def _clear_overlays(self):
        self.ref_pts.clear()
        self.meas_lines.clear()
        self.H             = None
        self._meas_p1      = None
        self._drag_target  = None
        self._btn_compute.config(state=tk.DISABLED)
        self._btn_meas.config(state=tk.DISABLED)
        self._h_status.set("")
        self._meas_list.delete(0, tk.END)
        for sv in self._ref_placed:
            sv.set(" ○")
        self._set_mode('idle')

    # ── Zoom / pan ────────────────────────────────────────────────────────

    def _fit_to_canvas(self):
        if not self.orig_image:
            return
        cw = self.canvas.winfo_width()  or 800
        ch = self.canvas.winfo_height() or 600
        iw, ih = self.orig_image.size
        scale = min(cw / iw, ch / ih, 1.0)
        self.zoom  = scale
        self.pan_x = (cw - iw * scale) / 2
        self.pan_y = (ch - ih * scale) / 2

    def _on_canvas_resize(self, _event=None):
        if self.orig_image and self.zoom == 1.0:
            self._fit_to_canvas()
            self.redraw()

    def zoom_in(self):
        self._zoom_by(ZOOM_STEP)

    def zoom_out(self):
        self._zoom_by(1.0 / ZOOM_STEP)

    def reset_zoom(self):
        self._fit_to_canvas()
        self.redraw()

    def _zoom_by(self, factor, cx=None, cy=None):
        if not self.orig_image:
            return
        new_zoom = max(MIN_ZOOM, min(MAX_ZOOM, self.zoom * factor))
        if new_zoom == self.zoom:
            return
        if cx is None:
            cx = self.canvas.winfo_width()  / 2
            cy = self.canvas.winfo_height() / 2
        # Keep the image-point under the cursor fixed
        ix = (cx - self.pan_x) / self.zoom
        iy = (cy - self.pan_y) / self.zoom
        self.zoom   = new_zoom
        self.pan_x  = cx - ix * self.zoom
        self.pan_y  = cy - iy * self.zoom
        self.redraw()

    def _on_scroll(self, event):
        if not self.orig_image:
            return
        if event.num == 4:
            delta = 1
        elif event.num == 5:
            delta = -1
        else:
            delta = 1 if event.delta > 0 else -1
        self._zoom_by(ZOOM_STEP if delta > 0 else 1 / ZOOM_STEP, event.x, event.y)

    # ── Coordinate helpers ────────────────────────────────────────────────

    def _i2c(self, ix, iy):
        """Image-pixel → canvas-pixel."""
        return ix * self.zoom + self.pan_x, iy * self.zoom + self.pan_y

    def _c2i(self, cx, cy):
        """Canvas-pixel → image-pixel."""
        return (cx - self.pan_x) / self.zoom, (cy - self.pan_y) / self.zoom

    # ── Mode management ───────────────────────────────────────────────────

    def _set_mode(self, mode: str):
        self.mode     = mode
        self._meas_p1 = None
        self.canvas.delete('rubber_band')

        # Button relief feedback
        self._btn_ref.config( relief=tk.SUNKEN if mode == 'add_ref'  else tk.RAISED)
        self._btn_meas.config(relief=tk.SUNKEN if mode == 'add_meas' else tk.RAISED)

        if mode == 'idle':
            self._status.set("Idle – drag any point to move it; scroll to zoom; drag background to pan.")
        elif mode == 'add_ref':
            n = len(self.ref_pts)
            remaining = 4 - n
            if remaining > 0:
                self._status.set(f"Click on the image to place reference point P{n+1} ({remaining} remaining).")
            else:
                self._status.set("All 4 ref points placed. Drag them to reposition, or press Esc.")
        elif mode == 'add_meas':
            self._status.set("Click to set the START of a measurement line.")

    def _toggle_add_ref(self):
        if not self.orig_image:
            messagebox.showinfo("No image", "Open an image first.")
            return
        self._set_mode('idle' if self.mode == 'add_ref' else 'add_ref')

    def _toggle_add_meas(self):
        if self.H is None:
            messagebox.showwarning("No homography", "Compute the homography first.")
            return
        self._set_mode('idle' if self.mode == 'add_meas' else 'add_meas')

    # ── Canvas event handlers ─────────────────────────────────────────────

    def _hit_test(self, cx, cy):
        """Return drag-target dict for the nearest draggable point, or None."""
        best_d, best_t = HIT_THRESH, None
        for i, rp in enumerate(self.ref_pts):
            px, py = self._i2c(rp['img_x'], rp['img_y'])
            d = math.hypot(cx - px, cy - py)
            if d < best_d:
                best_d = d
                best_t = {'type': 'ref', 'idx': i, 'ep': 0}
        for i, ml in enumerate(self.meas_lines):
            for ep, pt in enumerate([ml['p1'], ml['p2']]):
                px, py = self._i2c(*pt)
                d = math.hypot(cx - px, cy - py)
                if d < best_d:
                    best_d = d
                    best_t = {'type': 'meas', 'idx': i, 'ep': ep}
        return best_t

    def _on_click(self, event):
        if not self.orig_image:
            return
        cx, cy = event.x, event.y
        ix, iy = self._c2i(cx, cy)

        # Drag-initiation always wins regardless of mode
        hit = self._hit_test(cx, cy)
        if hit:
            self._drag_target = hit
            self.canvas.config(cursor='fleur')
            return

        if self.mode == 'add_ref':
            if len(self.ref_pts) < 4:
                self.ref_pts.append({'img_x': ix, 'img_y': iy})
                idx = len(self.ref_pts) - 1
                self._ref_placed[idx].set(" ●")
                self.redraw()
                if len(self.ref_pts) == 4:
                    self._btn_compute.config(state=tk.NORMAL)
                    self._status.set("All 4 ref points placed. Enter world coords, then click 'Compute Homography'.")
                else:
                    n = len(self.ref_pts)
                    self._status.set(f"P{n} placed. Click to place P{n+1} ({4-n} remaining).")
            else:
                self._status.set("All 4 ref points placed. Drag to reposition, or press Esc.")

        elif self.mode == 'add_meas':
            if self.H is None:
                messagebox.showwarning("No homography", "Compute the homography first.")
                return
            if self._meas_p1 is None:
                self._meas_p1 = (ix, iy)
                self._status.set("Start point set. Click to place the END point.")
                self.redraw()
            else:
                p2   = (ix, iy)
                dist = self._world_dist(self._meas_p1, p2)
                self.meas_lines.append({'p1': self._meas_p1, 'p2': p2, 'dist': dist})
                self._meas_p1 = None
                self.canvas.delete('rubber_band')
                self._refresh_meas_list()
                self.redraw()
                self._status.set(f"Line {len(self.meas_lines)} added: {dist:.4f}. Click to start another, or press Esc.")

        else:
            # Idle mode: start panning
            self._pan_origin_mouse  = (cx, cy)
            self._pan_origin_offset = (self.pan_x, self.pan_y)
            self.canvas.config(cursor='fleur')

    def _on_drag(self, event):
        if not self.orig_image:
            return
        cx, cy = event.x, event.y
        ix, iy = self._c2i(cx, cy)

        if self._drag_target:
            t = self._drag_target
            if t['type'] == 'ref':
                self.ref_pts[t['idx']]['img_x'] = ix
                self.ref_pts[t['idx']]['img_y'] = iy
                if self.H is not None:
                    self.compute_homography(silent=True)
            else:
                ml = self.meas_lines[t['idx']]
                key = 'p1' if t['ep'] == 0 else 'p2'
                ml[key] = (ix, iy)
                if self.H is not None:
                    ml['dist'] = self._world_dist(ml['p1'], ml['p2'])
                    self._refresh_meas_list()
            self.redraw()

        elif self._pan_origin_mouse:
            dx = cx - self._pan_origin_mouse[0]
            dy = cy - self._pan_origin_mouse[1]
            self.pan_x = self._pan_origin_offset[0] + dx
            self.pan_y = self._pan_origin_offset[1] + dy
            self.redraw()

    def _on_release(self, event):
        self._drag_target        = None
        self._pan_origin_mouse   = None
        self._pan_origin_offset  = None
        self.canvas.config(cursor='crosshair')

    def _on_motion(self, event):
        if not self.orig_image:
            return
        cx, cy = event.x, event.y
        ix, iy = self._c2i(cx, cy)

        # Cursor hint
        if self._hit_test(cx, cy) and not self._drag_target:
            self.canvas.config(cursor='fleur')
        elif not self._drag_target and not self._pan_origin_mouse:
            self.canvas.config(cursor='crosshair')

        # Rubber-band line when placing a measure line
        self.canvas.delete('rubber_band')
        if self._meas_p1 and self.mode == 'add_meas':
            p1cx, p1cy = self._i2c(*self._meas_p1)
            self.canvas.create_line(p1cx, p1cy, cx, cy,
                                    fill=MEAS_COLOR, width=LINE_W,
                                    dash=(6, 4), tags='rubber_band')

        iw, ih = self.orig_image.size
        in_image = 0 <= ix <= iw and 0 <= iy <= ih
        coord_str = f"({ix:.0f}, {iy:.0f})" if in_image else "(outside)"
        self._status.set(f"Image coords: {coord_str}   Zoom: {self.zoom:.2f}×")

    # ── Homography ────────────────────────────────────────────────────────

    def compute_homography(self, silent=False):
        if len(self.ref_pts) < 4:
            if not silent:
                messagebox.showwarning("Need 4 points", "Place all 4 reference points first.")
            return
        try:
            img_pts   = np.array([[rp['img_x'], rp['img_y']] for rp in self.ref_pts], dtype=np.float32)
            world_pts = []
            for i in range(4):
                try:
                    wx = float(self._ref_wx[i].get())
                    wy = float(self._ref_wy[i].get())
                except ValueError:
                    if not silent:
                        messagebox.showerror("Bad input", f"World coordinates for P{i+1} must be numbers.")
                    return
                world_pts.append([wx, wy])
            world_pts = np.array(world_pts, dtype=np.float32)

            H, _ = cv2.findHomography(img_pts, world_pts)
            if H is None:
                if not silent:
                    messagebox.showerror("Failed", "Could not compute homography.\n"
                                         "Check that no three points are collinear.")
                return
            self.H = H

            # Recompute all existing distances with new H
            for ml in self.meas_lines:
                ml['dist'] = self._world_dist(ml['p1'], ml['p2'])
            self._refresh_meas_list()
            self._btn_meas.config(state=tk.NORMAL)
            self._h_status.set("Homography ready ✓")
            if not silent:
                self._status.set("Homography computed. You can now add measurement lines.")
            self.redraw()
        except Exception as exc:
            if not silent:
                messagebox.showerror("Error", str(exc))

    def _world_dist(self, p1, p2) -> float:
        if self.H is None:
            return 0.0
        pts = np.array([[[p1[0], p1[1]]], [[p2[0], p2[1]]]], dtype=np.float32)
        tw  = cv2.perspectiveTransform(pts, self.H)
        return float(np.linalg.norm(tw[1][0] - tw[0][0]))

    # ── Measurement list ──────────────────────────────────────────────────

    def _refresh_meas_list(self):
        self._meas_list.delete(0, tk.END)
        for i, ml in enumerate(self.meas_lines):
            self._meas_list.insert(tk.END, f"Line {i+1}:  {ml['dist']:.4f}")

    def _delete_meas(self):
        sel = self._meas_list.curselection()
        if not sel:
            return
        del self.meas_lines[sel[0]]
        self._refresh_meas_list()
        self.redraw()

    def _clear_meas(self):
        if self.meas_lines and not messagebox.askyesno("Clear", "Remove all measurement lines?"):
            return
        self.meas_lines.clear()
        self._refresh_meas_list()
        self.redraw()

    # ── Drawing ───────────────────────────────────────────────────────────

    def redraw(self):
        if not self.orig_image:
            return
        self.canvas.delete('all')

        # ── Image ──
        iw, ih = self.orig_image.size
        dw = max(1, int(iw * self.zoom))
        dh = max(1, int(ih * self.zoom))
        img_disp = self.orig_image.resize((dw, dh), Image.LANCZOS)
        self._photo = ImageTk.PhotoImage(img_disp)
        self.canvas.create_image(self.pan_x, self.pan_y, anchor=tk.NW, image=self._photo)

        # ── Reference quadrilateral outline ──
        n = len(self.ref_pts)
        if n >= 2:
            pts_c = [self._i2c(rp['img_x'], rp['img_y']) for rp in self.ref_pts]
            edges = range(n - 1) if n < 4 else range(4)
            for i in edges:
                j = (i + 1) % n
                self.canvas.create_line(pts_c[i][0], pts_c[i][1],
                                        pts_c[j][0], pts_c[j][1],
                                        fill='white', width=1, dash=(5, 4))

        # ── Reference points ──
        for i, rp in enumerate(self.ref_pts):
            cx, cy = self._i2c(rp['img_x'], rp['img_y'])
            color  = REF_COLORS[i]
            self._draw_point(cx, cy, color, outline='white')
            # Label
            tid = self.canvas.create_text(cx + POINT_R + 4, cy, text=f"P{i+1}",
                                          fill=color, anchor=tk.W,
                                          font=('TkDefaultFont', 9, 'bold'))
            bb = self.canvas.bbox(tid)
            if bb:
                self.canvas.create_rectangle(bb[0]-2, bb[1]-1, bb[2]+2, bb[3]+1,
                                             fill='#1a1a1a', outline='')
                self.canvas.tag_raise(tid)

        # ── In-progress measure first point ──
        if self._meas_p1:
            cx, cy = self._i2c(*self._meas_p1)
            self._draw_point(cx, cy, MEAS_COLOR, outline='white')

        # ── Measurement lines ──
        for i, ml in enumerate(self.meas_lines):
            p1cx, p1cy = self._i2c(*ml['p1'])
            p2cx, p2cy = self._i2c(*ml['p2'])

            self.canvas.create_line(p1cx, p1cy, p2cx, p2cy,
                                    fill=MEAS_COLOR, width=LINE_W)
            self._draw_point(p1cx, p1cy, MEAS_COLOR, outline='white')
            self._draw_point(p2cx, p2cy, MEAS_COLOR, outline='white')

            # Distance label at midpoint
            mx = (p1cx + p2cx) / 2
            my = (p1cy + p2cy) / 2
            label = f"{ml['dist']:.3f}"
            tid = self.canvas.create_text(mx, my, text=label,
                                          fill=LABEL_FG,
                                          font=('TkDefaultFont', 10, 'bold'))
            bb = self.canvas.bbox(tid)
            if bb:
                pad = 4
                self.canvas.create_rectangle(bb[0]-pad, bb[1]-pad,
                                             bb[2]+pad, bb[3]+pad,
                                             fill=LABEL_BG, outline=MEAS_COLOR, width=1)
                self.canvas.tag_raise(tid)

    def _draw_point(self, cx, cy, fill, outline='white'):
        r = POINT_R
        self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r,
                                fill=fill, outline=outline, width=1.5)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    root = tk.Tk()
    PerspectiveMeasureApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
