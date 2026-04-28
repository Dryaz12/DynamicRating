"""
Eyes On The Power - Thermal Monitoring Dashboard
ELEN 4998 Senior Design : E1
Marquette University

Team:
    Samuel Winn,        COEN
    Kaden Keller,       ELEN
    Danny Ryazanov,     ELEN
    Hubert Mendrycki,   ELEN

Author of this program: Danny Ryazanov

Laptop-side monitoring software for our senior design project with
Dynamic Ratings. The embedded side (FLIR Lepton -> custom PCB ->
Raspberry Pi / ESP32) sends thermal data to this program over USB
serial or Bluetooth. This program:

    * Receives the thermal frames
    * Renders them with an iron-style colormap
    * Tracks 3 measurement ROIs (one per phase of the switchgear)
    * Computes Low / Avg / High for each phase
    * Classifies system status against operator thresholds
    * Plots trends over time
    * Logs everything to CSV

Run it with:
    python eyes_on_the_power.py

Leave the Source dropdown on "Simulation" to test with a synthetic
switchgear scene that heats up Phase 1 -> 2 -> 3 in a cycle so you
can see the dashboard catch each one.
"""

import csv
import math
import os
import queue
import random
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image, ImageTk, ImageFilter

# pyserial is optional - we only need it when the user picks a real port.
try:
    import serial
    from serial.tools import list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False


# ---------------------------------------------------------------------------
# Constants / theme
# ---------------------------------------------------------------------------
APP_TITLE       = "Eyes On The Power - Thermal Monitoring"
LOGO_FILENAME   = "dynamic_ratings_logo.jpg"
SCENE_FILENAME  = "switchgear_reference.jpg"

# Light blue color palette tuned to the Dynamic Ratings logo blue.
COLOR_BG        = "#E6F2FB"
COLOR_PANEL     = "#FFFFFF"
COLOR_PANEL_ALT = "#F2F8FD"
COLOR_BORDER    = "#B9D6EC"
COLOR_ACCENT    = "#1F4E8C"
COLOR_ACCENT_2  = "#2E7DC4"
COLOR_TEXT      = "#0E2A47"
COLOR_TEXT_DIM  = "#476079"

COLOR_NORMAL    = "#2E8B57"   # green
COLOR_WARNING   = "#E0A800"   # amber
COLOR_CRITICAL  = "#C0392B"   # red
COLOR_OFFLINE   = "#7F8C8D"

# Default thermal alarm thresholds (deg C). Operator can adjust live.
DEFAULT_WARN_C  = 60.0
DEFAULT_CRIT_C  = 80.0

# Frames in a row a threshold has to be crossed before raising an alarm.
ALARM_PERSISTENCE_FRAMES = 3

# Rendering resolution of the synthetic scene. Lepton 3.5 native is 160x120
# but for the simulation we render larger so the switchgear backdrop reads
# clearly during the demo.
THERMAL_W = 320
THERMAL_H = 240

# Trend plot keeps this many seconds of history.
TREND_HISTORY_SEC = 120

# Three phase ROIs as fractions of frame (x0, y0, x1, y1). These line up
# with the three vertical fuse cylinders in the switchgear photo.
PHASE_ROIS_FRAC = [
    (0.10, 0.30, 0.32, 0.95),   # Phase 1 (left)
    (0.40, 0.30, 0.60, 0.95),   # Phase 2 (middle)
    (0.68, 0.30, 0.90, 0.95),   # Phase 3 (right)
]
PHASE_NAMES = ["Phase 1", "Phase 2", "Phase 3"]


# ---------------------------------------------------------------------------
# Data source: Switchgear simulator
# ---------------------------------------------------------------------------
class SwitchgearSimulator:
    """Synthesizes a 3-phase switchgear thermal scene.

    Uses the visible-light reference photo as a structural template. A
    grayscale version of the photo provides emissivity/structure variation
    so the simulated frame looks like real switchgear instead of a flat
    gradient. A baseline temperature is added, then each of the 3 phases
    contributes a localized heat signature (a vertical hot bar over its
    fuse cylinder).

    Phases cycle through being the "hot" phase one at a time so the
    dashboard demo shows each phase rising, peaking, and cooling. This
    matches a realistic switchgear failure mode where one phase develops
    a bad connection and runs significantly hotter than the others.
    """

    # Seconds each phase spends as the active "hot" phase.
    PHASE_DURATION_SEC = 18.0
    # Peak hot-phase temperature (deg C) at the worst point.
    HOT_PEAK_C  = 92.0
    # "Warm" phase temperature (the others run a bit warm too).
    WARM_C      = 38.0
    # Ambient enclosure temperature.
    AMBIENT_C   = 26.0

    def __init__(self, scene_path=None):
        self._t0 = time.time()
        self._noise_rng = np.random.default_rng()

        # Build coordinate grids once.
        yy, xx = np.mgrid[0:THERMAL_H, 0:THERMAL_W].astype(np.float32)
        self._xx = xx
        self._yy = yy

        # Pre-build a structure map from the reference photo. If the photo
        # isn't available we fall back to a soft gradient so the simulator
        # still works.
        self._structure = self._load_structure(scene_path)

        # ROI pixel boxes
        self.phase_boxes = []
        for fx0, fy0, fx1, fy1 in PHASE_ROIS_FRAC:
            self.phase_boxes.append((
                int(fx0 * THERMAL_W), int(fy0 * THERMAL_H),
                int(fx1 * THERMAL_W), int(fy1 * THERMAL_H),
            ))

        # Phase center (cx, cy) for the heat signature of each fuse cylinder.
        self._phase_centers = []
        for x0, y0, x1, y1 in self.phase_boxes:
            self._phase_centers.append(((x0 + x1) / 2.0, (y0 + y1) / 2.0))

    def _load_structure(self, scene_path):
        if not scene_path or not os.path.exists(scene_path):
            # Soft top-to-bottom gradient as a fallback.
            grad = np.linspace(0.55, 1.0, THERMAL_H, dtype=np.float32)
            return np.tile(grad[:, None], (1, THERMAL_W))
        try:
            img = Image.open(scene_path).convert("L")
            img = img.resize((THERMAL_W, THERMAL_H), Image.LANCZOS)
            img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
            arr = np.asarray(img, dtype=np.float32) / 255.0
            # Compress range so the structure modulates temperature gently.
            arr = 0.65 + 0.35 * arr
            return arr
        except Exception:
            grad = np.linspace(0.55, 1.0, THERMAL_H, dtype=np.float32)
            return np.tile(grad[:, None], (1, THERMAL_W))

    def get_phase_boxes(self):
        return list(self.phase_boxes)

    def _phase_levels(self, t):
        """Return per-phase peak temperature for time t.

        One phase is "active" (hot) at any moment, the others sit at warm.
        Phases ramp up smoothly, hold near peak, and ramp back down as the
        next one rises. Looks much more like real equipment than a step.
        """
        cycle  = self.PHASE_DURATION_SEC * len(PHASE_ROIS_FRAC)
        local  = t % cycle
        levels = []
        for i in range(len(PHASE_ROIS_FRAC)):
            # Position inside this phase's slot (-0.5 ... +0.5)
            slot_center = (i + 0.5) * self.PHASE_DURATION_SEC
            offset = local - slot_center
            half = self.PHASE_DURATION_SEC / 2.0
            # Smooth bell curve so heat ramps up and back down.
            x = max(-1.0, min(1.0, offset / half))
            bell = math.cos(x * math.pi / 2.0) ** 2 if abs(x) <= 1.0 else 0.0
            level = self.WARM_C + (self.HOT_PEAK_C - self.WARM_C) * bell
            levels.append(level)
        return levels

    def read_frame(self):
        t = time.time() - self._t0

        # Start with ambient modulated by structure.
        frame = self.AMBIENT_C + 6.0 * (self._structure - 0.6)

        # Add per-phase heat signatures.
        levels = self._phase_levels(t)
        for (cx, cy), peak in zip(self._phase_centers, levels):
            # Vertical elongated Gaussian over the fuse cylinder.
            sigma_x = 22.0
            sigma_y = 55.0
            blob = (peak - self.AMBIENT_C) * np.exp(
                -((self._xx - cx) ** 2) / (2 * sigma_x * sigma_x)
                -((self._yy - cy) ** 2) / (2 * sigma_y * sigma_y)
            )
            frame = np.maximum(frame, self.AMBIENT_C + blob)

        # Sensor noise.
        frame += self._noise_rng.normal(0.0, 0.3,
                                        frame.shape).astype(np.float32)
        return frame.astype(np.float32)


# ---------------------------------------------------------------------------
# Data source: Serial (real hardware path)
# ---------------------------------------------------------------------------
class SerialReader:
    """Reads thermal frames from the Pi/ESP32 over a serial port.

    Two packet formats are supported, picked automatically:

    1. Per-frame summary text from the presentation example:
           TEMP=72.3;STATUS=OK
       In this mode there is no full image, so we render a uniform frame
       at the reported temperature. Useful for early integration testing.

    2. Full frame, prefixed with FRAME and CSV pixels:
           FRAME,<W>,<H>,<W*H comma separated values>\\n
       This is what the final firmware will send.
    """

    def __init__(self, port, baud=115200):
        self.port = port
        self.baud = baud
        self._ser = None

    def open(self):
        if not SERIAL_AVAILABLE:
            raise RuntimeError("pyserial is not installed (pip install pyserial)")
        self._ser = serial.Serial(self.port, self.baud, timeout=1.0)

    def close(self):
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None

    def get_phase_boxes(self):
        # Default ROI placement same as simulator, scaled to render resolution.
        boxes = []
        for fx0, fy0, fx1, fy1 in PHASE_ROIS_FRAC:
            boxes.append((
                int(fx0 * THERMAL_W), int(fy0 * THERMAL_H),
                int(fx1 * THERMAL_W), int(fy1 * THERMAL_H),
            ))
        return boxes

    def read_frame(self):
        if self._ser is None:
            return None
        line = self._ser.readline().decode(errors="ignore").strip()
        if not line:
            return None

        if line.startswith("FRAME"):
            parts = line.split(",")
            try:
                w = int(parts[1])
                h = int(parts[2])
                pixels = np.array([float(x) for x in parts[3:3 + w * h]],
                                  dtype=np.float32)
                if pixels.size == w * h:
                    img = pixels.reshape(h, w)
                    # Resize to common render resolution if firmware sends
                    # native Lepton 160x120.
                    if (w, h) != (THERMAL_W, THERMAL_H):
                        pil = Image.fromarray(img)
                        pil = pil.resize((THERMAL_W, THERMAL_H),
                                         Image.BILINEAR)
                        img = np.asarray(pil, dtype=np.float32)
                    return img
            except (ValueError, IndexError):
                return None
            return None

        if "TEMP=" in line:
            try:
                temp_token = [p for p in line.split(";")
                              if p.startswith("TEMP=")][0]
                temp = float(temp_token.split("=")[1])
                return np.full((THERMAL_H, THERMAL_W), temp, dtype=np.float32)
            except (IndexError, ValueError):
                return None

        return None


# ---------------------------------------------------------------------------
# Background acquisition thread
# ---------------------------------------------------------------------------
class AcquisitionThread(threading.Thread):
    """Pulls frames from the chosen source and pushes them on a queue.

    Kept on its own thread so the Tk main loop never blocks on serial reads.
    """

    def __init__(self, source, out_queue, stop_event):
        super().__init__(daemon=True)
        self.source = source
        self.out_queue = out_queue
        self.stop_event = stop_event

    def run(self):
        while not self.stop_event.is_set():
            try:
                frame = self.source.read_frame()
            except Exception as e:
                self.out_queue.put(("error", str(e)))
                return
            if frame is not None:
                self.out_queue.put(("frame", frame))
            time.sleep(0.1)   # ~10 fps target


# ---------------------------------------------------------------------------
# Helpers: false-color mapping for thermal frames
# ---------------------------------------------------------------------------
def temps_to_image(frame, t_min=None, t_max=None):
    """Map a float32 temperature frame to an RGB PIL image with an
    iron-style colormap. Auto-stretches to visible range unless fixed
    limits are passed.
    """
    if t_min is None:
        t_min = float(np.min(frame))
    if t_max is None:
        t_max = float(np.max(frame))
    if t_max - t_min < 0.1:
        t_max = t_min + 0.1

    norm = np.clip((frame - t_min) / (t_max - t_min), 0.0, 1.0)

    # Hand-tuned iron-ish gradient. Cool = deep purple/blue, mid = red/orange,
    # hot = yellow/white. Done by hand because applying matplotlib's cmap
    # per pixel would be slower and I wanted full control of the look.
    r = np.clip(1.7 * norm, 0, 1)
    g = np.clip(1.7 * norm - 0.7, 0, 1)
    b = np.clip(0.55 - 1.4 * norm, 0, 1) + np.clip(2.2 * (norm - 0.85), 0, 1)
    b = np.clip(b, 0, 1)

    rgb = (np.dstack([r, g, b]) * 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


# ---------------------------------------------------------------------------
# Main application window
# ---------------------------------------------------------------------------
class EyesOnThePowerApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1320x860")
        self.minsize(1180, 760)
        self.configure(bg=COLOR_BG)

        # Runtime state
        self.frame_queue = queue.Queue()
        self.acq_thread = None
        self.stop_event = threading.Event()
        self.source = None
        self.connected = False

        self.last_frame = None
        self.last_frame_time = None
        self.frame_count = 0
        self.session_start = time.time()

        # Phase ROI history. Each phase tracks (t, low, avg, high).
        self.phase_history = [[] for _ in PHASE_NAMES]
        # Running session min/max per phase, useful for the demo summary.
        self.phase_session_low  = [None] * len(PHASE_NAMES)
        self.phase_session_high = [None] * len(PHASE_NAMES)

        # Alarm state machine
        self.alarm_state = "OFFLINE"
        self.alarm_streak = {"WARNING": 0, "CRITICAL": 0, "NORMAL": 0}

        # Logging
        self.log_file = None
        self.log_writer = None

        self._build_styles()
        self._build_layout()
        self._tick_clock()
        self._poll_queue()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # Styling
    # ------------------------------------------------------------------
    def _build_styles(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(".", background=COLOR_BG, foreground=COLOR_TEXT,
                        font=("Segoe UI", 10))
        style.configure("TFrame", background=COLOR_BG)
        style.configure("Card.TFrame", background=COLOR_PANEL,
                        relief="solid", borderwidth=1)
        style.configure("Alt.TFrame", background=COLOR_PANEL_ALT)
        style.configure("TLabel", background=COLOR_BG, foreground=COLOR_TEXT)
        style.configure("Card.TLabel", background=COLOR_PANEL,
                        foreground=COLOR_TEXT)
        style.configure("CardDim.TLabel", background=COLOR_PANEL,
                        foreground=COLOR_TEXT_DIM, font=("Segoe UI", 9))
        style.configure("CardTitle.TLabel", background=COLOR_PANEL,
                        foreground=COLOR_ACCENT,
                        font=("Segoe UI Semibold", 11))
        style.configure("Header.TLabel", background=COLOR_BG,
                        foreground=COLOR_ACCENT,
                        font=("Segoe UI", 18, "bold"))
        style.configure("SubHeader.TLabel", background=COLOR_BG,
                        foreground=COLOR_TEXT,
                        font=("Segoe UI Semibold", 11))
        style.configure("Team.TLabel", background=COLOR_BG,
                        foreground=COLOR_TEXT_DIM,
                        font=("Segoe UI", 10))
        style.configure("Big.TLabel", background=COLOR_PANEL,
                        foreground=COLOR_ACCENT,
                        font=("Segoe UI", 20, "bold"))
        style.configure("Footer.TLabel", background=COLOR_BG,
                        foreground=COLOR_TEXT_DIM,
                        font=("Segoe UI", 9))

        style.configure("TButton",
                        background=COLOR_ACCENT, foreground="white",
                        font=("Segoe UI Semibold", 10), padding=(14, 7),
                        borderwidth=0)
        style.map("TButton",
                  background=[("active", COLOR_ACCENT_2),
                              ("disabled", "#A8BCCF")])

        style.configure("Ghost.TButton",
                        background=COLOR_PANEL, foreground=COLOR_ACCENT,
                        padding=(10, 6))
        style.map("Ghost.TButton",
                  background=[("active", COLOR_PANEL_ALT)])

        style.configure("TCombobox",
                        fieldbackground=COLOR_PANEL,
                        background=COLOR_PANEL)
        style.configure("TEntry", fieldbackground=COLOR_PANEL)

        # Source picker radio buttons. Disabled state uses a dim grey so
        # 'not found' options visibly stand apart from the active ones.
        style.configure("Source.TRadiobutton",
                        background=COLOR_BG, foreground=COLOR_TEXT,
                        font=("Segoe UI", 10))
        style.map("Source.TRadiobutton",
                  foreground=[("disabled", "#9DAFC0"),
                              ("active",   COLOR_ACCENT)],
                  background=[("active",   COLOR_BG)])

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _build_layout(self):
        # Header
        header = ttk.Frame(self, style="TFrame")
        header.pack(fill="x", padx=20, pady=(18, 8))
        self._build_header(header)

        # Toolbar
        toolbar = ttk.Frame(self, style="TFrame")
        toolbar.pack(fill="x", padx=20, pady=(4, 10))
        self._build_toolbar(toolbar)

        # Main split
        body = ttk.Frame(self, style="TFrame")
        body.pack(fill="both", expand=True, padx=20, pady=(0, 12))
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        self._build_left_panel(body)
        self._build_right_panel(body)

        # Footer
        footer = ttk.Frame(self, style="TFrame")
        footer.pack(fill="x", padx=20, pady=(0, 12))
        ttk.Label(
            footer,
            text=("Developed by Danny Ryazanov  |  Marquette University  "
                  "ELEN 4998 Senior Design : E1  |  Sponsor: Dynamic Ratings"),
            style="Footer.TLabel",
        ).pack(side="left")
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(footer, textvariable=self.status_var,
                  style="Footer.TLabel").pack(side="right")

    def _build_header(self, parent):
        parent.columnconfigure(1, weight=1)
        logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 LOGO_FILENAME)
        logo_holder = tk.Label(parent, bg=COLOR_BG)
        logo_holder.grid(row=0, column=0, rowspan=3, sticky="w", padx=(0, 24))

        if os.path.exists(logo_path):
            try:
                img = Image.open(logo_path)
                target_h = 90
                ratio = target_h / img.height
                img = img.resize((int(img.width * ratio), target_h),
                                 Image.LANCZOS)
                self._logo_img = ImageTk.PhotoImage(img)
                logo_holder.configure(image=self._logo_img)
            except Exception:
                logo_holder.configure(text="Dynamic Ratings",
                                      fg=COLOR_ACCENT,
                                      font=("Segoe UI", 18, "bold"))
        else:
            logo_holder.configure(text="Dynamic Ratings",
                                  fg=COLOR_ACCENT,
                                  font=("Segoe UI", 18, "bold"))

        ttk.Label(parent,
                  text="ELEN 4998 Senior Design : E1 - Eyes On The Power",
                  style="Header.TLabel").grid(row=0, column=1, sticky="w")
        ttk.Label(parent,
                  text="Marquette University - Department of Electrical "
                       "and Computer Engineering",
                  style="SubHeader.TLabel").grid(row=1, column=1, sticky="w",
                                                 pady=(2, 4))
        team_text = ("Samuel Winn, COEN     "
                     "Kaden Keller, ELEN     "
                     "Danny Ryazanov, ELEN     "
                     "Hubert Mendrycki, ELEN")
        ttk.Label(parent, text=team_text,
                  style="Team.TLabel").grid(row=2, column=1, sticky="w")

        sep = tk.Frame(self, height=2, bg=COLOR_BORDER)
        sep.pack(fill="x", padx=20)

    def _build_toolbar(self, parent):
        # Connection group
        conn = ttk.Frame(parent, style="TFrame")
        conn.pack(side="left")
        ttk.Label(conn, text="Source:").pack(side="left", padx=(0, 8))

        # Three explicit source choices: Simulation, Wired (USB), Bluetooth.
        # Wired and Bluetooth get greyed out when not detected. Refresh
        # actively re-scans both transports for our Pi.
        self.source_var = tk.StringVar(value="sim")

        # Detection state for the live status text.
        self.wired_port = None        # /dev/cu.usbmodem... or COMx if found
        self.bt_port    = None        # rfcomm/COM port the Pi is paired on
        self.wired_label_var = tk.StringVar(value="Wired (USB) - not found")
        self.bt_label_var    = tk.StringVar(value="Bluetooth - not found")

        self.sim_radio = ttk.Radiobutton(
            conn, text="Simulation",
            variable=self.source_var, value="sim",
            style="Source.TRadiobutton")
        self.sim_radio.pack(side="left", padx=(0, 14))

        self.wired_radio = ttk.Radiobutton(
            conn, textvariable=self.wired_label_var,
            variable=self.source_var, value="wired",
            style="Source.TRadiobutton")
        self.wired_radio.pack(side="left", padx=(0, 14))

        self.bt_radio = ttk.Radiobutton(
            conn, textvariable=self.bt_label_var,
            variable=self.source_var, value="bt",
            style="Source.TRadiobutton")
        self.bt_radio.pack(side="left", padx=(0, 14))

        self.connect_btn = ttk.Button(conn, text="Connect",
                                      command=self._on_connect_clicked)
        self.connect_btn.pack(side="left", padx=(0, 6))

        ttk.Button(conn, text="Refresh", style="Ghost.TButton",
                   command=self._refresh_ports).pack(side="left", padx=(0, 6))

        # Initial scan so radios reflect current hardware state.
        self.after(50, self._refresh_ports)

        # Threshold group
        thresh = ttk.Frame(parent, style="TFrame")
        thresh.pack(side="left", padx=(28, 0))
        ttk.Label(thresh, text="Warning >=").pack(side="left", padx=(0, 4))
        self.warn_var = tk.DoubleVar(value=DEFAULT_WARN_C)
        ttk.Entry(thresh, textvariable=self.warn_var, width=6
                  ).pack(side="left", padx=(0, 10))
        ttk.Label(thresh, text="Critical >=").pack(side="left", padx=(0, 4))
        self.crit_var = tk.DoubleVar(value=DEFAULT_CRIT_C)
        ttk.Entry(thresh, textvariable=self.crit_var, width=6
                  ).pack(side="left", padx=(0, 10))
        ttk.Label(thresh, text="(deg C)",
                  foreground=COLOR_TEXT_DIM).pack(side="left")

        # Log path
        logbox = ttk.Frame(parent, style="TFrame")
        logbox.pack(side="right")
        self.log_path_var = tk.StringVar(
            value=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "thermal_log.csv"))
        ttk.Label(logbox, text="Log file:").pack(side="left", padx=(0, 6))
        ttk.Entry(logbox, textvariable=self.log_path_var,
                  width=42).pack(side="left", padx=(0, 6))
        ttk.Button(logbox, text="Browse", style="Ghost.TButton",
                   command=self._pick_log_path).pack(side="left")

    def _build_left_panel(self, parent):
        card = ttk.Frame(parent, style="Card.TFrame", padding=14)
        card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        card.rowconfigure(1, weight=1)
        card.columnconfigure(0, weight=1)

        ttk.Label(card, text="LIVE THERMAL VIEW - 3-PHASE SWITCHGEAR",
                  style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")

        self.thermal_canvas = tk.Canvas(card, bg="#0E2A47",
                                        highlightthickness=1,
                                        highlightbackground=COLOR_BORDER)
        self.thermal_canvas.grid(row=1, column=0, sticky="nsew", pady=(8, 8))
        self._thermal_image_id = None
        self._thermal_photo = None

        # Caption row
        caption = ttk.Frame(card, style="Card.TFrame")
        caption.grid(row=2, column=0, sticky="ew")
        self.fps_var = tk.StringVar(value="FPS: --")
        self.range_var = tk.StringVar(value="Range: -- / -- deg C")
        ttk.Label(caption, textvariable=self.fps_var,
                  style="CardDim.TLabel").pack(side="left")
        ttk.Label(caption, textvariable=self.range_var,
                  style="CardDim.TLabel").pack(side="right")

    def _build_right_panel(self, parent):
        right = ttk.Frame(parent, style="TFrame")
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=1)
        right.rowconfigure(3, weight=1)

        # Status badge
        status_card = ttk.Frame(right, style="Card.TFrame", padding=14)
        status_card.grid(row=0, column=0, sticky="ew")
        ttk.Label(status_card, text="SYSTEM STATUS",
                  style="CardTitle.TLabel").pack(anchor="w")
        self.status_badge = tk.Label(status_card, text="OFFLINE",
                                     bg=COLOR_OFFLINE, fg="white",
                                     font=("Segoe UI", 22, "bold"),
                                     padx=18, pady=10)
        self.status_badge.pack(fill="x", pady=(8, 6))
        self.status_detail_var = tk.StringVar(
            value="Not connected to a data source.")
        ttk.Label(status_card, textvariable=self.status_detail_var,
                  style="CardDim.TLabel").pack(anchor="w")

        # Per-phase stats
        phases_card = ttk.Frame(right, style="Card.TFrame", padding=14)
        phases_card.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        ttk.Label(phases_card, text="PER-PHASE TEMPERATURES (deg C)",
                  style="CardTitle.TLabel").grid(row=0, column=0,
                                                 columnspan=5, sticky="w")

        # Header row
        for c, txt in enumerate(["", "LOW", "AVG", "HIGH", "SESSION HIGH"]):
            ttk.Label(phases_card, text=txt,
                      style="CardDim.TLabel").grid(row=1, column=c,
                                                    sticky="w" if c == 0
                                                    else "ew",
                                                    padx=(0 if c == 0 else 6,
                                                          6),
                                                    pady=(8, 2))

        self.phase_low_vars  = []
        self.phase_avg_vars  = []
        self.phase_high_vars = []
        self.phase_peak_vars = []
        self.phase_name_lbls = []
        self.phase_color_dots = []

        phase_colors = ["#FF6B6B", "#FFD93D", "#4DA3FF"]   # P1 P2 P3 marker colors

        for i, name in enumerate(PHASE_NAMES):
            row = 2 + i
            name_frame = tk.Frame(phases_card, bg=COLOR_PANEL)
            name_frame.grid(row=row, column=0, sticky="w", pady=4)
            dot = tk.Label(name_frame, text="  ", bg=phase_colors[i])
            dot.pack(side="left", padx=(0, 6))
            self.phase_color_dots.append(dot)
            tk.Label(name_frame, text=name, bg=COLOR_PANEL, fg=COLOR_TEXT,
                     font=("Segoe UI Semibold", 11)).pack(side="left")

            low  = tk.StringVar(value="--")
            avg  = tk.StringVar(value="--")
            high = tk.StringVar(value="--")
            peak = tk.StringVar(value="--")
            ttk.Label(phases_card, textvariable=low,  style="Big.TLabel"
                      ).grid(row=row, column=1, sticky="w", padx=6)
            ttk.Label(phases_card, textvariable=avg,  style="Big.TLabel"
                      ).grid(row=row, column=2, sticky="w", padx=6)
            ttk.Label(phases_card, textvariable=high, style="Big.TLabel"
                      ).grid(row=row, column=3, sticky="w", padx=6)
            ttk.Label(phases_card, textvariable=peak, style="Card.TLabel",
                      font=("Segoe UI", 11)).grid(row=row, column=4,
                                                  sticky="w", padx=6)
            self.phase_low_vars.append(low)
            self.phase_avg_vars.append(avg)
            self.phase_high_vars.append(high)
            self.phase_peak_vars.append(peak)

        for c in range(1, 5):
            phases_card.columnconfigure(c, weight=1)
        self._phase_marker_colors = phase_colors

        # Trend plot
        trend_card = ttk.Frame(right, style="Card.TFrame", padding=12)
        trend_card.grid(row=2, column=0, sticky="nsew", pady=(12, 0))
        trend_card.rowconfigure(1, weight=1)
        trend_card.columnconfigure(0, weight=1)

        ttk.Label(trend_card, text="PER-PHASE HIGH TEMPERATURE TREND",
                  style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")

        self.fig = Figure(figsize=(5, 2.6), dpi=100, facecolor=COLOR_PANEL)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor(COLOR_PANEL_ALT)
        self.ax.tick_params(colors=COLOR_TEXT_DIM, labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_color(COLOR_BORDER)
        self.ax.set_ylabel("deg C", color=COLOR_TEXT_DIM, fontsize=9)
        self.ax.set_xlabel("seconds ago", color=COLOR_TEXT_DIM, fontsize=9)
        self.ax.grid(True, color=COLOR_BORDER, linestyle="--",
                     linewidth=0.7, alpha=0.6)

        self._phase_lines = []
        for i, name in enumerate(PHASE_NAMES):
            (line,) = self.ax.plot([], [], color=phase_colors[i],
                                    linewidth=1.6, label=name)
            self._phase_lines.append(line)
        self.ax.legend(loc="upper left", fontsize=8, frameon=False,
                       labelcolor=COLOR_TEXT, ncol=3)

        self.canvas = FigureCanvasTkAgg(self.fig, master=trend_card)
        self.canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew",
                                          pady=(8, 0))

        # Event log
        log_card = ttk.Frame(right, style="Card.TFrame", padding=12)
        log_card.grid(row=3, column=0, sticky="nsew", pady=(12, 0))
        log_card.rowconfigure(1, weight=1)
        log_card.columnconfigure(0, weight=1)

        title_row = ttk.Frame(log_card, style="Card.TFrame")
        title_row.grid(row=0, column=0, sticky="ew")
        ttk.Label(title_row, text="EVENT LOG",
                  style="CardTitle.TLabel").pack(side="left")
        ttk.Button(title_row, text="Clear", style="Ghost.TButton",
                   command=self._clear_event_log).pack(side="right")

        self.event_text = tk.Text(log_card, height=6,
                                   bg=COLOR_PANEL_ALT, fg=COLOR_TEXT,
                                   relief="flat", borderwidth=0,
                                   font=("Consolas", 9), wrap="none")
        self.event_text.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        self.event_text.configure(state="disabled")

    # ------------------------------------------------------------------
    # Toolbar actions
    # ------------------------------------------------------------------
    def _refresh_ports(self):
        """Re-scan for the Pi over both wired USB and Bluetooth.

        Each available serial port is inspected and classified as wired
        or Bluetooth based on its device path / description. We pick the
        first matching port for each category. If pyserial is missing or
        nothing is found, the corresponding radio button gets greyed out
        with a 'not found' label.
        """
        wired_port = None
        bt_port    = None

        if SERIAL_AVAILABLE:
            try:
                ports = list(list_ports.comports())
            except Exception:
                ports = []

            for p in ports:
                dev  = (p.device or "").lower()
                desc = (p.description or "").lower()
                hwid = (getattr(p, "hwid", "") or "").lower()
                blob = f"{dev} {desc} {hwid}"

                # Bluetooth-style ports: macOS exposes them as /dev/cu.*
                # with 'bluetooth' in the name; Linux uses /dev/rfcomm*;
                # Windows lists them with 'Bluetooth' in the description.
                is_bt = (
                    "bluetooth" in blob
                    or "rfcomm"   in blob
                    or "bthenum"  in blob
                    or ".bluetooth-incoming" in dev
                    or ".bluetooth-modem"    in dev
                )
                # Wired USB-style ports: typical CDC/UART chip names.
                is_wired = (
                    not is_bt
                    and ("usb"     in blob
                         or "cu.usb"  in dev
                         or "tty.usb" in dev
                         or "acm"     in blob
                         or "cp210"   in blob
                         or "ch340"   in blob
                         or "ftdi"    in blob
                         or "silicon labs" in blob
                         or dev.startswith("com"))
                )

                if is_bt and bt_port is None:
                    bt_port = p.device
                elif is_wired and wired_port is None:
                    wired_port = p.device

        self.wired_port = wired_port
        self.bt_port    = bt_port

        # Update labels
        if wired_port:
            self.wired_label_var.set(f"Wired (USB) - found on {wired_port}")
            self.wired_radio.state(["!disabled"])
        else:
            self.wired_label_var.set("Wired (USB) - not found")
            self.wired_radio.state(["disabled"])

        if bt_port:
            self.bt_label_var.set(f"Bluetooth - paired on {bt_port}")
            self.bt_radio.state(["!disabled"])
        else:
            self.bt_label_var.set("Bluetooth - not found")
            self.bt_radio.state(["disabled"])

        # If the user had a now-missing source selected, fall back to sim.
        choice = self.source_var.get()
        if choice == "wired" and not wired_port:
            self.source_var.set("sim")
        if choice == "bt" and not bt_port:
            self.source_var.set("sim")

        # Status message
        bits = []
        if wired_port:
            bits.append(f"wired on {wired_port}")
        if bt_port:
            bits.append(f"bluetooth on {bt_port}")
        if bits:
            self.status_var.set("Pi detected: " + ", ".join(bits) + ".")
            self._log_event("Refresh: " + ", ".join(bits))
        else:
            self.status_var.set(
                "No Pi detected on USB or Bluetooth. Simulation available.")
            self._log_event("Refresh: no wired or bluetooth Pi detected.")

    def _pick_log_path(self):
        path = filedialog.asksaveasfilename(
            title="Choose CSV log file",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            initialfile="thermal_log.csv",
        )
        if path:
            self.log_path_var.set(path)

    def _on_connect_clicked(self):
        if self.connected:
            self._disconnect()
        else:
            self._connect()

    def _connect(self):
        choice = self.source_var.get()
        # Friendly label used in the event log and footer.
        choice_label = {
            "sim":   "Simulation",
            "wired": f"Wired (USB) {self.wired_port or ''}".strip(),
            "bt":    f"Bluetooth {self.bt_port or ''}".strip(),
        }.get(choice, choice)

        try:
            if choice == "sim":
                scene = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    SCENE_FILENAME)
                self.source = SwitchgearSimulator(scene_path=scene)
            elif choice == "wired":
                if not self.wired_port:
                    raise RuntimeError(
                        "Wired (USB) connection not found. Plug the Pi in "
                        "and click Refresh.")
                if not SERIAL_AVAILABLE:
                    raise RuntimeError(
                        "pyserial is not installed. Run: pip install pyserial")
                reader = SerialReader(self.wired_port)
                reader.open()
                self.source = reader
            elif choice == "bt":
                if not self.bt_port:
                    raise RuntimeError(
                        "Bluetooth connection not found. Pair the Pi in "
                        "system settings, then click Refresh.")
                if not SERIAL_AVAILABLE:
                    raise RuntimeError(
                        "pyserial is not installed. Run: pip install pyserial")
                reader = SerialReader(self.bt_port)
                reader.open()
                self.source = reader
            else:
                raise RuntimeError(f"Unknown source: {choice}")
        except Exception as e:
            messagebox.showerror("Connection failed", str(e))
            return

        try:
            self._open_log()
        except Exception as e:
            messagebox.showerror("Could not open log file", str(e))
            return

        # Reset session stats
        self.phase_history = [[] for _ in PHASE_NAMES]
        self.phase_session_low  = [None] * len(PHASE_NAMES)
        self.phase_session_high = [None] * len(PHASE_NAMES)

        self.stop_event.clear()
        self.acq_thread = AcquisitionThread(self.source, self.frame_queue,
                                            self.stop_event)
        self.acq_thread.start()

        self.connected = True
        self.connect_btn.configure(text="Disconnect")
        # Lock source selection while running.
        for r in (self.sim_radio, self.wired_radio, self.bt_radio):
            r.state(["disabled"])
        self.session_start = time.time()
        self.frame_count = 0
        self._set_status("NORMAL", "Connected. Awaiting frames...")
        self._log_event(f"Connected to {choice_label}")
        self.status_var.set(f"Connected to {choice_label}.")

    def _disconnect(self):
        self.stop_event.set()
        if self.acq_thread is not None:
            self.acq_thread.join(timeout=1.0)
        self.acq_thread = None

        if isinstance(self.source, SerialReader):
            self.source.close()
        self.source = None

        self._close_log()
        self.connected = False
        self.connect_btn.configure(text="Connect")
        # Re-enable available radios; refresh will re-grey ones that vanished.
        self.sim_radio.state(["!disabled"])
        self._refresh_ports()
        self._set_status("OFFLINE", "Disconnected.")
        self._log_event("Disconnected")
        self.status_var.set("Disconnected.")

    # ------------------------------------------------------------------
    # CSV logging
    # ------------------------------------------------------------------
    def _open_log(self):
        path = self.log_path_var.get().strip()
        if not path:
            raise ValueError("Log file path is empty.")
        new_file = not os.path.exists(path)
        self.log_file = open(path, "a", newline="", encoding="utf-8")
        self.log_writer = csv.writer(self.log_file)
        if new_file:
            header = ["timestamp_iso", "status", "event"]
            for name in PHASE_NAMES:
                tag = name.replace(" ", "_").lower()
                header += [f"{tag}_low_c", f"{tag}_avg_c", f"{tag}_high_c",
                           f"{tag}_hot_x", f"{tag}_hot_y"]
            self.log_writer.writerow(header)
            self.log_file.flush()

    def _close_log(self):
        if self.log_file is not None:
            try:
                self.log_file.flush()
                self.log_file.close()
            except Exception:
                pass
        self.log_file = None
        self.log_writer = None

    def _write_log_row(self, status, phase_stats, event=""):
        if self.log_writer is None:
            return
        row = [datetime.now().isoformat(timespec="seconds"), status, event]
        for stats in phase_stats:
            low, avg, high, hx, hy = stats
            row += [f"{low:.2f}", f"{avg:.2f}", f"{high:.2f}", hx, hy]
        try:
            self.log_writer.writerow(row)
            self.log_file.flush()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Frame processing loop
    # ------------------------------------------------------------------
    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.frame_queue.get_nowait()
                if kind == "frame":
                    self._handle_frame(payload)
                elif kind == "error":
                    messagebox.showerror("Acquisition error", payload)
                    self._disconnect()
        except queue.Empty:
            pass
        self.after(40, self._poll_queue)

    def _handle_frame(self, frame):
        self.last_frame = frame
        self.last_frame_time = time.time()
        self.frame_count += 1

        f_max = float(np.max(frame))
        f_min = float(np.min(frame))

        # ROIs from the active source so simulator and serial both supply boxes
        boxes = self.source.get_phase_boxes() if self.source else []

        # Per-phase stats: (low, avg, high, hot_x, hot_y)
        phase_stats = []
        for (x0, y0, x1, y1) in boxes:
            roi = frame[y0:y1, x0:x1]
            low  = float(np.min(roi))
            avg  = float(np.mean(roi))
            high = float(np.max(roi))
            hy_local, hx_local = np.unravel_index(int(np.argmax(roi)),
                                                   roi.shape)
            hot_x = int(x0 + hx_local)
            hot_y = int(y0 + hy_local)
            phase_stats.append((low, avg, high, hot_x, hot_y))

        # Render thermal image
        img = temps_to_image(frame, t_min=f_min, t_max=f_max)
        cw = max(self.thermal_canvas.winfo_width(), 100)
        ch = max(self.thermal_canvas.winfo_height(), 100)
        scale = min(cw / img.width, ch / img.height)
        new_size = (max(1, int(img.width * scale)),
                    max(1, int(img.height * scale)))
        img = img.resize(new_size, Image.BILINEAR)
        self._thermal_photo = ImageTk.PhotoImage(img)

        if self._thermal_image_id is None:
            self._thermal_image_id = self.thermal_canvas.create_image(
                cw // 2, ch // 2, image=self._thermal_photo, anchor="center")
        else:
            self.thermal_canvas.coords(self._thermal_image_id,
                                        cw // 2, ch // 2)
            self.thermal_canvas.itemconfigure(self._thermal_image_id,
                                              image=self._thermal_photo)

        # Top-left of the rendered image inside the canvas
        img_x0 = cw // 2 - new_size[0] // 2
        img_y0 = ch // 2 - new_size[1] // 2
        sx = new_size[0] / frame.shape[1]
        sy = new_size[1] / frame.shape[0]

        # Draw ROIs and hot-spot markers per phase
        self.thermal_canvas.delete("phase_overlay")
        for i, ((x0, y0, x1, y1), stats) in enumerate(zip(boxes, phase_stats)):
            color = self._phase_marker_colors[i]
            # Box
            self.thermal_canvas.create_rectangle(
                img_x0 + x0 * sx, img_y0 + y0 * sy,
                img_x0 + x1 * sx, img_y0 + y1 * sy,
                outline=color, width=2, tags="phase_overlay")
            # Phase label badge
            self.thermal_canvas.create_rectangle(
                img_x0 + x0 * sx, img_y0 + y0 * sy - 22,
                img_x0 + x0 * sx + 92, img_y0 + y0 * sy - 2,
                fill=color, outline=color, tags="phase_overlay")
            self.thermal_canvas.create_text(
                img_x0 + x0 * sx + 46, img_y0 + y0 * sy - 12,
                text=f"{i + 1}  {PHASE_NAMES[i]}",
                fill="black", font=("Segoe UI Semibold", 9),
                tags="phase_overlay")
            # Hot-spot marker at the highest pixel within the ROI
            _, _, _, hx, hy = stats
            mx = img_x0 + hx * sx
            my = img_y0 + hy * sy
            self.thermal_canvas.create_oval(
                mx - 12, my - 12, mx + 12, my + 12,
                outline="white", width=2, tags="phase_overlay")
            self.thermal_canvas.create_line(mx - 16, my, mx + 16, my,
                                             fill="white", width=2,
                                             tags="phase_overlay")
            self.thermal_canvas.create_line(mx, my - 16, mx, my + 16,
                                             fill="white", width=2,
                                             tags="phase_overlay")
            # Temperature readout next to the marker
            label = f"{stats[2]:.1f} C"
            self.thermal_canvas.create_text(
                mx + 22, my,
                text=label, fill="white", anchor="w",
                font=("Segoe UI Semibold", 10),
                tags="phase_overlay")
            # Drop shadow for readability
            self.thermal_canvas.create_text(
                mx + 23, my + 1,
                text=label, fill="black", anchor="w",
                font=("Segoe UI Semibold", 10),
                tags="phase_overlay")
            # Reorder so the white text is on top
            self.thermal_canvas.tag_raise("phase_overlay")

        # Update per-phase readouts and history
        now = time.time() - self.session_start
        for i, stats in enumerate(phase_stats):
            low, avg, high, hx, hy = stats
            self.phase_low_vars[i].set(f"{low:5.1f}")
            self.phase_avg_vars[i].set(f"{avg:5.1f}")
            self.phase_high_vars[i].set(f"{high:5.1f}")

            # Track session min/max per phase
            if (self.phase_session_low[i] is None
                    or low < self.phase_session_low[i]):
                self.phase_session_low[i] = low
            if (self.phase_session_high[i] is None
                    or high > self.phase_session_high[i]):
                self.phase_session_high[i] = high
            self.phase_peak_vars[i].set(
                f"{self.phase_session_high[i]:.1f} (peak)")

            self.phase_history[i].append((now, low, avg, high))
            cutoff = now - TREND_HISTORY_SEC
            self.phase_history[i] = [p for p in self.phase_history[i]
                                      if p[0] >= cutoff]

        self.range_var.set(f"Range: {f_min:.1f} / {f_max:.1f} deg C")
        self._redraw_trend(now)

        # Alarm logic uses worst phase HIGH against thresholds
        warn_c = self._safe_threshold(self.warn_var, DEFAULT_WARN_C)
        crit_c = self._safe_threshold(self.crit_var, DEFAULT_CRIT_C)
        worst_phase_idx = int(np.argmax([s[2] for s in phase_stats]))
        worst_high = phase_stats[worst_phase_idx][2]

        if worst_high >= crit_c:
            instant = "CRITICAL"
        elif worst_high >= warn_c:
            instant = "WARNING"
        else:
            instant = "NORMAL"

        for k in self.alarm_streak:
            self.alarm_streak[k] = self.alarm_streak[k] + 1 if k == instant else 0

        new_state = self.alarm_state
        if (self.alarm_streak[instant] >= ALARM_PERSISTENCE_FRAMES
                and instant != self.alarm_state):
            new_state = instant

        if new_state != self.alarm_state:
            old = self.alarm_state
            self.alarm_state = new_state
            detail = {
                "NORMAL":   "All phases within safe range.",
                "WARNING":  (f"{PHASE_NAMES[worst_phase_idx]} exceeded "
                             f"{warn_c:.1f} deg C "
                             f"(now {worst_high:.1f} deg C)."),
                "CRITICAL": (f"{PHASE_NAMES[worst_phase_idx]} exceeded "
                             f"{crit_c:.1f} deg C "
                             f"(now {worst_high:.1f} deg C)."),
                "OFFLINE":  "Not connected.",
            }.get(new_state, "")
            self._set_status(new_state, detail)
            self._log_event(
                f"Status change: {old} -> {new_state}  "
                f"(worst={PHASE_NAMES[worst_phase_idx]} {worst_high:.1f} C)")
            self._write_log_row(new_state, phase_stats,
                                event=f"{old}->{new_state}")
        else:
            if self.frame_count % 10 == 0:
                self._write_log_row(self.alarm_state, phase_stats)

        elapsed = time.time() - self.session_start
        if elapsed > 0:
            self.fps_var.set(
                f"FPS: {self.frame_count / elapsed:4.1f}    "
                f"Frames: {self.frame_count}")

    def _safe_threshold(self, var, fallback):
        try:
            return float(var.get())
        except (tk.TclError, ValueError):
            return fallback

    def _redraw_trend(self, now):
        any_data = any(self.phase_history)
        if not any_data:
            return

        all_y = []
        for i, hist in enumerate(self.phase_history):
            if not hist:
                self._phase_lines[i].set_data([], [])
                continue
            xs    = [p[0] - now for p in hist]
            highs = [p[3] for p in hist]
            self._phase_lines[i].set_data(xs, highs)
            all_y.extend(highs)

        self.ax.set_xlim(-TREND_HISTORY_SEC, 0)
        if all_y:
            lo = min(all_y) - 2
            hi = max(all_y) + 2
            self.ax.set_ylim(lo, max(hi, lo + 5))

        # Threshold reference lines
        for art in list(self.ax.lines):
            if art not in self._phase_lines:
                art.remove()
        warn_c = self._safe_threshold(self.warn_var, DEFAULT_WARN_C)
        crit_c = self._safe_threshold(self.crit_var, DEFAULT_CRIT_C)
        self.ax.axhline(warn_c, color=COLOR_WARNING, linestyle="--",
                        linewidth=0.9, alpha=0.85)
        self.ax.axhline(crit_c, color=COLOR_CRITICAL, linestyle="--",
                        linewidth=0.9, alpha=0.85)

        self.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Status badge + event log helpers
    # ------------------------------------------------------------------
    def _set_status(self, state, detail):
        self.alarm_state = state
        color = {
            "NORMAL":   COLOR_NORMAL,
            "WARNING":  COLOR_WARNING,
            "CRITICAL": COLOR_CRITICAL,
            "OFFLINE":  COLOR_OFFLINE,
        }.get(state, COLOR_OFFLINE)
        self.status_badge.configure(text=state, bg=color)
        self.status_detail_var.set(detail)

    def _log_event(self, msg):
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}]  {msg}\n"
        self.event_text.configure(state="normal")
        self.event_text.insert("end", line)
        self.event_text.see("end")
        self.event_text.configure(state="disabled")

    def _clear_event_log(self):
        self.event_text.configure(state="normal")
        self.event_text.delete("1.0", "end")
        self.event_text.configure(state="disabled")

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------
    def _tick_clock(self):
        if self.connected and self.last_frame_time is not None:
            stale = time.time() - self.last_frame_time
            if stale > 3.0 and self.alarm_state != "OFFLINE":
                self._log_event(
                    f"Warning: no frame in {stale:.1f}s, link may be stale.")
                self._set_status("WARNING",
                                 f"No frames for {stale:.1f} s.")
        self.after(1000, self._tick_clock)

    def _on_close(self):
        if self.connected:
            self._disconnect()
        self.destroy()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    app = EyesOnThePowerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
