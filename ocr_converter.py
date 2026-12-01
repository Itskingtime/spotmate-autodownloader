"""OCR-driven screen automation: Convert -> wait -> Download -> popup Download -> close.

Buttons are found by colour (OpenCV) and then confirmed by their text (EasyOCR).
No screen coordinates are hardcoded.

Run:       python ocr_converter.py --dry-run     (detect only, clicks nothing)
           python ocr_converter.py --max-items 1 (process a single item)
           python ocr_converter.py               (process everything)

Emergency stop: push the mouse into any screen corner, or press Ctrl+C in the console.
"""

from __future__ import annotations

import argparse
import ctypes
import difflib
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


# =============================================================================
# SETTINGS  -  edit these to tune the script
# =============================================================================
@dataclass
class Config:
    # --- Search area (browser toolbar and Windows taskbar are excluded) ------
    ignore_top_fraction: float = 0.12      # tab strip + address bar + bookmarks
    ignore_bottom_px: int = 0              # extra pixels to ignore above the taskbar
    right_side_min_fraction: float = 0.50  # Convert buttons must be right of this

    # --- OCR ------------------------------------------------------------------
    min_confidence: float = 0.45
    fuzzy_match_ratio: float = 0.84        # tolerates one misread letter
    use_gpu: bool = True

    # --- Button colours (OpenCV HSV: H 0-179, S 0-255, V 0-255) ---------------
    green_hsv_low: Tuple[int, int, int] = (35, 80, 60)
    green_hsv_high: Tuple[int, int, int] = (95, 255, 255)
    black_max_value: int = 75              # popup button: V at or below this

    # --- Button size limits in physical pixels --------------------------------
    button_min_width: int = 45
    button_max_width: int = 520
    button_min_height: int = 18
    button_max_height: int = 120
    button_min_aspect: float = 1.2
    button_max_aspect: float = 12.0
    button_min_fill: float = 0.50
    # The popup's black button stretches across the card, so it gets more room.
    popup_button_max_width: int = 900
    popup_button_max_aspect: float = 22.0

    # --- Delays (seconds) -----------------------------------------------------
    start_countdown: float = 5.0
    after_click_delay: float = 0.8
    poll_interval: float = 1.0
    retry_delay: float = 1.5
    download_settle_delay: float = 1.5
    scroll_settle_delay: float = 1.0
    bottom_extra_wait: float = 3.0         # lazy-loading grace at the page bottom
    mouse_move_duration: float = 0.2

    # --- Timeouts (seconds) ---------------------------------------------------
    click_verify_timeout: float = 6.0
    conversion_timeout: float = 300.0
    popup_timeout: float = 15.0
    download_start_timeout: float = 20.0
    close_verify_timeout: float = 5.0
    page_load_timeout: float = 12.0

    # --- Retries and safety limits --------------------------------------------
    click_retries: int = 2                 # extra attempts for Convert / Download
    popup_download_retries: int = 1        # extra black-button clicks if no file appears
    close_retries: int = 5
    empty_scans_before_scroll: int = 2
    unmoved_scrolls_before_stop: int = 2
    max_scrolls: int = 500
    max_consecutive_failures: int = 3

    # --- Scrolling ------------------------------------------------------------
    scroll_amount: int = -480              # Windows wheel units; 120 = one notch

    # --- Close-button (X) detection -------------------------------------------
    x_min_score: float = 0.80
    x_min_size: int = 7
    x_max_size: int = 52

    # --- Files ----------------------------------------------------------------
    downloads_dir: Optional[str] = None    # None = the Windows Downloads folder
    debug_dir: str = str(Path(__file__).resolve().parent / "debug")
    log_file: str = str(Path(__file__).resolve().parent / "ocr_converter.log")


log = logging.getLogger("converter")


class ItemError(Exception):
    """One item failed; it is safe to carry on with the others."""


class FatalError(Exception):
    """The screen is in an unknown state; continuing could mis-click."""


# =============================================================================
# Geometry
# =============================================================================
@dataclass(frozen=True)
class Box:
    x: int
    y: int
    w: int
    h: int

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h

    @property
    def cx(self) -> int:
        return self.x + self.w // 2

    @property
    def cy(self) -> int:
        return self.y + self.h // 2

    @property
    def area(self) -> int:
        return self.w * self.h

    def expand(self, dx: int, dy: int) -> "Box":
        return Box(self.x - dx, self.y - dy, self.w + 2 * dx, self.h + 2 * dy)

    def shift(self, dx: int, dy: int) -> "Box":
        return Box(self.x + dx, self.y + dy, self.w, self.h)

    def clip(self, bounds: "Box") -> "Box":
        x1, y1 = max(self.x, bounds.x), max(self.y, bounds.y)
        x2, y2 = min(self.right, bounds.right), min(self.bottom, bounds.bottom)
        return Box(x1, y1, max(0, x2 - x1), max(0, y2 - y1))

    def contains(self, other: "Box") -> bool:
        return (self.x <= other.x and self.y <= other.y
                and self.right >= other.right and self.bottom >= other.bottom)

    def contains_point(self, px: int, py: int) -> bool:
        return self.x <= px < self.right and self.y <= py < self.bottom

    def iou(self, other: "Box") -> float:
        inter = self.clip(other).area
        union = self.area + other.area - inter
        return inter / union if union else 0.0

    def crop(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        c = self.clip(Box(0, 0, w, h))
        return img[c.y:c.bottom, c.x:c.right]


@dataclass(frozen=True)
class TextHit:
    text: str
    confidence: float
    box: Box


# =============================================================================
# OCR
# =============================================================================
class EasyOcrEngine:
    """Reads text inside a region of a screenshot, with OpenCV preprocessing."""

    def __init__(self, use_gpu: bool):
        import easyocr  # imported lazily: it loads PyTorch, which is slow
        import torch

        gpu = bool(use_gpu and torch.cuda.is_available())
        if use_gpu and not gpu:
            log.warning("CUDA is not available - OCR will run on the CPU (slower). "
                        "See the README to install the GPU build of PyTorch.")
        log.info("Loading EasyOCR (%s). The first run downloads the models.",
                 "GPU" if gpu else "CPU")
        self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    @staticmethod
    def preprocess(crop: np.ndarray, variant: str) -> Tuple[np.ndarray, float, int]:
        """Return (image, scale, padding). Output is dark text on a light background."""
        h = crop.shape[0]
        if h < 90:
            scale = min(4.0, 96.0 / max(h, 1))
        elif h < 320:
            scale = 2.0
        else:
            scale = 1.5
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        if variant == "binary":
            _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if gray.mean() < 127:
                gray = cv2.bitwise_not(gray)
        else:
            if np.median(gray) < 140:
                gray = cv2.bitwise_not(gray)
            gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        pad = 16
        gray = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        return gray, scale, pad

    def read_region(self, frame: np.ndarray, box: Box, variant: str = "plain") -> List[TextHit]:
        """OCR one region. Returned boxes are in full-frame coordinates."""
        box = box.clip(Box(0, 0, frame.shape[1], frame.shape[0]))
        if box.w < 8 or box.h < 8:
            return []
        img, scale, pad = self.preprocess(box.crop(frame), variant)
        hits = []
        for quad, text, conf in self.reader.readtext(img, detail=1, paragraph=False):
            xs = [(p[0] - pad) / scale for p in quad]
            ys = [(p[1] - pad) / scale for p in quad]
            hit_box = Box(int(box.x + min(xs)), int(box.y + min(ys)),
                          int(max(xs) - min(xs)), int(max(ys) - min(ys)))
            hits.append(TextHit(str(text), float(conf), hit_box))
        return hits


# =============================================================================
# Text matching
# =============================================================================
_OCR_DIGIT_FIXES = str.maketrans({"0": "o", "1": "l", "|": "l", "5": "s"})


def words_of(text: str) -> List[str]:
    cleaned = text.lower().translate(_OCR_DIGIT_FIXES)
    # Single characters are almost always icons read as letters (arrows, etc.).
    return [w for w in re.findall(r"[a-z]+", cleaned) if len(w) > 1]


def label_matches(hits: Sequence[TextHit], target: str, cfg: Config) -> bool:
    """True only when the label is exactly `target`.

    "Convert All", "Converting...", "Converted" and "Downloads folder" are rejected.
    """
    ordered = sorted(hits, key=lambda h: h.box.x)
    words: List[str] = []
    confidences: List[float] = []
    for hit in ordered:
        found = words_of(hit.text)
        if found:
            words.extend(found)
            confidences.append(hit.confidence)
    if not words or min(confidences) < cfg.min_confidence:
        return False
    if "".join(words) == target:           # also covers a split "down" + "load"
        return True
    if len(words) != 1:
        return False
    word = words[0]
    if len(word) not in (len(target), len(target) - 1):
        return False
    return difflib.SequenceMatcher(None, word, target).ratio() >= cfg.fuzzy_match_ratio


# =============================================================================
# Image analysis
# =============================================================================
def green_mask(frame: np.ndarray, cfg: Config) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array(cfg.green_hsv_low), np.array(cfg.green_hsv_high))


def black_mask(frame: np.ndarray, cfg: Config) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array((0, 0, 0)), np.array((179, 255, cfg.black_max_value)))


def find_button_blobs(mask: np.ndarray, region: Box, cfg: Config) -> List[Box]:
    """Bounding boxes of solid, button-shaped areas of a colour mask."""
    sub = region.crop(mask)
    if sub.size == 0:
        return []
    sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
    boxes = []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if not (cfg.button_min_width <= w <= cfg.button_max_width):
            continue
        if not (cfg.button_min_height <= h <= cfg.button_max_height):
            continue
        if not (cfg.button_min_aspect <= w / h <= cfg.button_max_aspect):
            continue
        if area / float(w * h) < cfg.button_min_fill:
            continue
        boxes.append(Box(x + region.x, y + region.y, w, h))
    return sorted(boxes, key=lambda b: (b.y, b.x))


def changed_fraction(a: np.ndarray, b: np.ndarray, box: Box, threshold: int = 14) -> float:
    """Fraction of pixels inside `box` that differ noticeably between two frames."""
    ca, cb = box.crop(a), box.crop(b)
    if ca.size == 0 or ca.shape != cb.shape:
        return 1.0
    diff = cv2.absdiff(ca, cb).max(axis=2)
    return float(np.count_nonzero(diff > threshold)) / diff.size


def mean_difference(a: np.ndarray, b: np.ndarray, box: Box) -> float:
    ca, cb = box.crop(a), box.crop(b)
    if ca.size == 0 or ca.shape != cb.shape:
        return 255.0
    return float(cv2.absdiff(ca, cb).mean())


def is_new_element(frame: np.ndarray, before: np.ndarray, box: Box) -> bool:
    """False if the same shape was already there, even if an overlay now dims it."""
    area = box.expand(3, 3)
    now = cv2.cvtColor(area.crop(frame), cv2.COLOR_BGR2GRAY)
    old = cv2.cvtColor(area.crop(before), cv2.COLOR_BGR2GRAY)
    if now.size == 0 or now.shape != old.shape:
        return True
    if old.std() < 3:                       # the spot used to be blank
        return bool(now.std() >= 3)
    similarity = float(cv2.matchTemplate(old, now, cv2.TM_CCOEFF_NORMED)[0, 0])
    return similarity < 0.90


def find_card_candidates(frame: np.ndarray, before: np.ndarray, button: Box,
                         region: Box) -> List[Box]:
    """Rectangles that could be the popup card holding `button`, smallest first."""
    screen = Box(0, 0, frame.shape[1], frame.shape[0])
    raw: List[Box] = []

    # 1) Flood-fill the card background from points just outside the button.
    seeds = [(button.x - 7, button.cy), (button.right + 7, button.cy),
             (button.cx, button.y - 7), (button.cx, button.bottom + 7)]
    for seed in seeds:
        if not screen.contains_point(*seed):
            continue
        # The loose pass crosses faint divider lines, such as the one under a popup's
        # title; without it the card ends below the header that holds the X.
        for tol in (3, 9, 48):
            mask = np.zeros((screen.h + 2, screen.w + 2), np.uint8)
            flags = 4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
            cv2.floodFill(frame.copy(), mask, seed, 0, (tol,) * 3, (tol,) * 3, flags)
            x, y, w, h = cv2.boundingRect(mask[1:-1, 1:-1])
            raw.append(Box(x, y, w, h))

    # 2) Rectangular outlines (borders and drop shadows).
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.dilate(cv2.Canny(gray, 10, 30), np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    raw.extend(Box(*cv2.boundingRect(c)) for c in contours)

    # 3) The area that changed when the popup opened (popups without a dim overlay).
    diff = (cv2.absdiff(frame, before).max(axis=2) > 8).astype(np.uint8) * 255
    diff = cv2.morphologyEx(diff, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(diff, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    raw.extend(Box(*cv2.boundingRect(c)) for c in contours)

    result: List[Box] = []
    for box in sorted(raw, key=lambda b: b.area):
        if not box.contains(button.expand(4, 4)):
            continue
        # A card may be barely wider than a full-width button: a small margin is enough.
        if box.w < max(150, button.w + 16) or box.h < button.h * 2:
            continue
        if box.area > region.area * 0.85:
            continue
        if any(box.iou(other) > 0.90 for other in result):
            continue
        result.append(box)
    return result


def _x_shape_score(shape: np.ndarray) -> float:
    """How closely a 32x32 boolean image looks like two crossing diagonals."""
    total = int(shape.sum())
    if total == 0:
        return 0.0
    yy, xx = np.mgrid[0:32, 0:32]
    band = (np.abs(xx - yy) <= 6) | (np.abs(xx + yy - 31) <= 6)
    precision = float((shape & band).sum()) / total
    grown = cv2.dilate(shape.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    points = np.linspace(2, 29, 24).round().astype(int)
    recall_down = float(np.mean([grown[p, p] for p in points]))
    recall_up = float(np.mean([grown[p, 31 - p] for p in points]))
    return min(precision, recall_down, recall_up)


def find_close_x(frame: np.ndarray, before: Optional[np.ndarray], card: Box,
                 cfg: Config) -> Optional[Tuple[Box, float]]:
    """Find an X icon in the top-right corner of `card`, by shape.

    The X must be new compared with `before`, so unchanged page or browser
    controls (such as a tab's close button) can never be selected.
    """
    reach_x = min(card.w // 2, max(110, int(card.w * 0.25)))
    reach_y = min(card.h // 2, max(100, int(card.h * 0.25)))
    screen = Box(0, 0, frame.shape[1], frame.shape[0])
    corner = Box(card.right - reach_x, card.y - 14, reach_x + 14, reach_y + 14).clip(screen)
    gray = cv2.cvtColor(corner.crop(frame), cv2.COLOR_BGR2GRAY)
    if gray.size == 0:
        return None

    background = float(np.median(gray))
    contrast = np.abs(gray.astype(np.int16) - background)
    masks = [(contrast > t).astype(np.uint8) * 255 for t in (18, 55, 110)]
    for mode in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        offset = -7 if mode == cv2.THRESH_BINARY else 7
        masks.append(cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                           mode, 21, offset))

    best: Optional[Tuple[float, Box, float]] = None
    diagonal = float(np.hypot(reach_x, reach_y)) or 1.0
    for mask in masks:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        parts = [tuple(int(v) for v in stats[i]) for i in range(1, count)]
        for i in range(1, count):
            x, y, w, h, _ = parts[i - 1]
            if not (cfg.x_min_size <= w <= cfg.x_max_size
                    and cfg.x_min_size <= h <= cfg.x_max_size):
                continue
            if not 0.75 <= w / h <= 1.34:
                continue
            component = (labels[y:y + h, x:x + w] == i).astype(np.float32)
            shape = cv2.resize(component, (32, 32), interpolation=cv2.INTER_LINEAR) > 0.4
            score = _x_shape_score(shape)
            if score < cfg.x_min_score:
                continue
            # A letter "x" inside a word has similar-sized neighbours. Skip those.
            if any(j != i - 1
                   and 0.6 * h <= oh <= 1.6 * h
                   and abs((oy + oh / 2) - (y + h / 2)) < 0.5 * h
                   and max(ox - (x + w), x - (ox + ow)) < 0.45 * w
                   and max(ox - (x + w), x - (ox + ow)) >= 0
                   for j, (ox, oy, ow, oh, _) in enumerate(parts)):
                continue
            found = Box(corner.x + x, corner.y + y, w, h)
            if before is not None and not is_new_element(frame, before, found):
                continue
            distance = np.hypot(card.right - found.cx, found.cy - card.y) / diagonal
            rank = score - 0.20 * float(distance)
            if best is None or rank > best[0]:
                best = (rank, found, score)
    return (best[1], best[2]) if best else None


@dataclass
class ScrollResult:
    moved: bool
    shift: Optional[int]    # pixels the content moved up; None = could not measure


def measure_scroll(before: np.ndarray, after: np.ndarray, region: Box) -> ScrollResult:
    """Work out whether the page moved, and by how far, by matching image strips."""
    inner = Box(region.x + int(region.w * 0.10), region.y,
                int(region.w * 0.87), region.h)    # skips scrollbar and left sidebar
    a = cv2.cvtColor(inner.crop(before), cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(inner.crop(after), cv2.COLOR_BGR2GRAY)
    if np.count_nonzero(cv2.absdiff(a, b) > 14) / a.size < 0.0002:
        return ScrollResult(False, 0)

    # Template matching proposes shifts...
    height = a.shape[0]
    strip = max(40, int(height * 0.16))
    candidates = {0}
    for position in (0.45, 0.62, 0.78):
        top = min(int(height * position), height - strip)
        template = a[top:top + strip]
        if template.std() < 6:                     # blank strip carries no information
            continue
        scores = cv2.matchTemplate(b[:top + strip], template, cv2.TM_CCOEFF_NORMED)[:, 0]
        floor = max(0.80, float(scores.max()) - 0.03)
        peaks = [i for i in np.argsort(scores)[::-1] if scores[i] >= floor][:60]
        candidates.update(int(top - i) for i in peaks)

    # ...and an exact pixel comparison picks one. Rows that differ only by a number
    # correlate almost perfectly, but only the true shift lines their pixels up.
    def mismatch(shift: int) -> float:
        difference = cv2.absdiff(a[shift:], b[:height - shift])
        return np.count_nonzero(difference > 40) / difference.size

    usable = [s for s in sorted(candidates) if 0 <= s <= height - strip]
    errors = {s: mismatch(s) for s in usable}
    shift = min(errors, key=errors.get)
    if shift <= 3:
        # Something changed but no shift explains it better than "stayed put".
        if errors[shift] < 0.15:
            return ScrollResult(False, 0)
        return ScrollResult(True, None)
    if errors[shift] > 0.15:
        return ScrollResult(True, None)
    return ScrollResult(True, shift)


# =============================================================================
# Screen, mouse and clock
# =============================================================================
def enable_dpi_awareness() -> None:
    """Make screenshot pixels and mouse coordinates agree under Windows scaling."""
    if os.name != "nt":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            log.warning("Could not enable DPI awareness; clicks may be offset.")


class Desktop:
    """The primary monitor, driven with PyAutoGUI."""

    def __init__(self, cfg: Config):
        enable_dpi_awareness()
        import pyautogui  # must be imported after DPI awareness is set

        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.05
        self.gui = pyautogui
        self.cfg = cfg
        first = self.capture()
        screen_w, screen_h = pyautogui.size()
        self.scale_x = screen_w / first.shape[1]
        self.scale_y = screen_h / first.shape[0]
        self.frame_size = (first.shape[1], first.shape[0])
        log.info("Primary screen: %dx%d pixels (mouse space %dx%d).",
                 first.shape[1], first.shape[0], screen_w, screen_h)

    def search_region(self) -> Box:
        width, height = self.frame_size
        bottom = height
        if os.name == "nt":
            from ctypes import wintypes
            rect = wintypes.RECT()
            if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
                bottom = min(height, int(rect.bottom / self.scale_y))  # above taskbar
        top = int(height * self.cfg.ignore_top_fraction)
        return Box(0, top, width, bottom - self.cfg.ignore_bottom_px - top)

    def capture(self) -> np.ndarray:
        shot = self.gui.screenshot()
        return cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)

    def move(self, x: int, y: int) -> None:
        self.gui.moveTo(int(x * self.scale_x), int(y * self.scale_y),
                        duration=self.cfg.mouse_move_duration)

    def click(self, x: int, y: int) -> None:
        self.move(x, y)
        self.gui.click()

    def scroll(self, amount: int, x: int, y: int) -> None:
        self.move(x, y)
        self.gui.scroll(amount)

    def sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while True:
            self.gui.failSafeCheck()       # lets the corner gesture abort long waits
            remaining = end - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(0.25, remaining))

    def now(self) -> float:
        return time.monotonic()


# =============================================================================
# Download folder watcher
# =============================================================================
def windows_downloads_dir() -> Path:
    """The real Downloads folder, even if it was moved (e.g. into OneDrive)."""
    if os.name == "nt":
        try:
            import winreg
            key_path = r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path) as key:
                value, _ = winreg.QueryValueEx(key, "{374DE290-123F-4565-9164-39C4925E467B}")
            return Path(os.path.expandvars(value))
        except OSError:
            pass
    return Path.home() / "Downloads"


class DownloadWatcher:
    PARTIAL_SUFFIXES = (".crdownload", ".part", ".partial", ".download", ".tmp")

    def __init__(self, folder: Path):
        self.folder = folder

    def snapshot(self) -> Dict[str, Tuple[int, int]]:
        files = {}
        try:
            with os.scandir(self.folder) as entries:
                for entry in entries:
                    if entry.name.lower() == "desktop.ini":
                        continue
                    try:
                        if entry.is_file():
                            info = entry.stat()
                            files[entry.name] = (info.st_size, info.st_mtime_ns)
                    except OSError:
                        continue
        except OSError as exc:
            log.warning("Cannot read %s: %s", self.folder, exc)
        return files

    def started_since(self, old: Dict[str, Tuple[int, int]]) -> Optional[str]:
        """Name of a download that began after `old` was taken, else None."""
        new = self.snapshot()
        added = [n for n in new if n not in old]
        partial = [n for n in added if n.lower().endswith(self.PARTIAL_SUFFIXES)]
        if partial:
            return partial[0]
        # An earlier download finishing renames partial -> final. Do not count that.
        finished = [n for n in old
                    if n not in new and n.lower().endswith(self.PARTIAL_SUFFIXES)]
        if len(added) > len(finished):
            return added[-1]
        for name, (size, mtime) in new.items():
            if (name in old and mtime != old[name][1]
                    and not name.lower().endswith(self.PARTIAL_SUFFIXES)):
                return name                # an existing file was overwritten
        return None


# =============================================================================
# Records of handled items
# =============================================================================
@dataclass
class ItemRecord:
    number: int
    name: str
    button: Box
    doc_y: int                              # position within the whole page
    signatures: List[np.ndarray] = field(default_factory=list)
    status: str = "in progress"
    detail: str = ""


def row_content_area(button: Box, region: Box, half_height: int) -> Box:
    """The whole row left of a button: on wide pages the title can be far away.

    It stops one button-width short, because the Download button that replaces
    Convert may be wider and must not make the row look different.
    """
    right = button.x - button.w
    return Box(region.x, button.cy - half_height,
               max(1, right - region.x), half_height * 2).clip(region)


def row_signature(frame: np.ndarray, button: Box, region: Box) -> np.ndarray:
    """Greyscale picture of the row content to the left of a button."""
    area = row_content_area(button, region, button.h)
    return cv2.cvtColor(area.crop(frame), cv2.COLOR_BGR2GRAY).copy()


def signatures_match(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape[0] < 12 or b.shape[0] < 12 or a.shape[1] < 40 or a.shape != b.shape:
        return False
    core = a[4:-4, 4:-4]                    # tolerate a few pixels of misalignment
    result = cv2.matchTemplate(b, core, cv2.TM_SQDIFF)
    _, _, location, _ = cv2.minMaxLoc(result)
    x, y = location
    window = b[y:y + core.shape[0], x:x + core.shape[1]]
    # Strict on purpose: "File 1" and "File 2" must not count as the same row.
    # An absolute count, so a wide row does not hide a one-digit difference.
    return differing_pixels(window, core) <= 12


def differing_pixels(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(cv2.absdiff(a, b) > 50))


# =============================================================================
# Popup state
# =============================================================================
@dataclass
class Popup:
    button: Box              # the black Download button
    cards: List[Box]         # candidate card rectangles, smallest first
    before: np.ndarray       # screen before the popup opened
    opened: np.ndarray       # screen with the popup open
    card: Box                # best estimate of the popup card
    x_box: Optional[Box] = None


# =============================================================================
# The automation
# =============================================================================
class Automation:
    def __init__(self, cfg: Config, desktop, ocr, watcher: DownloadWatcher):
        self.cfg = cfg
        self.desktop = desktop
        self.ocr = ocr
        self.watcher = watcher
        self.region: Box = desktop.search_region()
        self.records: List[ItemRecord] = []
        self.page_offset = 0
        self.last_shift = 0
        self.debug_count = 0

    # ----- small helpers -----------------------------------------------------
    def save_debug(self, reason: str, frame: Optional[np.ndarray] = None,
                   boxes: Sequence[Tuple[Box, str]] = ()) -> None:
        try:
            if frame is None:
                frame = self.desktop.capture()
            image = frame.copy()
            r = self.region
            cv2.rectangle(image, (r.x, r.y), (r.right - 1, r.bottom - 1), (255, 128, 0), 2)
            for box, label in boxes:
                cv2.rectangle(image, (box.x, box.y), (box.right, box.bottom), (0, 0, 255), 2)
                cv2.putText(image, label, (box.x, max(14, box.y - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            folder = Path(self.cfg.debug_dir)
            folder.mkdir(parents=True, exist_ok=True)
            self.debug_count += 1
            name = f"{datetime.now():%Y%m%d_%H%M%S}_{self.debug_count:03d}_{reason}.png"
            ok, encoded = cv2.imencode(".png", image)   # handles non-ASCII paths
            if ok:
                encoded.tofile(str(folder / name))
                log.info("Saved debug screenshot: %s", folder / name)
        except OSError as exc:
            log.warning("Could not save a debug screenshot: %s", exc)

    def park_mouse(self) -> None:
        """Move off the buttons so hover styles do not change their colour."""
        self.desktop.move(self.region.x + 12, self.region.y + self.region.h // 2)

    def click_box(self, box: Box, what: str) -> None:
        log.info("  Clicking %s at (%d, %d)", what, box.cx, box.cy)
        self.desktop.click(box.cx, box.cy)
        self.desktop.sleep(0.15)
        self.park_mouse()
        self.desktop.sleep(self.cfg.after_click_delay)

    # ----- detectors ---------------------------------------------------------
    def has_label(self, frame: np.ndarray, box: Box, target: str) -> bool:
        for variant in ("plain", "binary"):
            hits = self.ocr.read_region(frame, box.expand(2, 2), variant)
            if label_matches(hits, target, self.cfg):
                return True
        return False

    def find_convert_buttons(self, frame: np.ndarray) -> List[Box]:
        found = []
        min_x = self.cfg.right_side_min_fraction * frame.shape[1]
        for box in find_button_blobs(green_mask(frame, self.cfg), self.region, self.cfg):
            if box.cx < min_x:
                continue
            if box.y <= self.region.y + 1 or box.bottom >= self.region.bottom - 1:
                continue      # cut off at the edge: handled after the next scroll
            if self.has_label(frame, box, "convert"):
                found.append(box)
        return found

    def convert_at(self, frame: np.ndarray, expected: Box) -> Optional[Box]:
        """The green Convert button still sitting at `expected`, if any."""
        area = expected.expand(expected.w // 2, expected.h // 2).clip(self.region)
        for box in find_button_blobs(green_mask(frame, self.cfg), area, self.cfg):
            if (abs(box.cy - expected.cy) <= expected.h * 0.5
                    and self.has_label(frame, box, "convert")):
                return box
        return None

    def black_download_buttons(self, frame: np.ndarray) -> List[Box]:
        limits = replace(self.cfg, button_max_width=self.cfg.popup_button_max_width,
                         button_max_aspect=self.cfg.popup_button_max_aspect)
        return [box for box in
                find_button_blobs(black_mask(frame, self.cfg), self.region, limits)
                if self.has_label(frame, box, "download")]

    def button_around_text(self, frame: np.ndarray, text: Box) -> Box:
        """Grow an OCR text box to the surrounding button rectangle."""
        screen = Box(0, 0, frame.shape[1], frame.shape[0])
        for seed in ((text.x - 4, text.cy), (text.right + 4, text.cy), (text.cx, text.y - 3)):
            if not screen.contains_point(*seed):
                continue
            mask = np.zeros((screen.h + 2, screen.w + 2), np.uint8)
            flags = 4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
            cv2.floodFill(frame.copy(), mask, seed, 0, (14,) * 3, (14,) * 3, flags)
            candidate = Box(*cv2.boundingRect(mask[1:-1, 1:-1]))
            if (candidate.contains(text.expand(-3, -3))
                    and candidate.w <= min(self.cfg.button_max_width, text.w * 3)
                    and candidate.h <= min(self.cfg.button_max_height, text.h * 4)):
                return candidate
        return text

    def row_download_button(self, frame: np.ndarray, expected: Box) -> Optional[Box]:
        """The webpage's Download button on the same row as the clicked Convert."""
        reach_x = max(260, int(expected.w * 2.0))
        area = expected.expand(reach_x, int(expected.h * 1.2)).clip(self.region)
        tolerance_x = max(150, int(expected.w * 1.2))
        tolerance_y = max(12, int(expected.h * 0.8))
        for variant in ("plain", "binary"):
            matches = [
                hit for hit in self.ocr.read_region(frame, area, variant)
                if label_matches([hit], "download", self.cfg)
                and abs(hit.box.cy - expected.cy) <= tolerance_y
                and abs(hit.box.cx - expected.cx) <= tolerance_x
            ]
            if matches:
                best = min(matches, key=lambda h: abs(h.box.cy - expected.cy) * 3
                           + abs(h.box.cx - expected.cx))
                return self.button_around_text(frame, best.box)
        # Second pass: read coloured and black buttons on this row one by one.
        for mask in (green_mask(frame, self.cfg), black_mask(frame, self.cfg)):
            for box in find_button_blobs(mask, area, self.cfg):
                if (abs(box.cy - expected.cy) <= tolerance_y
                        and abs(box.cx - expected.cx) <= tolerance_x
                        and self.has_label(frame, box, "download")):
                    return box
        return None

    def row_shows_failure(self, frame: np.ndarray, expected: Box) -> bool:
        area = expected.expand(max(200, expected.w * 2), int(expected.h * 0.6))
        for hit in self.ocr.read_region(frame, area.clip(self.region), "plain"):
            if hit.confidence >= 0.6 and {"failed", "error", "retry"} & set(words_of(hit.text)):
                return True
        return False

    def read_item_name(self, frame: np.ndarray, button: Box) -> str:
        left = self.region.x
        area = Box(left, button.cy - int(button.h * 1.1),
                   max(1, button.x - 8 - left), int(button.h * 2.2)).clip(self.region)
        hits = [h for h in self.ocr.read_region(frame, area, "plain")
                if h.confidence >= 0.35 and len(h.text.strip()) > 2]
        if not hits:
            return "(unnamed)"
        hits.sort(key=lambda h: (h.box.y // max(1, button.h // 2), h.box.x))
        return hits[0].text.strip()[:60]

    # ----- row tracking ------------------------------------------------------
    def anchor_for(self, frame: np.ndarray, button: Box) -> Tuple[np.ndarray, Box]:
        area = row_content_area(button, self.region, int(button.h * 0.8))
        return cv2.cvtColor(area.crop(frame), cv2.COLOR_BGR2GRAY).copy(), area

    def row_offset(self, frame: np.ndarray, anchor: Tuple[np.ndarray, Box]) -> int:
        """Vertical distance the item's row has moved since the anchor was taken."""
        template, area = anchor
        if template.size == 0 or template.std() < 6:
            return 0
        window = area.expand(0, area.h * 3).clip(self.region)
        search = cv2.cvtColor(window.crop(frame), cv2.COLOR_BGR2GRAY)
        if search.shape[0] < template.shape[0] or search.shape[1] < template.shape[1]:
            return 0
        errors = cv2.matchTemplate(search, template, cv2.TM_SQDIFF)[:, 0]
        best = int(np.argmin(errors))
        offset = window.y + best - area.y
        if abs(offset) <= 3:
            return 0
        height = template.shape[0]
        zero = area.y - window.y
        if not 0 <= zero <= search.shape[0] - height:
            return 0
        # Move only on a near-exact match. A neighbouring row with a different
        # title is merely similar, and following it would click the wrong item.
        at_best = differing_pixels(search[best:best + height], template)
        at_zero = differing_pixels(search[zero:zero + height], template)
        return offset if at_best <= 12 and at_zero >= 30 else 0

    # ----- duplicate protection ---------------------------------------------
    def already_handled(self, frame: np.ndarray, button: Box) -> bool:
        signature = row_signature(frame, button, self.region)
        doc_y = self.page_offset + button.cy
        for record in self.records:
            if abs(button.cx - record.button.cx) > record.button.w:
                continue
            same_place = abs(doc_y - record.doc_y) <= max(14, int(button.h * 0.7))
            same_look = any(signatures_match(signature, s) for s in record.signatures)
            if record.status == "done":
                # A finished row shows Download, so a Convert here is only the
                # same item if the row content also looks identical.
                if same_place and same_look:
                    return True
            else:
                if same_place:
                    return True
                # A sticky button stays put on screen while the page scrolls.
                if same_look and abs(button.cy - record.button.cy) <= 4:
                    return True
        return False

    def pending_buttons(self, frame: np.ndarray) -> List[Box]:
        return [b for b in self.find_convert_buttons(frame)
                if not self.already_handled(frame, b)]

    # ----- step 1: convert ---------------------------------------------------
    def start_conversion(self, button: Box) -> None:
        for attempt in range(1, self.cfg.click_retries + 2):
            frame = self.desktop.capture()
            current = self.convert_at(frame, button)
            if current is None:
                if attempt == 1:
                    raise ItemError("Convert button disappeared before it was clicked")
                return                      # a previous click took effect
            self.click_box(current, f"green Convert button (attempt {attempt})")
            deadline = self.desktop.now() + self.cfg.click_verify_timeout
            while self.desktop.now() < deadline:
                if self.convert_at(self.desktop.capture(), current) is None:
                    log.info("  Verified: the Convert button changed.")
                    return
                self.desktop.sleep(self.cfg.poll_interval)
            log.warning("  The button still reads Convert after attempt %d.", attempt)
        self.save_debug("convert_click_ignored", boxes=[(button, "Convert")])
        raise ItemError("Convert button did not respond to clicks")

    # ----- step 2: wait for the row's Download button ------------------------
    def wait_for_row_download(self, button: Box,
                              anchor: Tuple[np.ndarray, Box]) -> Tuple[Box, int]:
        log.info("  Waiting for conversion (timeout %.0fs)...", self.cfg.conversion_timeout)
        start = self.desktop.now()
        next_report = start + 15
        previous: Optional[Box] = None
        failures = 0
        while self.desktop.now() - start < self.cfg.conversion_timeout:
            frame = self.desktop.capture()
            offset = self.row_offset(frame, anchor)
            expected = button.shift(0, offset)
            found = self.row_download_button(frame, expected)
            if found is not None:
                if previous is not None and abs(found.cy - previous.cy) <= 6 \
                        and abs(found.cx - previous.cx) <= 12:
                    log.info("  Conversion finished after %.0fs: Download button detected.",
                             self.desktop.now() - start)
                    return found, offset
            elif self.row_shows_failure(frame, expected):
                failures += 1
                if failures >= 3:
                    self.save_debug("conversion_failed", frame, [(expected, "failed row")])
                    raise ItemError("the page reports that the conversion failed")
            else:
                failures = 0
            previous = found
            if self.desktop.now() >= next_report:
                log.info("  Still converting... %.0fs elapsed", self.desktop.now() - start)
                next_report += 15
            self.desktop.sleep(self.cfg.poll_interval)
        self.save_debug("conversion_timeout", boxes=[(button, "expected Download here")])
        raise ItemError(f"conversion did not finish within {self.cfg.conversion_timeout:.0f}s")

    # ----- step 3: open the popup --------------------------------------------
    def wait_for_popup(self, before: np.ndarray,
                       old_black: Sequence[Box]) -> Optional[Popup]:
        deadline = self.desktop.now() + self.cfg.popup_timeout
        previous: Optional[Box] = None
        while self.desktop.now() < deadline:
            frame = self.desktop.capture()
            fresh = [b for b in self.black_download_buttons(frame)
                     if not any(b.iou(old) > 0.5 for old in old_black)]
            candidates = []
            for button in fresh:
                cards = find_card_candidates(frame, before, button, self.region)
                if not cards:
                    continue
                popup = Popup(button, cards, before, frame, card=cards[-1])
                self.locate_x(frame, popup)
                candidates.append(popup)
            if candidates:
                # Prefer the candidate whose card also has a close button.
                popup = max(candidates, key=lambda p: p.x_box is not None)
                if previous is not None and popup.button.iou(previous) > 0.8:
                    return popup           # stable: any open animation has finished
                previous = popup.button
            else:
                previous = None
            self.desktop.sleep(min(0.6, self.cfg.poll_interval))
        return None

    def open_popup(self, download: Box) -> Popup:
        for attempt in range(1, self.cfg.click_retries + 2):
            before = self.desktop.capture()
            current = self.row_download_button(before, download)
            if current is None:
                raise ItemError("the row's Download button disappeared before the click")
            old_black = self.black_download_buttons(before)
            files = self.watcher.snapshot()
            self.click_box(current, f"webpage Download button (attempt {attempt})")
            popup = self.wait_for_popup(before, old_black)
            if popup is not None:
                log.info("  Popup detected; black Download button at (%d, %d).",
                         popup.button.cx, popup.button.cy)
                return popup
            now = self.desktop.capture()
            changed = changed_fraction(before, now, self.region)
            started = self.watcher.started_since(files)
            self.save_debug("popup_not_found", now)
            if changed > 0.01:
                raise FatalError(
                    "the screen changed after clicking Download, but no popup with a black "
                    "Download button was recognised. Check the debug screenshot.")
            if started:
                raise ItemError(f"no popup appeared, but a download started ({started}); "
                                "not clicking again to avoid a duplicate")
            log.warning("  No popup and the screen is unchanged; retrying.")
            self.desktop.sleep(self.cfg.retry_delay)
        raise ItemError("the popup never appeared")

    # ----- step 4: black Download --------------------------------------------
    def black_button_at(self, frame: np.ndarray, expected: Box) -> Optional[Box]:
        for box in self.black_download_buttons(frame):
            if box.iou(expected) > 0.5:
                return box
        return None

    def download_from_popup(self, popup: Popup) -> Optional[str]:
        for attempt in range(1, self.cfg.popup_download_retries + 2):
            current = self.black_button_at(self.desktop.capture(), popup.button)
            if current is None:
                if attempt == 1:
                    self.save_debug("black_button_lost")
                    raise FatalError("the popup's black Download button disappeared "
                                     "before it could be clicked")
                break
            files = self.watcher.snapshot()
            self.click_box(current, f"popup's BLACK Download button (attempt {attempt})")
            deadline = self.desktop.now() + self.cfg.download_start_timeout
            while self.desktop.now() < deadline:
                name = self.watcher.started_since(files)
                if name:
                    log.info("  Verified: download started (%s).", name)
                    self.desktop.sleep(self.cfg.download_settle_delay)
                    return name
                self.desktop.sleep(0.5)
            log.warning("  No new file in %s after %.0fs.", self.watcher.folder,
                        self.cfg.download_start_timeout)
        self.save_debug("download_unconfirmed")
        return None

    # ----- step 5: close the popup -------------------------------------------
    def locate_x(self, frame: np.ndarray, popup: Popup) -> Optional[Box]:
        # Smallest (most immediate) card first, then larger outlines.
        for card in popup.cards:
            found = find_close_x(frame, popup.before, card, self.cfg)
            if found:
                popup.card, popup.x_box = card, found[0]
                return found[0]
        # Fallback: ask OCR to read the top-right corner of the card.
        for card in popup.cards:
            corner = Box(card.right - min(110, card.w // 2), card.y,
                         min(110, card.w // 2), min(90, card.h // 2))
            for hit in self.ocr.read_region(frame, corner, "binary"):
                if (hit.text.strip().lower() in ("x", "×", "✕", "✖")
                        and hit.confidence >= self.cfg.min_confidence
                        and is_new_element(frame, popup.before, hit.box)):
                    popup.card, popup.x_box = card, hit.box
                    return hit.box
        return None

    def popup_is_gone(self, frame: np.ndarray, popup: Popup) -> bool:
        # A white card over a white page changes few pixels, so overall similarity
        # alone is not proof. The popup's own controls must be gone as well.
        if popup.x_box:
            to_open = mean_difference(frame, popup.opened, popup.x_box)
            to_before = mean_difference(frame, popup.before, popup.x_box)
            if to_open + 3 < to_before:
                return False                # the X is still on screen
        if self.black_button_at(frame, popup.button) is not None:
            return False
        if changed_fraction(popup.before, frame, popup.card) < 0.10:
            return True                     # the page underneath is visible again
        if changed_fraction(popup.opened, frame, popup.card) < 0.50:
            return False
        return find_close_x(frame, popup.before, popup.card, self.cfg) is None

    def wait_until_closed(self, popup: Popup, timeout: float) -> bool:
        deadline = self.desktop.now() + timeout
        confirmations = 0
        while True:
            if self.popup_is_gone(self.desktop.capture(), popup):
                confirmations += 1
                if confirmations >= 2:      # two readings, so animations cannot fool it
                    return True
            else:
                confirmations = 0
                if self.desktop.now() >= deadline:
                    return False
            self.desktop.sleep(0.5)

    def close_popup(self, popup: Popup) -> None:
        if self.wait_until_closed(popup, 0):
            log.info("  The popup had already closed by itself.")
            return
        for attempt in range(1, self.cfg.close_retries + 1):
            frame = self.desktop.capture()
            x_box = self.locate_x(frame, popup)
            if x_box is None:
                log.warning("  X button not found (attempt %d/%d).",
                            attempt, self.cfg.close_retries)
                self.save_debug("x_not_found", frame, [(popup.card, "popup card")])
                self.desktop.sleep(self.cfg.retry_delay)
            else:
                self.click_box(x_box, f"popup X button (attempt {attempt})")
            if self.wait_until_closed(popup, self.cfg.close_verify_timeout):
                log.info("  Verified: popup closed.")
                return
            log.warning("  The popup is still open.")
        self.save_debug("popup_stuck", boxes=[(popup.card, "popup card")])
        raise FatalError("could not close the popup; stopping so nothing else gets clicked")

    # ----- one item, start to finish -----------------------------------------
    def process_item(self, frame: np.ndarray, button: Box) -> ItemRecord:
        record = ItemRecord(number=len(self.records) + 1,
                            name=self.read_item_name(frame, button), button=button,
                            doc_y=self.page_offset + button.cy,
                            signatures=[row_signature(frame, button, self.region)])
        self.records.append(record)         # registered before clicking: never twice
        log.info("=" * 70)
        log.info("Item #%d '%s' - starting", record.number, record.name)
        anchor = self.anchor_for(frame, button)
        try:
            self.start_conversion(button)
            download, offset = self.wait_for_row_download(button, anchor)
            record.button = button.shift(0, offset)
            record.doc_y += offset
            popup = self.open_popup(download)
            file_name = self.download_from_popup(popup)
            self.close_popup(popup)
            if file_name:
                record.status, record.detail = "done", file_name
            else:
                record.status = "unconfirmed"
                record.detail = "no new file was seen in the Downloads folder"
        except ItemError as exc:
            record.status, record.detail = "failed", str(exc)
        except BaseException as exc:
            record.status, record.detail = "failed", str(exc) or type(exc).__name__
            raise
        self.desktop.sleep(0.3)
        record.signatures.append(row_signature(self.desktop.capture(), record.button,
                                               self.region))
        level = logging.INFO if record.status == "done" else logging.ERROR
        log.log(level, "Item #%d '%s' - %s (%s)", record.number, record.name,
                record.status.upper(), record.detail)
        return record

    # ----- scrolling ---------------------------------------------------------
    def wait_for_page_to_settle(self) -> np.ndarray:
        self.desktop.sleep(self.cfg.scroll_settle_delay)
        deadline = self.desktop.now() + self.cfg.page_load_timeout
        previous = self.desktop.capture()
        while self.desktop.now() < deadline:
            self.desktop.sleep(0.6)
            current = self.desktop.capture()
            if changed_fraction(previous, current, self.region) < 0.004:
                return current
            previous = current
        log.warning("The page is still changing (animation or slow load); continuing.")
        return previous

    def scroll_page(self, attempt: int) -> bool:
        before = self.desktop.capture()
        # A retry scrolls from another spot in case the pointer was over a fixed panel.
        fraction = (0.50, 0.30, 0.70)[attempt % 3]
        # The retry also uses a shorter distance, which breaks up repeating rows.
        amount = int(self.cfg.scroll_amount * (1.0, 0.75, 0.5)[attempt % 3])
        self.desktop.scroll(amount,
                            self.region.x + int(self.region.w * fraction),
                            self.region.y + self.region.h // 2)
        self.park_mouse()
        after = self.wait_for_page_to_settle()
        result = measure_scroll(before, after, self.region)
        if result.moved:
            if result.shift is not None:
                self.last_shift = result.shift
                self.page_offset += result.shift
                log.info("Scrolled %d px.", result.shift)
            else:
                self.page_offset += self.last_shift or int(self.region.h * 0.4)
                log.info("Scrolled (distance estimated).")
        return result.moved

    # ----- main loop ---------------------------------------------------------
    def run(self, max_items: Optional[int] = None) -> None:
        empty_scans = unmoved = scrolls = failures_in_a_row = 0
        while True:
            frame = self.desktop.capture()
            pending = self.pending_buttons(frame)
            if pending:
                empty_scans = unmoved = 0
                log.info("%d unprocessed Convert button(s) visible.", len(pending))
                record = self.process_item(frame, pending[0])
                failures_in_a_row = failures_in_a_row + 1 if record.status != "done" else 0
                if failures_in_a_row >= self.cfg.max_consecutive_failures:
                    raise FatalError(f"{failures_in_a_row} items in a row did not succeed")
                if max_items and len(self.records) >= max_items:
                    log.info("Reached --max-items %d.", max_items)
                    return
                continue

            empty_scans += 1
            if empty_scans < self.cfg.empty_scans_before_scroll:
                log.info("No Convert button found; rescanning shortly.")
                if not self.records and scrolls == 0:
                    self.save_debug("nothing_on_first_screen", frame)
                self.desktop.sleep(self.cfg.retry_delay)
                continue

            if unmoved >= self.cfg.unmoved_scrolls_before_stop:
                log.info("Bottom of the page reached and no unprocessed Convert "
                         "buttons remain. Finished.")
                return
            if scrolls >= self.cfg.max_scrolls:
                raise FatalError(f"scroll limit of {self.cfg.max_scrolls} reached")

            log.info("Everything visible is processed; scrolling down.")
            scrolls += 1
            empty_scans = 0
            if self.scroll_page(unmoved):
                unmoved = 0
            else:
                unmoved += 1
                log.info("The page did not move (%d/%d).", unmoved,
                         self.cfg.unmoved_scrolls_before_stop)
                self.desktop.sleep(self.cfg.bottom_extra_wait)

    def summary(self) -> bool:
        """Log a report. True when every attempted item succeeded."""
        done = [r for r in self.records if r.status == "done"]
        other = [r for r in self.records if r.status != "done"]
        log.info("=" * 70)
        log.info("SUMMARY: %d attempted, %d downloaded, %d need attention.",
                 len(self.records), len(done), len(other))
        for record in other:
            log.info("  #%d '%s': %s - %s", record.number, record.name,
                     record.status, record.detail)
        return not other

    # ----- calibration -------------------------------------------------------
    def dry_run(self) -> int:
        frame = self.desktop.capture()
        accepted = self.find_convert_buttons(frame)
        marks = [(b, "CONVERT") for b in accepted]
        for box in find_button_blobs(green_mask(frame, self.cfg), self.region, self.cfg):
            if box in accepted:
                continue
            text = " ".join(h.text for h in self.ocr.read_region(frame, box.expand(2, 2)))
            log.info("Ignored green area at (%d, %d), %dx%d, text: '%s'",
                     box.cx, box.cy, box.w, box.h, text)
            marks.append((box, "ignored"))
        for number, box in enumerate(accepted, 1):
            log.info("Convert #%d at (%d, %d), size %dx%d, row: '%s'", number,
                     box.cx, box.cy, box.w, box.h, self.read_item_name(frame, box))
        log.info("Dry run: %d Convert button(s) detected. Nothing was clicked.",
                 len(accepted))
        self.save_debug("dry_run", frame, marks)
        return len(accepted)


# =============================================================================
# Entry point
# =============================================================================
def setup_logging(cfg: Config, verbose: bool) -> None:
    # EasyOCR prints a progress bar that crashes on the default Windows code page.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    formatter = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S")
    log.handlers.clear()
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(cfg.log_file, encoding="utf-8")):
        handler.setFormatter(formatter)
        log.addHandler(handler)
    log.setLevel(logging.DEBUG if verbose else logging.INFO)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert and download every item on a page.")
    parser.add_argument("--dry-run", action="store_true",
                        help="detect Convert buttons, save a marked screenshot, click nothing")
    parser.add_argument("--max-items", type=int, help="stop after this many items")
    parser.add_argument("--cpu", action="store_true", help="do not use the GPU")
    parser.add_argument("--downloads-dir", help="folder your browser saves into")
    parser.add_argument("--countdown", type=float, help="seconds to switch to the browser")
    parser.add_argument("--top-ignore", type=float,
                        help="fraction of the screen to ignore at the top (default 0.12)")
    parser.add_argument("--conversion-timeout", type=float, help="seconds per conversion")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cfg = Config()
    if args.cpu:
        cfg.use_gpu = False
    if args.downloads_dir:
        cfg.downloads_dir = args.downloads_dir
    if args.countdown is not None:
        cfg.start_countdown = args.countdown
    if args.top_ignore is not None:
        cfg.ignore_top_fraction = args.top_ignore
    if args.conversion_timeout is not None:
        cfg.conversion_timeout = args.conversion_timeout
    setup_logging(cfg, args.verbose)

    folder = Path(cfg.downloads_dir) if cfg.downloads_dir else windows_downloads_dir()
    if not folder.is_dir():
        log.error("Downloads folder not found: %s (use --downloads-dir)", folder)
        return 2
    log.info("Watching downloads in: %s", folder)

    automation: Optional[Automation] = None
    try:
        desktop = Desktop(cfg)
        ocr = EasyOcrEngine(cfg.use_gpu)
        automation = Automation(cfg, desktop, ocr, DownloadWatcher(folder))
        log.info("Switch to the browser now. Emergency stop: mouse into a screen corner.")
        for remaining in range(int(cfg.start_countdown), 0, -1):
            log.info("Starting in %d...", remaining)
            desktop.sleep(1)
        if args.dry_run:
            return 0 if automation.dry_run() else 1
        automation.park_mouse()
        automation.run(args.max_items)
        return 0 if automation.summary() else 1
    except KeyboardInterrupt:
        log.warning("Stopped by Ctrl+C.")
    except FatalError as exc:
        log.error("STOPPED: %s", exc)
    except ImportError as exc:
        log.error("Missing dependency: %s. Run the install commands in README.md.", exc)
    except Exception as exc:
        if type(exc).__name__ == "FailSafeException":
            log.warning("Emergency stop: the mouse was moved into a screen corner.")
        else:
            log.exception("Unexpected error")
    if automation and not args.dry_run:
        automation.summary()
    return 2


if __name__ == "__main__":
    sys.exit(main())
