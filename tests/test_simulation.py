"""End-to-end test against a simulated screen. No mouse, browser or EasyOCR needed.

The real OpenCV detection and the real automation loop run on drawn frames.
Only text recognition is faked (it returns the text that was drawn).

Run:  python tests/test_simulation.py
"""

import logging
import shutil
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ocr_converter as oc  # noqa: E402

W, H = 1920, 1200
TOP, BOTTOM = 144, 1140
GREEN, BLUE, BLACK, WHITE = (22, 163, 74), (37, 99, 235), (17, 17, 17), (255, 255, 255)


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


class FakeSite:
    """Stands in for the Desktop class: a browser window showing a list of items."""

    def __init__(self, downloads, items=14, style="dim", row=125, failing=(),
                 stubborn_x=(), identical_titles=False, autoclose=()):
        self.downloads = Path(downloads)
        self.count, self.style, self.row = items, style, row
        self.failing, self.stubborn_x = set(failing), set(stubborn_x)
        self.autoclose = set(autoclose)
        self.identical = identical_titles
        self.state = ["convert"] * items
        self.ready_at = [0.0] * items
        self.popup = None
        self.scroll_y = 0
        self.clock = 0.0
        self.log = []                      # (action, item) for every click
        self.truth = OrderedDict()         # id(frame) -> (frame, texts)
        self.targets = []

    # -- Desktop interface ---------------------------------------------------
    def search_region(self):
        return oc.Box(0, TOP, W, BOTTOM - TOP)

    def now(self):
        return self.clock

    def sleep(self, seconds):
        self.clock += seconds

    def move(self, x, y):
        pass

    def scroll(self, amount, x, y):
        if self.popup is None:
            max_scroll = max(0, 200 + self.count * self.row + 40 - (BOTTOM - TOP))
            step = int(-amount * 500 / 480)
            self.scroll_y = min(max_scroll, max(0, self.scroll_y + step))

    def capture(self):
        self._advance()
        frame, texts, self.targets = self._render()
        self.truth[id(frame)] = (frame, texts)
        while len(self.truth) > 60:
            self.truth.popitem(last=False)
        return frame

    def click(self, x, y):
        self.clock += 0.2
        self._advance()
        _, _, targets = self._render()
        for box, action, item in reversed(targets):
            if box.contains_point(x, y):
                self.log.append((action, item))
                self._apply(action, item)
                return
        self.log.append(("STRAY", (x, y)))

    # -- Site behaviour ------------------------------------------------------
    def _advance(self):
        for i, state in enumerate(self.state):
            if state == "converting" and self.clock >= self.ready_at[i]:
                self.state[i] = "failed" if i in self.failing else "download"

    def _apply(self, action, item):
        if action == "convert":
            self.state[item] = "converting"
            self.ready_at[item] = self.clock + 4 + (item % 4) * 7
        elif action == "download":
            self.popup = item
        elif action == "black":
            (self.downloads / f"file_{item}.zip").write_text("x")
            if item in self.autoclose:
                self.popup = None
        elif action == "x":
            if item in self.stubborn_x:
                self.stubborn_x.discard(item)      # the first click is ignored
            else:
                self.popup = None

    # -- Drawing -------------------------------------------------------------
    def _render(self):
        image = Image.new("RGB", (W, H), {"flat": (255, 255, 255), "wide": (0, 0, 0)}
                          .get(self.style, (244, 245, 247)))
        draw = ImageDraw.Draw(image)
        texts, targets = [], []

        def label(x, y, text, size=22, fill=(30, 30, 30), anchor="lm"):
            f = font(size)
            draw.text((x, y), text, font=f, fill=fill, anchor=anchor)
            left, top, right, bottom = draw.textbbox((x, y), text, font=f, anchor=anchor)
            texts.append((text, oc.Box(left, top, right - left, bottom - top)))

        def button(box, text, fill, colour=WHITE, outline=None):
            draw.rounded_rectangle([box.x, box.y, box.right, box.bottom], 9,
                                   fill=fill, outline=outline, width=2)
            label(box.cx, box.cy, text, 22, colour, "mm")

        offset = TOP - self.scroll_y
        label(300, offset + 80, "My files", 40)
        button(oc.Box(1560, offset + 50, 190, 54), "Convert All", GREEN)
        targets.append((oc.Box(1560, offset + 50, 190, 54), "WRONG convert-all", -1))

        for i in range(self.count):
            top = offset + 190 + i * self.row
            if top + self.row < 0 or top > H:
                continue
            if self.style == "wide":
                draw.line([416, top + self.row - 2, 1780, top + self.row - 2],
                          fill=(110, 110, 110))
            else:
                draw.rounded_rectangle([280, top + 8, 1780, top + self.row - 12], 10,
                                       fill=WHITE, outline=(222, 224, 228))
            mid = top + self.row // 2 - 2
            title = "document.pdf" if self.identical else f"report_{i + 1:02d}.pdf"
            label(320, mid, title,
                  fill=(200, 200, 200) if self.style == "wide" else (30, 30, 30))
            box = oc.Box(1580, mid - 26, 160, 52)
            state = self.state[i]
            if state == "convert":
                button(box, "Convert", GREEN)
                targets.append((box, "convert", i))
            elif state == "converting":
                button(box, "Converting...", (156, 163, 175))
            elif state == "failed":
                label(1620, mid, "Failed", 22, (200, 30, 30))
            else:
                box = oc.Box(1565, mid - 26, 175, 52)
                if self.style in ("dim", "wide"):
                    button(box, "Download", GREEN)
                elif self.style == "flat":
                    button(box, "Download", BLUE)
                else:
                    button(box, "Download", WHITE, (30, 30, 30), (90, 90, 90))
                targets.append((box, "download", i))

        if self.popup is not None and self.style == "wide":
            # A header with a divider line, a black button nearly as wide as the
            # card, and green look-alike buttons.
            image = Image.blend(image, Image.new("RGB", (W, H), (0, 0, 0)), 0.5)
            draw = ImageDraw.Draw(image)
            card = oc.Box(649, 187, 623, 510)
            texts = [t for t in texts if t[1].right < card.x or t[1].x > card.right
                     or t[1].bottom < card.y or t[1].y > card.bottom]
            targets = []
            draw.rounded_rectangle([card.x, card.y, card.right, card.bottom], 8, fill=WHITE)
            draw.line([card.x, 265, card.right, 265], fill=(222, 226, 230))
            label(669, 226, "Your file is ready", 26)
            label(669, 362, "Choose one of the options below", 20)
            for top, text, action in ((456, "Get Premium", "WRONG premium"),
                                      (516, "Download", "black"),
                                      (573, "Download Our App", "WRONG app"),
                                      (630, "Download in High Quality", "WRONG quality")):
                box = oc.Box(669, top, 583, 47)
                button(box, text, (33, 37, 41) if action == "black" else (5, 150, 105))
                targets.append((box, action, self.popup))
            cx, cy = 1242, 226
            draw.line([cx - 9, cy - 9, cx + 9, cy + 9], fill=(130, 130, 130), width=3)
            draw.line([cx - 9, cy + 9, cx + 9, cy - 9], fill=(130, 130, 130), width=3)
            targets.append((oc.Box(cx - 18, cy - 18, 36, 36), "x", self.popup))
        elif self.popup is not None:
            dim = {"dim": 0.5, "flat": 0.0, "dark": 0.75}[self.style]
            if dim:
                image = Image.blend(image, Image.new("RGB", (W, H), (0, 0, 0)), dim)
                draw = ImageDraw.Draw(image)
            card = oc.Box(660, 420, 600, 340)
            texts = [t for t in texts if not card.contains_point(t[1].cx, t[1].cy)
                     and not card.contains_point(t[1].x, t[1].cy)
                     and not card.contains_point(t[1].right, t[1].cy)]
            targets = []                   # the page cannot be clicked now
            draw.rounded_rectangle([card.x, card.y, card.right, card.bottom], 16, fill=WHITE,
                                   outline=(205, 208, 214) if self.style == "flat" else None)
            label(card.x + 40, card.y + 70, "Your file is ready", 30)
            label(card.x + 40, card.y + 130, "export_box.zip (2 MB)", 20)
            black = oc.Box(card.cx - 130, card.bottom - 110, 260, 60)
            button(black, "Download", BLACK)
            targets.append((black, "black", self.popup))
            cx, cy = card.right - 36, card.y + 36
            if self.style == "flat":       # a text glyph
                draw.text((cx, cy), "×", font=font(36), fill=(90, 90, 90), anchor="mm")
            else:
                if self.style == "dark":   # X inside a pale circle
                    draw.ellipse([cx - 20, cy - 20, cx + 20, cy + 20], fill=(229, 231, 235))
                draw.line([cx - 8, cy - 8, cx + 8, cy + 8], fill=(55, 65, 81), width=3)
                draw.line([cx - 8, cy + 8, cx + 8, cy - 8], fill=(55, 65, 81), width=3)
            targets.append((oc.Box(cx - 18, cy - 18, 36, 36), "x", self.popup))

        # Browser chrome, with a tab close button that must never be clicked.
        draw = ImageDraw.Draw(image)
        draw.rectangle([0, 0, W, TOP - 1], fill=(222, 225, 230))
        draw.text((120, 30), "Converter   ×", font=font(22), fill=(20, 20, 20))
        draw.rectangle([0, BOTTOM, W, H], fill=(32, 32, 32))
        frame = np.array(image)[:, :, ::-1].copy()
        return frame, texts, targets


class FakeOcr:
    def __init__(self, site):
        self.site = site

    def read_region(self, frame, box, variant="plain"):
        _, texts = self.site.truth[id(frame)]
        return [oc.TextHit(text, 0.95, where) for text, where in texts
                if box.contains_point(where.cx, where.cy)
                and box.clip(where).area > where.area * 0.8]


def run_scenario(name, failing=(), **site_options):
    folder = Path(tempfile.mkdtemp(prefix="ocr_sim_"))
    try:
        site = FakeSite(folder, failing=failing, **site_options)
        cfg = oc.Config(debug_dir=str(folder / "debug"), log_file=str(folder / "run.log"))
        automation = oc.Automation(cfg, site, FakeOcr(site), oc.DownloadWatcher(folder))
        error = None
        try:
            automation.run()
        except oc.FatalError as exc:
            error = str(exc)

        problems = []
        if error:
            problems.append(f"fatal: {error}")
        for i in range(site.count):
            actions = [a for a, item in site.log if item == i]
            if i in failing:
                expected = ["convert"]
            else:
                expected = ["convert", "download", "black", "x"]
                if i in site_options.get("stubborn_x", ()):
                    expected.append("x")
                if i in site_options.get("autoclose", ()):
                    expected.remove("x")
            if actions != expected:
                problems.append(f"item {i + 1}: clicks {actions}, expected {expected}")
        stray = [entry for entry in site.log
                 if entry[0] == "STRAY" or entry[0].startswith("WRONG")]
        if stray:
            problems.append(f"stray clicks: {stray}")
        if site.popup is not None:
            problems.append("popup left open")
        print(f"{'PASS' if not problems else 'FAIL'}  {name}: "
              f"{len(automation.records)} items attempted, {len(site.log)} clicks")
        for problem in problems[:8]:
            print("      ", problem)
        if problems and (folder / "debug").exists():
            keep = Path(tempfile.gettempdir()) / "ocr_sim_failed" / name.replace(" ", "_")
            shutil.copytree(folder / "debug", keep, dirs_exist_ok=True)
            print("       debug images:", keep)
        return not problems
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def unit_checks():
    cfg = oc.Config()

    def match(text, target):
        return oc.label_matches([oc.TextHit(text, 0.9, oc.Box(0, 0, 10, 10))], target, cfg)

    accepted = [("Convert", "convert"), ("C0nvert", "convert"), ("Convet", "convert"),
                ("DOWNLOAD", "download"), ("↓ Download", "download"),
                ("Dovnload", "download")]
    rejected = [("Convert All", "convert"), ("Converting...", "convert"),
                ("Converted", "convert"), ("Download All", "download"),
                ("Downloads", "download"), ("Downloading", "download"), ("Cancel", "convert")]
    bad = [t for t, w in accepted if not match(t, w)] + [t for t, w in rejected if match(t, w)]

    folder = Path(tempfile.mkdtemp(prefix="ocr_watch_"))
    try:
        watcher = oc.DownloadWatcher(folder)
        (folder / "a.zip.crdownload").write_text("1")
        old = watcher.snapshot()
        (folder / "a.zip.crdownload").rename(folder / "a.zip")
        if watcher.started_since(old) is not None:
            bad.append("an earlier download finishing counted as a new one")
        (folder / "b.zip").write_text("2")
        if watcher.started_since(old) is None:
            bad.append("a new download was missed")
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    print(f"{'PASS' if not bad else 'FAIL'}  label matching and download watcher {bad or ''}")
    return not bad


def row_identity_check():
    """Rows differing by one digit, with titles far left of the button, as in Chrome."""
    folder = Path(tempfile.mkdtemp(prefix="ocr_rows_"))
    try:
        site = FakeSite(folder, items=8, style="flat")
        automation = oc.Automation(oc.Config(), site, FakeOcr(site),
                                   oc.DownloadWatcher(folder))
        region = site.search_region()
        frame = site.capture()
        buttons = automation.find_convert_buttons(frame)
        signatures = [oc.row_signature(frame, b, region) for b in buttons]
        problems = []
        if any(oc.signatures_match(a, b) for i, a in enumerate(signatures)
               for b in signatures[i + 1:]):
            problems.append("two different rows look identical")
        anchor = automation.anchor_for(frame, buttons[2])
        site.scroll_y = 125                    # the layout jumps by exactly one row
        moved = site.capture()
        offset = automation.row_offset(moved, anchor)
        if offset != -125:
            problems.append(f"row tracking returned {offset}, expected -125")
        if not oc.signatures_match(
                signatures[2], oc.row_signature(moved, buttons[2].shift(0, -125), region)):
            problems.append("the same row no longer matches itself after moving")
        print(f"{'PASS' if not problems else 'FAIL'}  telling similar rows apart {problems or ''}")
        return not problems
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def stuck_popup_check():
    """A popup that never closes must stop the run before anything else is clicked."""
    folder = Path(tempfile.mkdtemp(prefix="ocr_stuck_"))
    try:
        site = FakeSite(folder, items=5, style="flat")
        apply = site._apply
        site._apply = lambda action, item: None if action == "x" else apply(action, item)
        cfg = oc.Config(debug_dir=str(folder / "debug"))
        automation = oc.Automation(cfg, site, FakeOcr(site), oc.DownloadWatcher(folder))
        try:
            automation.run()
            stopped = False
        except oc.FatalError:
            stopped = True
        actions = [a for a, _ in site.log]
        good = (stopped and site.popup == 0
                and actions == ["convert", "download", "black"] + ["x"] * cfg.close_retries)
        print(f"{'PASS' if good else 'FAIL'}  stuck popup stops the run: {actions}")
        return good
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    logging.getLogger("converter").addHandler(logging.NullHandler())
    logging.getLogger("converter").propagate = False
    results = [
        unit_checks(),
        run_scenario("dimmed popup, green page Download", style="dim"),
        run_scenario("no overlay, text X, blue Download", style="flat"),
        run_scenario("dark overlay, circled X, outline Download", style="dark"),
        run_scenario("X ignores first click", style="dim", items=6, stubborn_x=(1, 3)),
        run_scenario("popup closes itself", style="dim", items=5, autoclose=(2,)),
        run_scenario("failed conversions are not retried", style="dim", items=12,
                     failing=(2, 7, 11)),
        run_scenario("identical titles, period equals scroll", style="dim", items=24,
                     identical_titles=True),
        run_scenario("short page that cannot scroll", style="flat", items=3),
        run_scenario("full-width black button under a header divider", style="wide"),
        stuck_popup_check(),
        row_identity_check(),
    ]
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)
