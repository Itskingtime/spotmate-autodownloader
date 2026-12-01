# OCR Screen Converter

**Browser automation that works from what is on the screen.** It finds buttons by colour with
OpenCV, confirms their text with EasyOCR, and clicks them with PyAutoGUI. No hardcoded
coordinates, no browser extension, no access to the page's code.

![Platform](https://img.shields.io/badge/platform-Windows-blue)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

For each item in a list on a webpage, it runs this cycle:

```
Convert  →  wait  →  Download  →  popup's black Download  →  close with ✕
```

When every visible item is done, it scrolls down, and it stops at the bottom of the page.

It is built for one page layout: green **Convert** buttons on the right of each row, and a
confirmation popup with a black **Download** button. A practice page,
[`test_page.html`](test_page.html), is included. Other layouts may need changes to the
settings or the code.

## Features

- **Finds buttons by look and label.** "Convert All", "Converting..." and
  "Download App" are rejected.
- **Checks each step** before starting the next one.
- **Processes each item once** in a run, including while scrolling.
- **Stops instead of guessing** if a popup is unrecognised or will not close.
- **Dry-run mode** that marks what it detects and clicks nothing.
- **Emergency stop** by pushing the mouse into a screen corner.

## How it works

| Step | How the button is found | How success is checked |
|---|---|---|
| Convert | Green button shape on the right half, and its text is exactly "Convert" | The button no longer reads "Convert" |
| Wait | "Download" text on the **same row** | Seen in the same place twice |
| Popup | A black "Download" button that was not there before the click | Seen in the same place twice |
| Black Download | Same button, checked again just before the click | A new file appears in Downloads |
| Close | An X shape in the popup card's top-right corner | The X and button are gone and the page is back |
| Scroll | Image matching measures how far the page moved | Stops after two scrolls with no movement |

## Install (Windows, PowerShell)

You need Python 3.12. The download is large (about 3 GB), mostly the GPU build of PyTorch.

```powershell
git clone https://github.com/Itskingtime/ocr-screen-converter.git
```

```powershell
Set-Location ocr-screen-converter
```

```powershell
py -3.12 -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

With an NVIDIA GPU (this CUDA 12.8 build was tested on an RTX 5060 laptop GPU):

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Without an NVIDIA GPU, run `.\.venv\Scripts\python.exe -m pip install torch torchvision`
instead.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Do not also install `opencv-python`; it conflicts with the headless package EasyOCR uses.
The first run downloads the EasyOCR models (about 100 MB).

## Prepare the browser

1. Maximise the browser on the primary monitor. Keep zoom at 100%.
2. In Chrome, open `chrome://settings/downloads` and turn **off** "Ask where to save each
   file before downloading" and "Show downloads when they're done".
3. If Chrome asks to allow multiple downloads, allow it for the page you are automating.
4. Scroll to the **top** of the page. The script only scrolls downward.
5. Close chat popups, cookie banners and other overlays.

## Quick start

The easiest way is to double-click **`Start Converter.bat`** and pick from the menu:

| Key | Action |
|---|---|
| `T` | Test: find the buttons without clicking |
| `O` | Process one item |
| `S` | Process everything |
| `Q` | Quit |

You get 10 seconds to click your browser window. Then leave the mouse and keyboard alone.

To try it safely first, open the practice page:

```powershell
Start-Process .\test_page.html
```

### Command line

Dry run (clicks nothing; you have 5 seconds to switch to the browser):

```powershell
.\.venv\Scripts\python.exe ocr_converter.py --dry-run
```

Open the newest `debug\*_dry_run.png`. Every Convert button should be marked `CONVERT`.

One item:

```powershell
.\.venv\Scripts\python.exe ocr_converter.py --max-items 1
```

Everything:

```powershell
.\.venv\Scripts\python.exe ocr_converter.py
```

**Emergency stop:** push the mouse hard into any screen corner, or click the console and
press Ctrl+C.

### Options

| Option | Meaning |
|---|---|
| `--dry-run` | Detect only, save a marked screenshot |
| `--max-items N` | Stop after N items |
| `--countdown 10` | More time to switch windows |
| `--top-ignore 0.15` | Ignore more of the top of the screen (default 0.12) |
| `--downloads-dir "D:\Files"` | Your browser saves somewhere else |
| `--conversion-timeout 600` | Slow conversions (default 300 s) |
| `--cpu` | Do not use the GPU |
| `--verbose` | More logging |

Delays, timeouts, retries, colours, button sizes and OCR thresholds are in the `Config` class
at the top of `ocr_converter.py`.

Exit codes: `0` all succeeded, `1` some items need attention, `2` stopped early.

The record of handled items lasts for one run only. Finished rows show Download, so they are
skipped, but an item that failed halfway and still shows Download must be downloaded by hand.

## Privacy

OCR runs on your computer. Logs go to the console and `ocr_converter.log`, and problem
screenshots go to `debug\`. **Screenshots capture your whole screen**, including browser tabs
and bookmarks. Both are listed in `.gitignore`. Check them before you share them.

## Troubleshooting

| Problem | Fix |
|---|---|
| Dry run finds no buttons | Read the "Ignored green area" log lines. If your button is not listed, widen `green_hsv_low` / `green_hsv_high`, or check the button size limits. If it is listed with the right text, lower `min_confidence` |
| Buttons at the top are ignored, or toolbar items are detected | Change `--top-ignore` |
| "no popup with a black Download button" | For a dark grey button, raise `black_max_value` (for example to 100). For a very wide one, raise `popup_button_max_width` or `popup_button_max_aspect` |
| "X button not found" | See `debug\*_x_not_found.png`. Lower `x_min_score` to 0.75, or raise `x_max_size` for a large X |
| "No new file in Downloads" | Check `--downloads-dir`, the Chrome settings above, and any blocked-download warning |
| Scroll skips items | Use a smaller `scroll_amount`, such as `-360` |
| Page does not scroll | The list may be in its own scroll box; keep it under the middle of the screen |
| Clicks land in the wrong place | Use the primary monitor, and do not change display scaling while it runs |

## Testing

The simulation runs the automation loop against drawn screens. It needs OpenCV, NumPy and
Pillow.

```powershell
.\.venv\Scripts\python.exe tests\test_simulation.py
```

Text reading, the mouse and the website are simulated, so it does **not** test EasyOCR
accuracy or behaviour on a real site.

## Use responsibly

Use this only on sites that allow automated use, and only to download files you have the
right to copy. You are responsible for following the site's terms and copyright law.

## License

[MIT](LICENSE) © 2026 Itskingtime
