"""Headless Chrome, for the scripts that regenerate the CSS oracles. No test imports it.

The browser is `$CHROME` (default `google-chrome`), its throwaway profile `$CHROME_PROFILE`.
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path

from spell.text.fonts import declared_weight


def font_faces(font_ids) -> str:
    """Return `@font-face` rules naming each font by its id, with the weight its file declares."""
    root = Path(os.environ["SPELL_FONTS_DIR"])
    registry = json.loads((root / "json" / "fonts.json").read_text())
    rules = []
    for font_id in font_ids:
        path = root / "ttf" / registry[font_id]["filename"]
        weight = declared_weight(str(path)) or 400
        rules.append(f"@font-face{{font-family:'{font_id}';font-weight:{weight};src:url('{path.as_uri()}')}}")
    return "".join(rules)


def _run(page: str, *args: str) -> str:
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "page.html"
        source.write_text(page, "utf-8")
        profile = os.environ.get("CHROME_PROFILE", str(Path(folder) / "profile"))
        return subprocess.run(
            [os.environ.get("CHROME", "google-chrome"), "--headless=new", "--disable-gpu",
             "--force-device-scale-factor=1", f"--user-data-dir={profile}", "--no-first-run",
             "--allow-file-access-from-files", "--hide-scrollbars", "--virtual-time-budget=10000",

             *args, source.as_uri()],
            capture_output=True, text=True, timeout=180, check=True,
        ).stdout


def dump_dom(page: str) -> str:
    return _run(page, "--dump-dom")


def screenshot(page: str, out: Path, width: int, height: int) -> None:
    _run(page, f"--screenshot={out}", f"--window-size={width},{height}")
