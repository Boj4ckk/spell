"""Regenerate `fixtures_baselines_css.json`: where headless Chrome puts the baseline, font by font.

    SPELL_FONTS_DIR=... CHROME=... python -m tests.stack_css.baselines

The fonts are those of `fixtures_font_widths_css.json`; sizes and line heights give ascents and
descents that round both ways. A title is laid out with `text-rendering: geometricPrecision`
(subpixel positioning), and Chromium's baseline depends on it.
"""

import html
import json
import re
from pathlib import Path

from tests.stack_css.chrome import dump_dom, font_faces

SIZES = [13, 24, 37.5, 52, 64, 76.8, 96, 115.2, 128, 211.4]
LINE_HEIGHTS = [1, 1.12, 1.5]
TESTS = Path(__file__).parents[1]
OUT = TESTS / "fixtures_baselines_css.json"


def chrome_baselines(fonts: list) -> dict:
    """Return `{font: [baseline below the line top]}`, sizes then line heights."""
    body = "".join(
        f"<div data-font='{f}' style=\"font-family:'{f}';font-size:{size}px;line-height:{height}\">"
        "<span>H<i></i></span></div>"
        for f in fonts for size in SIZES for height in LINE_HEIGHTS
    )
    page = f"""<!doctype html><meta charset=utf-8><style>{font_faces(fonts)}
div{{position:absolute;left:0;top:0;width:max-content;text-rendering:geometricPrecision}} span,i{{display:inline-block}} i{{width:0;height:0}}
</style>{body}<pre id=out></pre><script>
const weights = Object.fromEntries([...document.fonts].map(f => [f.family.replace(/"/g,''), f.weight]));
for (const d of document.querySelectorAll('div')) d.style.fontWeight = weights[d.dataset.font];
Promise.all([...document.fonts].map(f => f.load())).then(() => {{
  const data = {{}};
  for (const d of document.querySelectorAll('div')) (data[d.dataset.font] ||= []).push(
    d.querySelector('i').getBoundingClientRect().top - d.getBoundingClientRect().top);
  out.textContent = JSON.stringify(data);
}});</script>"""
    return json.loads(html.unescape(re.search(r'<pre id="out">(.*?)</pre>', dump_dom(page), re.S).group(1)))


def main() -> None:
    fonts = list(json.loads((TESTS / "fixtures_font_widths_css.json").read_text())["letters_width"])
    OUT.write_text(json.dumps(
        {"sizes": SIZES, "line_heights": LINE_HEIGHTS, "baselines": chrome_baselines(fonts)}, separators=(",", ":")
    ) + "\n")


if __name__ == "__main__":
    main()
