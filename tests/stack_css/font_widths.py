"""Regenerate `fixtures_font_widths_css.json`: text widths of every font, read from headless Chrome.

    SPELL_FONTS_DIR=... python -m tests.stack_css.font_widths /usr/bin/google-chrome
"""

import html
import json
import os
import re
from pathlib import Path

from tests.stack_css.chrome import dump_dom, font_faces

SIZE = 100
TEXT = "Quiet Zephyr 0123"
OUT = Path(__file__).parents[1] / "fixtures_font_widths_css.json"


def main() -> None:
    fonts = json.loads((Path(os.environ["SPELL_FONTS_DIR"]) / "json" / "fonts.json").read_text())
    body = "".join(
        f"<div style=\"font-family:'{f}';font-size:{SIZE}px\">"
        + "".join(f"<span>{'&nbsp;' if c == ' ' else c}</span>" for c in TEXT)
        + "</div>"
        for f in fonts
    )
    page = f"""<!doctype html><meta charset=utf-8><style>{font_faces(fonts)}
div{{width:max-content;white-space:nowrap}} span{{display:inline-block}}
div,span{{font-weight:inherit}}</style>{body}<pre id=out></pre><script>
for (const d of document.querySelectorAll('div')) d.style.fontWeight = [...document.fonts].find(
  f => f.family.replace(/"/g,'') === d.style.fontFamily.replace(/"/g,'')).weight;
document.fonts.ready.then(() => Promise.all([...document.fonts].map(f => f.load()))).then(() => {{
  out.textContent = JSON.stringify([...document.querySelectorAll('div')].map(d => d.getBoundingClientRect().width));
}});</script>"""
    widths = json.loads(html.unescape(re.search(r'<pre id="out">(.*?)</pre>', dump_dom(page), re.S).group(1)))
    OUT.write_text(json.dumps(
        {"size_px": SIZE, "text": TEXT, "threshold_px": 0.5, "letters_width": dict(zip(fonts, widths))}, indent=1
    ) + "\n")


if __name__ == "__main__":
    main()
