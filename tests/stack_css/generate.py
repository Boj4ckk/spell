"""Regenerate `fixtures_stack_css/`: one screenshot per case and the boxes Chrome laid out.

    SPELL_FONTS_DIR=... python -m tests.stack_css.generate [case ...]
"""

import html
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import skia

from spell.text.fonts import declared_weight
from tests.stack_css.cases import CASES, HEIGHT, WIDTH
from tests.stack_css.chrome import dump_dom, font_faces, screenshot
from tests.stack_css.page import STYLE, cell

OUT = Path(__file__).parents[1] / "fixtures_stack_css"
COLUMNS = 4


def main(names: list) -> None:
    names = names or list(CASES)
    fonts = sorted({line.font_id for name in names for line in CASES[name].lines})
    registry = json.loads((Path(os.environ["SPELL_FONTS_DIR"]) / "json" / "fonts.json").read_text())
    weights = {f: declared_weight(registry[f]["filename"]) or 400 for f in fonts}
    rows = -(-len(names) // COLUMNS)
    cells = "".join(
        cell(name, CASES[name], i % COLUMNS * WIDTH, i // COLUMNS * HEIGHT) for i, name in enumerate(names)
    )
    # A line asks for the weight its font was declared with, or Chromium would fake a bold.
    for font, weight in weights.items():
        cells = cells.replace(f"font-family:'{font}';", f"font-family:'{font}';font-weight:{weight};")
    preload = "".join(f'<span style="font-family:\'{f}\';font-weight:{w};position:absolute;left:-999px">a</span>'
                      for f, w in weights.items())
    page = f"""<!doctype html><meta charset=utf-8><style>{font_faces(fonts)}{STYLE}</style>{preload}{cells}"""
    rects = page + """<pre id=out></pre><script>
document.fonts.ready.then(() => {
  const data = {};
  for (const cell of document.querySelectorAll('.cell')) {
    const o = cell.getBoundingClientRect();
    const rel = e => { const r = e.getBoundingClientRect(); return [r.x - o.x, r.y - o.y, r.width, r.height]; };
    data[cell.dataset.name] = {lines: [...cell.querySelectorAll('.l')].map(rel),
                               letters: [...cell.querySelectorAll('.c')].map(rel)};
  }
  out.textContent = JSON.stringify(data);
});</script>"""
    data = json.loads(html.unescape(re.search(r'<pre id="out">(.*?)</pre>', dump_dom(rects), re.S).group(1)))
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        shot = Path(folder) / "shot.png"
        screenshot(page, shot, COLUMNS * WIDTH, rows * HEIGHT)
        image = skia.Image.open(str(shot))
        assert (image.width(), image.height()) == (COLUMNS * WIDTH, rows * HEIGHT)
        for i, name in enumerate(names):
            x, y = i % COLUMNS * WIDTH, i // COLUMNS * HEIGHT
            image.makeSubset(skia.IRect.MakeXYWH(x, y, WIDTH, HEIGHT)).save(str(OUT / f"{name}.png"), skia.kPNG)
    path = OUT / "boxes.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    known.update(data)
    path.write_text(json.dumps({k: known[k] for k in CASES if k in known}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
