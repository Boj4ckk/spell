"""Canonical title/subtitle style contract: the SINGLE source of defaults.

The same concept (font size, stroke width, title box, positions) used to be
written in several places with values that did not match; every consumer now
reads this module, and the front end mirrors the same JSON, locked by a parity
test that reads the JSON. Dependency-free on purpose (`json` and `pathlib`) so it
can be imported anywhere without risk of an import cycle.
"""

import json
from pathlib import Path
from typing import Any, Dict

_CONTRACT_PATH = Path(__file__).with_name("title_style_contract.json")

with _CONTRACT_PATH.open(encoding="utf-8") as _fh:
    _CONTRACT: Dict[str, Any] = json.load(_fh)

TITLE: Dict[str, Any] = _CONTRACT["title"]
SUBTITLE: Dict[str, Any] = _CONTRACT["subtitle"]
TEXT: Dict[str, Any] = _CONTRACT["text"]
BACKGROUND_PILL: Dict[str, Any] = _CONTRACT["backgroundPill"]
WORD_BOX: Dict[str, Any] = _CONTRACT["wordBox"]
# Word-flow layout (word by word): horizontal gap BETWEEN WORDS and vertical row gap
# BETWEEN LINES; the renderer reads the same values (wrap + line spacing).
WORD_FLOW: Dict[str, Any] = _CONTRACT["wordFlow"]

# Convenience scalars: the hottest values, named for grep-ability.
TITLE_FONT_SIZE: float = float(TITLE["fontSize"])
TITLE_STROKE_WIDTH: float = float(TITLE["strokeWidth"])
TITLE_COLOR: str = TITLE["color"]
TITLE_STROKE_COLOR: str = TITLE["strokeColor"]
TITLE_BOX_WIDTH: float = float(TITLE["box"]["width"])
TITLE_BOX_HEIGHT: float = float(TITLE["box"]["height"])
TITLE_POSITION_X: float = float(TITLE["position"]["x"])
TITLE_POSITION_Y: float = float(TITLE["position"]["y"])

SUBTITLE_POSITION_X: float = float(SUBTITLE["position"]["x"])
SUBTITLE_POSITION_Y: float = float(SUBTITLE["position"]["y"])
SUBTITLE_BOX_WIDTH: float = float(SUBTITLE["box"]["width"])
SUBTITLE_BOX_HEIGHT: float = float(SUBTITLE["box"]["height"])

LINE_HEIGHT: float = float(TEXT["lineHeight"])
