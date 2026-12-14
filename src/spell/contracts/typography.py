"""Canonical title/subtitle style contract — the SINGLE source of defaults.

Audit E01-E07: the same concept (default font size, stroke width, title box,
positions…) used to be written in up to five places with values that did NOT
match (fontSize 3/4/6/7, strokeWidth 0/0.4/0.5/0.6/2 depending on the code
path), and `model_dump` then MATERIALISED the backend-only values into
`montage_json`. Every backend consumer now reads this module; the frontend
mirrors the same JSON in `frontend-react/src/utils/titleContract.ts`, locked
by a vitest parity test that reads THIS file — a divergence between the two
sides fails the frontend gate.

Dependency-free on purpose (json + pathlib only): imported from `models/`,
`buisness/` and `services/` alike without any risk of an import cycle.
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
# Disposition du flux de mots (mot-à-mot) : gap horizontal ENTRE MOTS et
# row-gap vertical ENTRE LIGNES du flex de la preview — le rendu lit les
# mêmes valeurs (wrap + _multiline_spacing).
WORD_FLOW: Dict[str, Any] = _CONTRACT["wordFlow"]

# Convenience scalars — the hottest values, named for grep-ability.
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
