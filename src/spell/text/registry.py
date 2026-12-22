"""Font registry: id -> TTF file, resolved in an EXPLICIT directory.

A library cannot guess where its caller's fonts live and `spell` ships none, so
the directory is supplied:

  - by the `SPELL_FONTS_DIR` environment variable, read on EVERY resolution (not
    at import: the caller may export it after importing `spell`);
  - or by `set_fonts_dir(path)`, which overrides the environment.

Expected layout: `json/fonts.json` (`{id: {"filename": ...}}`) and `ttf/<filename>`.
With no directory configured, or an unknown id, `get_font_path` returns `None`
and NEVER raises.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger("spell")

ENV_FONTS_DIR = "SPELL_FONTS_DIR"


class FontRegistry:
    def __init__(self, fonts_dir: Path) -> None:
        """Load `fonts_dir/json/fonts.json`.

        Raises:
            OSError, ValueError: the file is absent or invalid.
        """
        fonts_dir = Path(fonts_dir)
        self._ttf_dir = fonts_dir / "ttf"
        raw: dict = json.loads((fonts_dir / "json" / "fonts.json").read_text())
        # Only `filename` is read; the rest of an entry has no effect here.
        self._entries: dict[str, str] = {k: v["filename"] for k, v in raw.items()}

    def _resolve_path(self, font_id: str) -> Path | None:
        filename = self._entries.get(font_id)
        if not filename:
            logger.warning("[FONT-REGISTRY] unknown font %r", font_id)
            return None
        path = self._ttf_dir / filename
        if not path.exists():
            logger.warning("[FONT-REGISTRY] TTF not found: %s", path)
            return None
        return path

    def get_font_path(self, font_id: str) -> str | None:
        """Return the absolute TTF path of `font_id`, or `None` if not found."""
        path = self._resolve_path(font_id)
        return str(path) if path else None


# Directory set by code (takes priority) and the registry already built for a directory.
_dir_override: Path | None = None
_cache: tuple[Path, FontRegistry] | None = None


def set_fonts_dir(path: str | os.PathLike | None) -> None:
    """Set the fonts directory from code; `None` reverts to the environment.

    Also clears the text engine caches keyed by font id, or the same `font_id` would
    keep the old directory's file.
    """
    global _dir_override, _cache
    _dir_override = Path(path) if path is not None else None
    _cache = None
    from spell.text import fonts  # late import: fonts imports this module

    fonts.font_for.cache_clear()


def _fonts_dir() -> Path | None:
    if _dir_override is not None:
        return _dir_override
    env = os.environ.get(ENV_FONTS_DIR)
    return Path(env) if env else None


def get_font_path(font_id: str) -> str | None:
    """Return the TTF path of `font_id`, or `None` (no directory, unknown id or missing file; logs a warning)."""
    global _cache
    d = _fonts_dir()
    if d is None:
        logger.warning("[FONT-REGISTRY] no fonts folder (%s / set_fonts_dir)", ENV_FONTS_DIR)
        return None
    # Read once: `set_fonts_dir` in another thread may reset the global between two reads.
    cached = _cache
    if cached is None or cached[0] != d:
        try:
            _cache = cached = (d, FontRegistry(d))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("[FONT-REGISTRY] unusable folder %s: %s", d, exc)
            return None
    return cached[1].get_font_path(font_id)
