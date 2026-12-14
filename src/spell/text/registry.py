"""Registre des polices : identifiant -> fichier TTF, résolu dans un dossier EXPLICITE.

Repris du `FontRegistry` de HiLite, avec UN changement de conception : l'original
se terminait par un singleton `FONT_REGISTRY = FontRegistry(<chemin relatif à
l'arbre HiLite>)`. Une bibliothèque ne peut pas deviner où vivent les polices de
son appelant, et `spell` n'en embarque aucune (les TTF de HiLite sont sous OFL,
mais l'alias de marque ne doit pas entrer ici). Le dossier est donc fourni :

  - par la variable d'environnement `SPELL_FONTS_DIR`, lue À CHAQUE résolution
    (pas à l'import : l'appelant peut l'exporter après avoir importé `spell`) ;
  - ou par `set_fonts_dir(path)`, qui l'emporte sur l'environnement.

Disposition attendue du dossier : `json/fonts.json` (`{id: {"filename": ...}}`)
et `ttf/<filename>`. Sans dossier configuré, ou pour un identifiant inconnu,
`get_font_path` rend `None` et ne lève JAMAIS — le comportement historique pour
une police inconnue.

Le `load_font` de HiLite (qui rendait une police d'une bibliothèque d'images tierce) n'est pas repris : le
cœur ne dépend d'aucune bibliothèque d'images, et le moteur de texte n'a jamais utilisé que
`get_font_path`.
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
        """Charge `fonts_dir/json/fonts.json`. Lève si le fichier est absent."""
        fonts_dir = Path(fonts_dir)
        self._ttf_dir = fonts_dir / "ttf"
        raw: dict = json.loads((fonts_dir / "json" / "fonts.json").read_text())
        # Seul `filename` est lu : le reste d'une entrée n'a pas d'effet ici.
        self._entries: dict[str, str] = {k: v["filename"] for k, v in raw.items()}

    def _resolve_path(self, font_id: str) -> Path | None:
        filename = self._entries.get(font_id)
        if not filename:
            logger.warning("[FONT-REGISTRY] police inconnue %r", font_id)
            return None
        path = self._ttf_dir / filename
        if not path.exists():
            logger.warning("[FONT-REGISTRY] TTF introuvable : %s", path)
            return None
        return path

    def get_font_path(self, font_id: str) -> str | None:
        """Chemin absolu du TTF de `font_id`, ou `None` s'il est introuvable."""
        path = self._resolve_path(font_id)
        return str(path) if path else None


# Dossier fixé par code (prioritaire) et registre déjà construit pour un dossier.
_dir_override: Path | None = None
_cache: tuple[Path, FontRegistry] | None = None


def set_fonts_dir(path: str | os.PathLike | None) -> None:
    """Fixe le dossier des polices par code ; `None` revient à l'environnement.

    Vide aussi les caches du moteur de texte indexés par identifiant de police :
    sans cela, un même `font_id` garderait le fichier de l'ancien dossier.
    """
    global _dir_override, _cache
    _dir_override = Path(path) if path is not None else None
    _cache = None
    from spell.text import fonts  # import tardif : fonts importe ce module

    fonts.font_for.cache_clear()


def _fonts_dir() -> Path | None:
    if _dir_override is not None:
        return _dir_override
    env = os.environ.get(ENV_FONTS_DIR)
    return Path(env) if env else None


def get_font_path(font_id: str) -> str | None:
    """Chemin du TTF de `font_id`, ou `None` (aucun dossier, id ou fichier inconnu)."""
    global _cache
    d = _fonts_dir()
    if d is None:
        logger.warning("[FONT-REGISTRY] aucun dossier de polices (%s / set_fonts_dir)", ENV_FONTS_DIR)
        return None
    if _cache is None or _cache[0] != d:
        try:
            _cache = (d, FontRegistry(d))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("[FONT-REGISTRY] dossier inutilisable %s : %s", d, exc)
            return None
    return _cache[1].get_font_path(font_id)
