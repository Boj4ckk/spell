"""Cache de rastérisation — ne pas redessiner ce dont les pixels n'ont pas bougé.

`compositor.render_frame` rastérise chaque calque actif à chaque frame : un titre
figé de deux secondes est donc reposé 60 fois à l'identique — mise en page,
shaping HarfBuzz, ombres, contours, halos, tout refait pour rien. Ce module pose
une couche DEVANT `rasterize` : il retient l'image produite, indexée par une CLÉ
qui résume tout ce qui détermine ses pixels, et la ressert tant que la clé ne
bouge pas.

Le cache est un CONTRAT, pas une optimisation. Si deux états distincts peuvent
produire la même clé, on affiche la mauvaise image — et ça ne lève jamais. La
seule chose qui compte ici est donc que la clé soit EXHAUSTIVE : pour chaque
champ qui peut changer un pixel, on décide explicitement s'il entre dans la clé
(voir `_token`) ou pourquoi il ne peut pas la faire varier.

Un cache sans borne est une fuite : un montage de deux minutes à 30 i/s avec dix
calques, c'est 36 000 rastérisations. On borne donc le cache en ENTRÉES et en
OCTETS (`RasterCache`), avec une éviction LRU — le plus ancien usage part le
premier.

`functools.lru_cache` ne suffit pas : il borne par nombre d'entrées, jamais par
mémoire (une frame pleine fait 8,3 Mo, un titre quelques centaines de Ko, un
seul plafond d'entrées ne dit rien du pic), et il ne sait ni se désactiver ni
rendre un taux de succès par type de contenu — les deux signaux que cette
mission exige. D'où une classe minuscule plutôt qu'un décorateur.

Les contrôles :

    cd backend && PYTHONPATH=src uv run python -m spell.render.cache_checks
"""

from __future__ import annotations

import os
from collections import OrderedDict
from dataclasses import fields, is_dataclass
from typing import Dict, Optional, Tuple

from spell.io.decoder import decodeur_image
from spell.render.rasterizer import (
    _active_span,
    _caret_state,
    rasterize,
)
from spell.scene import (
    GroupContent,
    ImageContent,
    Layer,
    Raster,
    SolidContent,
    VideoContent,
)

# Bornes du cache, annoncées ici et nulle part ailleurs. 64 ENTRÉES : un montage
# réel a une poignée de calques, dont la plupart sont figés ; on veut survivre à
# plusieurs dizaines de calques distincts sans évincer ce qui sert encore. 256 Mo
# en OCTETS : une frame pleine 1080×1920 pèse 8,3 Mo, donc la borne couvre une
# trentaine de calques plein cadre — bien au-delà de ce qu'un composite garde en
# vie à un instant donné, et loin des 7,4 Go qu'un rendu non borné atteindrait.
MAX_ENTRIES = 64
MAX_MEGABYTES = 256

# Une image Skia RGBA (`kN32`, 8 bits par canal) : 4 octets par pixel. C'est la
# seule conversion dont l'éviction mémoire a besoin.
BYTES_PER_PIXEL = 4


def _image_bytes(image) -> int:
    """Le poids d'une image Skia en mémoire — ce que l'éviction compte."""
    return image.width() * image.height() * BYTES_PER_PIXEL


def _freeze(value):
    """Rend HACHABLE une valeur du modèle, sans la modifier.

    `Layer` et `TitleContent` sont des dataclasses MUTABLES : elles ne sont pas
    hachables, et on ne veut pas les figer au prix d'un `frozen=True` qui
    interdirait au front de les régler. On projette donc récursivement chaque
    dataclass en un tuple de (nom de type, champs) — la structure ET les valeurs,
    jamais l'identité — et les listes/tuples/dicts de la même façon. Un `Style`
    ou une `GradientFill` n'est jamais atteint par un `hash()` direct : c'est
    pourtant lui qui décide des couleurs, donc il DOIT entrer dans la clé.
    """
    if is_dataclass(value) and not isinstance(value, type):
        return (type(value).__name__, tuple(
            (champ.name, _freeze(getattr(value, champ.name)))
            for champ in fields(value)
        ))
    if isinstance(value, dict):
        return ("dict", tuple((cle, _freeze(valeur)) for cle, valeur in sorted(value.items())))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _geometry(scene_w: float, scene_h: float, scale: float, layer: Layer) -> tuple:
    """La géométrie EN PIXELS qui fixe la taille de la surface rastérisée.

    `rasterize` multiplie d'abord la scène par `scale` (arrondi au pixel), puis
    en déduit la boîte du calque : on rejoue EXACTEMENT le même calcul pour que
    la clé dépende de la géométrie réellement peinte, et non des pourcentages
    d'entrée. C'est ce qui met le `scale` de rastérisation, la taille de la
    boîte et celle de la scène dans la clé, d'un seul geste.

    Le `scale` BRUT figure aussi dans la clé, et pas seulement son produit
    arrondi : deux couples (scène, scale) distincts peuvent tomber sur le même
    entier après arrondi, mais `rasterize` estampille le `Raster` du `scale`
    BRUT — le composite redivise par lui. Les confondre servirait une image dont
    la densité annoncée est fausse.
    """
    return (
        round(scene_w * scale),
        round(scene_h * scale),
        scale,
        layer.width,
        layer.height,
    )


def _classify(layer: Layer) -> str:
    """Le type de contenu, pour le taux de succès — jamais pour la clé.

    Le type ne change pas un pixel : il n'entre pas dans la clé. Il sert
    uniquement à lire le taux de succès PAR NATURE, seul moyen de vérifier que
    le titre figé touche et que la vidéo, elle, ne touche pas.
    """
    content = layer.content
    if isinstance(content, ImageContent):
        return "image_anime" if decodeur_image(content.path).animee else "image_fixe"
    if isinstance(content, VideoContent):
        return "video"
    if isinstance(content, GroupContent):
        return "groupe"
    if isinstance(content, SolidContent):
        return "aplat"
    if content.animators:
        return "title_anime"
    if content.words and content.active_style is not None:
        return "title_karaoke"
    return "title_fige"


def _token(
    layer: Layer, scene_w: float, scene_h: float, t: float, scale: float
) -> Optional[tuple]:
    """La clé de contenu d'un calque, ou `None` quand il ne faut PAS le cacher.

    Une liste EXPLICITE de ce qui entre dans la clé, tranchée champ par champ :

      - tout le `content` figé (`_freeze`) : texte, police, taille, style
        complet (remplissages, contours, ombres, halos), alignements, fond,
        modes `box`/`overflow`/`word_break`, ainsi que `words` et `active_style` ;
      - l'ÉTENDUE du mot actif du karaoké à l'instant `t` (`_active_span`, le
        MÊME appel que le rastériseur) et l'ÉTAT DU CARET (`_caret_state`, même
        règle) : les deux seules dépendances au temps d'un titre sans animateur,
        donc les seules choses qui DOIVENT faire changer la clé au fil des
        frames ;
      - la géométrie en pixels (`_geometry`).

    Écartés, avec leur raison :

      - `x`, `y`, `z`, `transform`, `animation`, `opacity` : le composite les
        applique APRÈS `rasterize` (matrice, pinceau, tri z) ; ils ne touchent
        aucun pixel de l'image rastérisée ;
      - `blend` et `color_key` : pour la MÊME raison, et c'est délibéré. Les
        deux vivent dans le pinceau du composite (`compositor._pinceau`), donc
        l'image rastérisée est identique avec et sans eux — deux calques qui ne
        diffèrent que par leur mode de fusion peuvent et doivent partager une
        entrée de cache. Les faire entrer dans la clé serait inoffensif mais
        gaspillerait le cache ; les y oublier serait un défaut SI jamais
        l'incrustation descendait un jour dans le rastériseur ;
      - `start` (d'un titre) : ne sert qu'à `elapsed = t - start`, lui-même lu
        uniquement par les animateurs de texte — et ces calques-là ne sont pas
        cachés (voir juste après), donc `start` ne peut pas faire varier une
        image mise en cache ;
      - `end` : ne choisit que l'ACTIVITÉ du calque, jamais ses pixels ;
      - `id`, `kind` : aucune influence sur le rendu.

    Rend `None` — donc pas de cache — pour tout ce dont les pixels changent à
    chaque frame, où la clé ne toucherait jamais et où la moindre erreur de
    calcul afficherait du périmé :

      - VIDÉO : chaque frame décodée diffère, la clé dépendrait de `t` → aucun
        succès possible, un coût de hachage pour rien. On laisse le décodeur au
        chemin direct.
      - GROUPES : un groupe ne se rastérise PAS (ses enfants sont rastérisés un
        à un, chacun avec SA clé, par `compositor._place`) ; la clé d'un groupe
        n'a donc pas d'image à désigner, et la figer à `None` évite aussi de
        suivre récursivement des enfants — un groupe cyclique ferait boucler
        `_freeze` sans fin.
      - TITRES ANIMÉS : la valeur animée de chaque unité dépend de `elapsed`, si
        bien que les pixels changent à chaque frame ; on tranche franchement —
        on ne cache pas. Un cache qui rendrait une image périmée n'est pas
        acceptable ; un cache qui n'aide jamais l'est (voir le rapport).

    Le karaoké reste CACHABLE, lui : ses pixels ne changent qu'au changement de
    mot actif, et `_active_span` fait exactement entrer ce changement dans la clé
    — un succès tant que le mot ne bouge pas, un échec au passage au suivant.
    """
    content = layer.content
    if isinstance(content, ImageContent):
        # Une image n'est ni « figée » ni « animée » du point de vue du cache :
        # c'est une image par INDEX montré, et l'index suffit. La clef porte donc
        # l'index que le décodeur rendrait à cet instant — le MÊME appel que le
        # rastériseur (`index_for`) —, exactement comme `_active_span` fait
        # entrer le mot actif du karaoké. Une fixe est le cas idéal : son index
        # ne vaut jamais que 0, donc la clef ne bouge pas et le cache touche à
        # tous les coups.
        return (
            _freeze(content),
            decodeur_image(content.path).index_for(t - layer.start, content.loop),
            _geometry(scene_w, scene_h, scale, layer),
        )
    if isinstance(content, (VideoContent, GroupContent)):
        return None
    if isinstance(content, SolidContent):
        # Un aplat ne dépend NI du temps ni du texte : son `Style` et sa
        # géométrie décident de tous ses pixels. C'est le cas le plus favorable
        # du cache — la clé ne bouge jamais, donc il touche à chaque frame.
        return (_freeze(content), _geometry(scene_w, scene_h, scale, layer))
    if content.animators:
        return None
    return (
        _freeze(content),
        _active_span(content, t),
        # Le caret BOUGE et CLIGNOTE : ses pixels dépendent de l'instant rendu,
        # donc son état y entre, exactement comme le mot actif du karaoké et
        # comme l'index d'une image animée. `_caret_state` est le MÊME appel que
        # celui du rastériseur ; une clé qui l'ignorerait servirait un curseur
        # resté en arrière, sans jamais lever. L'état est l'unité FRANCHIE et
        # non la fraction brute, parce que le caret snappe : deux instants qui
        # montrent le même curseur doivent partager la clé, sinon le cache
        # n'aiderait plus du tout pendant une frappe.
        # `_freeze` parce que l'état porte un `Transform`, dataclass MUTABLE
        # donc non hachable : c'est exactement le rôle de `_freeze`, et l'oublier
        # ne se voit pas à la relecture — ça lève à la première frame.
        _freeze(_caret_state(content, t - layer.start)) if content.caret else None,
        _geometry(scene_w, scene_h, scale, layer),
    )


class RasterCache:
    """Un cache LRU borné à la fois en entrées et en octets.

    L'ordre d'insertion sert d'ordre d'usage : chaque lecture ramène l'entrée en
    fin (`move_to_end`), chaque éviction retire la plus ancienne (`popitem(last=
    False)`). Deux bornes parce qu'aucune ne suffit seule : un plafond d'entrées
    ne voit pas qu'une seule frame pleine pèse 8,3 Mo, un plafond d'octets ne
    borne pas le nombre de références. On applique les DEUX, la plus stricte
    tranche.
    """

    def __init__(
        self,
        max_entries: int = MAX_ENTRIES,
        max_bytes: int = MAX_MEGABYTES * 1024 * 1024,
    ) -> None:
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._entries: "OrderedDict[tuple, Tuple[Raster, int]]" = OrderedDict()
        self._bytes = 0
        # Les compteurs par type de contenu : le seul moyen de prouver que le
        # cache SERT vraiment, et où il ne sert pas.
        self.calls: Dict[str, int] = {}
        self.hits: Dict[str, int] = {}

    def note_call(self, label: str) -> None:
        """Compte une demande, MÊME non cachée — le dénominateur du taux."""
        self.calls[label] = self.calls.get(label, 0) + 1

    def lookup(self, token: tuple, label: str) -> Optional[Raster]:
        """L'image d'une clé déjà vue, ou `None` ; compte un succès si trouvée."""
        entry = self._entries.get(token)
        if entry is None:
            return None
        self._entries.move_to_end(token)
        self.hits[label] = self.hits.get(label, 0) + 1
        return entry[0]

    def store(self, token: tuple, raster: Raster, label: str) -> None:
        """Retient une image fraîche ; une image plus lourde que la borne n'est
        même pas stockée — elle évincerait tout le reste pour rien."""
        nbytes = _image_bytes(raster.image)
        if nbytes > self.max_bytes:
            return
        self._entries[token] = (raster, nbytes)
        self._bytes += nbytes
        self._evict()

    def _evict(self) -> None:
        while self._bytes > self.max_bytes or len(self._entries) > self.max_entries:
            _, (_, nbytes) = self._entries.popitem(last=False)
            self._bytes -= nbytes

    def clear(self) -> None:
        self._entries.clear()
        self._bytes = 0

    def report(self) -> list:
        """`(label, appels, succès, taux)` par type — pour le rapport."""
        return [
            (label, self.calls[label], self.hits.get(label, 0),
             self.hits.get(label, 0) / self.calls[label])
            for label in sorted(self.calls)
        ]

    @property
    def nbytes(self) -> int:
        return self._bytes

    def __len__(self) -> int:
        return len(self._entries)


# Un seul cache pour le processus : c'est un rendu qui le remplit, un rendu qui
# le vide (voir `cache_checks`). L'état global est ici assumé — le compositeur
# est déjà un singleton de fait.
_CACHE = RasterCache()

# Le cache est ACTIF par défaut ; l'environnement permet de le couper pour que
# le contrôle bit-exact (§4.1) reste rejouable plus tard sans toucher au code.
_ENABLED = os.environ.get("RASTER_CACHE", "1") != "0"


def set_enabled(value: bool) -> None:
    """Active ou coupe le cache — le levier du contrôle avant/après."""
    global _ENABLED
    _ENABLED = bool(value)


def is_enabled() -> bool:
    return _ENABLED


def cache() -> RasterCache:
    """Le cache partagé, pour que les contrôles lisent taille et taux."""
    return _CACHE


def rasterize_cached(
    layer: Layer, scene_w: int, scene_h: int, t: float = 0.0, scale: float = 1.0
) -> Raster:
    """`rasterize`, précédé de sa clé : succès → image retenue, échec → calcul.

    Ne change RIEN au chemin direct : quand la clé est `None` (désactivé, vidéo,
    groupe, titre animé), on appelle `rasterize` et on rend son résultat tel
    quel. Le cache n'est qu'un raccourci, jamais une seconde vérité.
    """
    label = _classify(layer)
    _CACHE.note_call(label)
    token = _token(layer, scene_w, scene_h, t, scale) if _ENABLED else None
    if token is not None:
        cached = _CACHE.lookup(token, label)
        if cached is not None:
            return cached
    raster = rasterize(layer, scene_w, scene_h, t, scale)
    if token is not None:
        _CACHE.store(token, raster, label)
    return raster
