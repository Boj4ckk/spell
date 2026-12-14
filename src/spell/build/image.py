"""`image` : une image fixe ou animée posée dans une boîte."""

from spell.scene import Animation, ImageContent, Layer


def image(
    path: str,
    *,
    at: tuple[float, float, float, float],
    end: float,
    start: float = 0.0,
    z: int = 0,
    fit: str = "contain",
    effect: Animation | None = None,
    id: str = "image",
) -> Layer:
    """Un calque `image` montrant le fichier `path`.

    `at` = (x, y, largeur, hauteur), chacun en POURCENTAGE de la scène (largeur
    pour x et largeur, hauteur pour y et hauteur). `start`, `end` : secondes de
    scène. `fit` : `'contain'` (défaut du cœur pour une image : un autocollant
    détouré ne doit pas perdre un coin), `'cover'` ou `'stretch'`. `effect` : une
    `Animation` déjà cuite (voir `effect.py`), posée telle quelle.
    """
    x, y, w, h = at
    return Layer(
        id=id, kind="image", z=z, start=start, end=end, x=x, y=y, width=w, height=h,
        content=ImageContent(path=path, fit=fit),  # type: ignore[arg-type]
        animation=effect,
    )
