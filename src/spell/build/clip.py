"""`clip` : une source vidéo (ou une zone d'elle) posée dans une boîte."""

from spell.scene import Animation, Layer, SourceZone, VideoContent


def clip(
    path: str,
    *,
    at: tuple[float, float, float, float],
    start: float,
    end: float,
    source_start: float = 0.0,
    zone: tuple[float, float, float, float] | SourceZone | None = None,
    z: int = 0,
    fit: str = "cover",
    effect: Animation | None = None,
    id: str = "video",
) -> Layer:
    """Un calque `video` montrant `path`.

    `at` = (x, y, largeur, hauteur) de la boîte sur la SCÈNE, chacun en
    POURCENTAGE de la scène. `zone` = (x, y, largeur, hauteur) de la région de la
    SOURCE regardée, chacun en POURCENTAGE de l'image source (et non de la scène :
    c'est l'autre repère) ; `None` lit la source entière. `start`, `end` :
    secondes de scène. `source_start` : secondes de la SOURCE lues à l'instant
    `start` (le calque montre `source_start + (t - start)`). `fit` : `'cover'`
    (défaut du cœur pour une vidéo), `'contain'` ou `'stretch'`. `effect` : une
    `Animation` déjà cuite, posée telle quelle. Pas d'audio : il vit dans
    `Scene.audio`.
    """
    x, y, w, h = at
    if zone is not None and not isinstance(zone, SourceZone):
        zone = SourceZone(*zone)
    return Layer(
        id=id, kind="video", z=z, start=start, end=end, x=x, y=y, width=w, height=h,
        content=VideoContent(path=path, source_start=source_start, fit=fit, source_zone=zone),  # type: ignore[arg-type]
        animation=effect,
    )
