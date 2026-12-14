"""`clip`: a video source (or a zone of it) placed in a box."""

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
    """Return a `video` layer showing `path`, optionally a zone of it.

    Args:
        at: (x, y, width, height) of the box, percent of the SCENE.
        zone: (x, y, width, height) of the source region, percent of the SOURCE frame
            (not the scene); None reads the whole source.
        start, end: scene seconds.
        source_start: SOURCE seconds read at `start`; layer shows `source_start + (t - start)`.
        fit: 'cover' | 'contain' | 'stretch'.
        effect: pre-baked `Animation`, used as is.

    No audio: it lives in `Scene.audio`.
    """
    x, y, w, h = at
    if zone is not None and not isinstance(zone, SourceZone):
        zone = SourceZone(*zone)
    return Layer(
        id=id, kind="video", z=z, start=start, end=end, x=x, y=y, width=w, height=h,
        content=VideoContent(path=path, source_start=source_start, fit=fit, source_zone=zone),  # type: ignore[arg-type]
        animation=effect,
    )
