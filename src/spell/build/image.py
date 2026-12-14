"""`image`: a still or animated image placed in a box."""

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
    """Return an `image` layer showing the file `path` (still or animated).

    Args:
        at: (x, y, width, height), percent of the scene.
        start, end: scene seconds.
        fit: 'contain' (default, keeps a cut-out sticker's corners) | 'cover' | 'stretch'.
        effect: pre-baked `Animation`, used as is.
    """
    x, y, w, h = at
    return Layer(
        id=id, kind="image", z=z, start=start, end=end, x=x, y=y, width=w, height=h,
        content=ImageContent(path=path, fit=fit),  # type: ignore[arg-type]
        animation=effect,
    )
