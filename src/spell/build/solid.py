"""`solid`: a flat colour fill, the base of most video-less scenes."""

from spell.scene import Layer, SolidContent, SolidFill, Style


def solid(
    color: str,
    *,
    end: float,
    at: tuple[float, float, float, float] = (0.0, 0.0, 100.0, 100.0),
    start: float = 0.0,
    z: int = 0,
    id: str = "solid",
) -> Layer:
    """Return a `solid` layer filled with `color` (e.g. `"#101018"`).

    Args:
        at: (x, y, width, height), percent of the scene; default covers it all.
        start, end: scene seconds.
        z: draw order (see `stack`).
        id: free label, no effect on rendering.
    """
    x, y, w, h = at
    return Layer(
        id=id, kind="solid", z=z, start=start, end=end, x=x, y=y, width=w, height=h,
        content=SolidContent(style=Style(fill=SolidFill(color))),
    )
