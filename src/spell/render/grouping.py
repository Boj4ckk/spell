"""Scene building blocks shared by checks and the group contact sheet.

A group needs, both to be MEASURED and to be SHOWN, the same two basic shapes: a
solid-colour rectangle (the most measurable shape) and the group layer wrapping
it. Kept in one place so the two users cannot diverge. It only BUILDS layers;
it measures and asserts nothing.
"""

from spell.scene import (
    Background,
    GroupContent,
    Layer,
    SolidFill,
    Style,
    TitleContent,
    Transform,
)

# Invisible text: the blocks paint only a BACKGROUND, so edges stay sharp and a centroid
# measurement mixes with no font ink.
INVISIBLE = Style(fill=SolidFill(color="#000000", opacity=0.0))


def rect(x, y, w, h, z, color, opacity=1.0, transform=None) -> Layer:
    """Return a solid-colour rectangle layer, the most measurable shape.

    Opacity goes through the layer's `Transform` (attenuation AFTER the fact), not
    the fill: a translucent background is not a half-opaque layer, and conflating
    them would let the central check miss.
    """
    return Layer(
        id=f"r{z}", kind="title", z=z, start=0.0, end=99.0,
        x=x, y=y, width=w, height=h,
        content=TitleContent(
            text="", font_id="anton", font_size=1.0, style=INVISIBLE,
            background=Background(
                style=Style(fill=SolidFill(color=color)), radius=0.0
            ),
        ),
        transform=transform or Transform(opacity=opacity),
    )


def group(children, transform=None, x=0.0, y=0.0, w=100.0, h=100.0,
           z=0, start=0.0, end=99.0) -> Layer:
    """Return a group layer holding `children`, and the box that carries its pivot."""
    return Layer(
        id="group_layer", kind="group", z=z, start=start, end=end,
        x=x, y=y, width=w, height=h,
        content=GroupContent(children=list(children)),
        transform=transform or Transform(),
    )
