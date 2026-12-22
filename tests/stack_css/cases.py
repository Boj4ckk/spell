"""The stacked titles the CSS oracle freezes, one per building block, then combinations.

A case is `name -> Case`; `page.py` writes the HTML and CSS each one stands for.
"""

from dataclasses import dataclass, field
from typing import List, Optional

from spell.scene import (
    Blur,
    Border,
    BoxLayer,
    BoxShadow,
    Brightness,
    ConicGradient,
    DropShadow,
    GlyphLayer,
    HueRotate,
    ImageFill,
    Insets,
    Len,
    LinearGradient,
    Outline,
    Perspective,
    RadialGradient,
    Rotate,
    RotateX,
    RotateY,
    Saturate,
    Scale,
    Skew,
    Stop,
    TextShadow,
    TitleLine,
    Translate,
)

WIDTH, HEIGHT = 360, 200
BACKDROP = "#707880"


@dataclass
class Case:
    lines: List[TitleLine]
    size_px: float = 52.0
    # `(level, tracks as constants, css of every unit of that level)`.
    unit: Optional[tuple] = None
    # Vertical stripes behind the title instead of the flat colour.
    striped: bool = False
    # Compare the colours inside flat areas at 2/255.
    interior: bool = False
    mix: float = 0.0
    tags: list = field(default_factory=list)


def pc(value: float, em: float = 0.0) -> Len:
    return Len(em=em, pct=value)


def g(*stops) -> list:
    return [Stop(*stop) if isinstance(stop, tuple) else Stop(stop) for stop in stops]


FACE = GlyphLayer(fills=["#f4f1e8"])
INK = "#1b2030"


def line(text="Mossy Tram", layers=None, font="anton", **kwargs) -> TitleLine:
    return TitleLine(text, font, layers if layers is not None else [FACE], **kwargs)


def box_case(box: BoxLayer, **kwargs) -> Case:
    """One wide line over one box, the text faint so the box shows."""
    return Case(
        [line("brisk ivy", [GlyphLayer(fills=["#20242c"])], padding=Insets(.3, .8, .3, .8), boxes=[box])],
        interior=kwargs.pop("interior", True), **kwargs,
    )


def _ring(radius: float, color: str, dy: float = 0.0, steps: int = 12) -> list:
    import math

    return [
        TextShadow(radius * math.cos(2 * math.pi * i / steps), dy + radius * math.sin(2 * math.pi * i / steps), 0, color)
        for i in range(steps)
    ]


EXTRUDE = [TextShadow(.01 * i, .012 * i, 0, "#7a2e12") for i in range(1, 11)]
HALVES = [(pc(0), pc(0)), (pc(1), pc(0)), (pc(1), pc(.42)), (pc(0), pc(.58))]
LOWER = [(pc(0), pc(.58)), (pc(1), pc(.42)), (pc(1), pc(1)), (pc(0), pc(1))]
STRIPES = LinearGradient(g(("#e8c020", 0), ("#e8c020", .2), ("#1b2030", .2), ("#1b2030", .4)), 45, repeat=True)
CHECKER = ConicGradient(
    g(("#10121a", pc(0)), ("#10121a", pc(.25)), ("#f0f0f0", pc(.25)), ("#f0f0f0", pc(.5))), repeat=True,
)
TEETH = [
    (0, 0), (pc(1), 0), (pc(1, -.3), pc(.25)), (pc(1), pc(.5)), (pc(1, -.3), pc(.75)), (pc(1), pc(1)),
    (0, pc(1)), (.3, pc(.5)),
]

CASES: dict = {
    "lines_metrics": Case([
        line("Quiet Harbor", padding=Insets(.2, .5, .2, .5), letter_spacing=.04, boxes=[BoxLayer(["#2d4a8a"])]),
        line("of amber", font="archivo-black", size=.62, line_height=1.3, margin_top=-.15,
             padding=Insets(.1, .3, .25, .3), boxes=[BoxLayer(["#8a2d55"])]),
    ]),
    "letter_box_padding": Case([
        line("Tiny Fern", [GlyphLayer(fills=["#f4f1e8"])], letter_padding=Insets(.1, .13, .05, .13),
             letter_margin=Insets(0, -.13, 0, -.13), boxes=[BoxLayer(["#2d4a8a"])]),
        line("soft moth", letter_padding=Insets(.1, .06, 0, .06), boxes=[BoxLayer(["#35603a"])]),
    ]),
    "outline_under": Case([line(layers=[GlyphLayer(fills=["#f4f1e8"], outline=Outline(.14, INK))])], size_px=72),
    "outline_over": Case([line(layers=[GlyphLayer(fills=["#f4f1e8"], outline=Outline(.05, "#c0392b", False))])], size_px=72),
    "outline_hollow": Case([line(layers=[GlyphLayer(outline=Outline(.055, "#f4f1e8"))])], size_px=72),
    "shadow_hard_stack": Case([line(layers=[GlyphLayer(fills=["#ffd23f"], shadows=EXTRUDE[::-1])])], size_px=72),
    "shadow_blurred": Case([line(layers=[GlyphLayer(fills=["#ffffff"], shadows=[
        TextShadow(0, 0, 1.1, "#7020d0"), TextShadow(0, 0, .55, "#d02090"), TextShadow(0, 0, .07, "#ffffff"),
    ])])], size_px=64),
    "shadow_outlined": Case([line(layers=[GlyphLayer(
        fills=["#f4f1e8"], outline=Outline(.1, INK), shadows=[TextShadow(.07, .09, 0, "#c0392b")],
    )])], size_px=72),
    "text_gradient": Case([line(layers=[GlyphLayer(
        fills=[LinearGradient(g(("#fff2a8", pc(.02)), ("#f08020", pc(.38)), ("#c02040", pc(.78)), "#401060"))],
    )])], size_px=80),
    "text_gradient_hard_angle": Case([line(layers=[GlyphLayer(
        fills=[LinearGradient(g(("#e04050", 0), ("#e04050", pc(.52)), ("#20a0c0", pc(.525))), 170)],
        padding=None,
    )], letter_padding=Insets(.12, .14, .12, .14), letter_margin=Insets(-.12, -.14, -.12, -.14))], size_px=80),
    "text_gradient_layers": Case([line(layers=[GlyphLayer(fills=[
        LinearGradient(g(("#f0f0f0", 0), ("#3060c0", pc(1)))),
        ImageFill(RadialGradient(g(("#101010", 0), ("#101010", .04), ("#10101000", .06))), size=(.16, .16)),
        LinearGradient(g(("#ffffffc0", 0), ("#ffffffc0", pc(.3)), ("#ffffff00", pc(.3)))),
    ])])], size_px=84),
    "text_gradient_tiles": Case([line(layers=[GlyphLayer(fills=[
        "#e0a020",
        ImageFill(LinearGradient(g(("#10061800", 0), ("#10061800", .085), ("#100618", .085), ("#100618", .112)),
                                 repeat=True), size=(pc(1), pc(.36)), position=(0, pc(1)), repeat_x=False,
                  repeat_y=False),
    ])])], size_px=84),
    "glyph_filters": Case([line(layers=[GlyphLayer(fills=["#f4f1e8"], filters=[
        DropShadow(.05, 0, 0, "#c0392b"), DropShadow(-.05, 0, 0, "#20a0c0"), DropShadow(0, .08, .05, "#000000a0"),
    ])])], size_px=72),
    "glyph_colour_filters": Case([line(layers=[GlyphLayer(
        fills=["#d06030"], filters=[HueRotate(120), Saturate(1.6), Brightness(1.2), Blur(.015)],
    )])], size_px=72),
    "glyph_clip_transform": Case([line(layers=[
        GlyphLayer(fills=["#f4f1e8"], clip=HALVES),
        GlyphLayer(fills=["#f4f1e8"], clip=LOWER, transform=[Translate(.075, 0)], padding=Insets()),
        GlyphLayer(fills=["#e04050"], transform=[Translate(-.04, .02), Scale(1, .9)], opacity=.6, padding=Insets()),
    ])], size_px=80),
    "sublayers": Case([line(layers=[
        GlyphLayer(fills=["#ffffff"], shadows=_ring(.1, "#ffffff"), z=-2, padding=Insets(.07, .13, .07, .13),
                   offset=(-.08, 0), transform=[Translate(.05, .05)]),
        GlyphLayer(fills=["#7a2e12"], shadows=_ring(.05, "#7a2e12"), z=-1, padding=Insets(.07, .13, .07, .13),
                   offset=(-.13, 0)),
        GlyphLayer(fills=["#ffd23f"]),
    ], letter_padding=Insets(.07, .13, .07, .13), letter_margin=Insets(0, -.13, 0, -.13))], size_px=72),
    "last_word": Case([line("bright new kite", [GlyphLayer(fills=["#f4f1e8"])],
                            last_word_layers=[GlyphLayer(fills=["#ffd23f"], outline=Outline(.08, INK))])]),
    "line_group_filter": Case([
        line("Mossy Tram", [GlyphLayer(fills=["#f4f1e8"])], filters=[
            DropShadow(.07, .11, .05, "#00000080"), DropShadow(-.05, 0, 0, "#c0392b")]),
    ], size_px=72),
    "line_transform": Case([
        line("tilted", transform=[Rotate(-6), Skew(-12, 0)], padding=Insets(.1, .3, .1, .3),
             boxes=[BoxLayer(["#2d4a8a"])]),
        line("in depth", transform=[Perspective(6), RotateX(30), RotateY(-20)], padding=Insets(.1, .3, .1, .3),
             boxes=[BoxLayer(["#8a2d55"])]),
    ], size_px=58),
    "overlap_stacking": Case([
        line("MOSSY", [GlyphLayer(fills=["#ff5060"], shadows=_ring(.09, "#101018"), z=-1, padding=Insets()),
                       GlyphLayer(fills=["#ffd23f"])], padding=Insets(0, .2, 0, .2), boxes=[BoxLayer(["#2d4a8a"])]),
        line("TRAM", [GlyphLayer(fills=["#ffffff"], shadows=_ring(.11, "#20a060"), z=-1, padding=Insets()),
                      GlyphLayer(fills=["#4030a0"])], margin_top=-.55, padding=Insets(0, .4, 0, .4),
             boxes=[BoxLayer(["#c0a060"])]),
    ], size_px=72),
    "overlap_contexts": Case([
        line("MOSSY", [GlyphLayer(fills=["#ff5060"], shadows=_ring(.09, "#101018"), z=-1, padding=Insets()),
                       GlyphLayer(fills=["#ffd23f"])], filters=[DropShadow(.05, .05, 0, "#000000")]),
        line("TRAM", [GlyphLayer(fills=["#ffffff"], shadows=_ring(.11, "#20a060"), z=-1, padding=Insets()),
                      GlyphLayer(fills=["#4030a0"])], margin_top=-.55, filters=[DropShadow(.05, .05, 0, "#ffffff")],
             boxes=[BoxLayer(["#c0a060"], top=pc(.3), bottom=pc(.3))]),
    ], size_px=72),
    "box_radius": Case([
        line("brisk", padding=Insets(.3, .8, .3, .8), boxes=[BoxLayer(["#d8c8a0"], radius=(.85, .85, .85, .2))],
             layers=[GlyphLayer(fills=["#20242c"])]),
        line("pill ivy", padding=Insets(.2, .8, .2, .8), margin_top=.15, boxes=[BoxLayer(["#d8c8a0"], radius=99)],
             layers=[GlyphLayer(fills=["#20242c"])]),
    ], interior=True),
    "box_insets": box_case(BoxLayer(["#d8c8a0"], top=pc(.46), bottom=pc(.06), radius=pc(.5))),
    "box_sized": Case([line("brisk ivy", padding=Insets(.3, .8, .3, .8), boxes=[
        BoxLayer(["#d8c8a0"], top=None, height=.13, bottom=0, radius=99),
        BoxLayer(["#e04050"], left=.3, top=pc(.5, -.13), width=.26, height=.26, right=None, bottom=None, radius=pc(.5)),
        BoxLayer(["#20a060"], left=None, right=-.1, top=pc(1), bottom=None, width=.5, height=.32),
    ])], interior=True),
    "box_linear": box_case(BoxLayer([LinearGradient(g("#3060c0", "#c03080", "#f0a030"), 110)], radius=.42)),
    "box_linear_em_stops": box_case(BoxLayer([
        "#d8c8a0",
        LinearGradient(g(("#d8c8a000", .1), ("#c03030", .1), ("#c03030", .2), ("#d8c8a000", .2),
                         ("#d8c8a000", pc(1, -.2)), ("#207050", pc(1, -.2)), ("#207050", pc(1, -.1)),
                         ("#20705000", pc(1, -.1)))),
        LinearGradient(g(("#00000000", pc(.55)), ("#0000002e", pc(1)))),
    ])),
    "box_repeat_tiles": box_case(BoxLayer([
        "#d8c8a0",
        ImageFill(STRIPES, size=(pc(1), .2), position=(0, pc(0)), repeat_x=False, repeat_y=False),
        ImageFill(STRIPES, size=(pc(1), .2), position=(0, pc(1)), repeat_x=False, repeat_y=False),
    ])),
    "box_tile_position": box_case(BoxLayer([
        "#d8c8a0",
        ImageFill("#c03030", size=(.5, pc(.6)), position=(pc(.8), pc(.5)), repeat_x=False, repeat_y=False),
        ImageFill("#207050", size=(.3, .3), position=(.4, .1), repeat_x=False, repeat_y=False),
    ])),
    "box_radial": box_case(BoxLayer([
        "#d8c8a0",
        RadialGradient(g(("#20242c", 0), ("#20242c", .15), ("#20242c00", .16)), circle=True, center=(.26, .26)),
        RadialGradient(g(("#c03030", 0), ("#c03030", .15), ("#c0303000", .16)), circle=True,
                       center=(pc(1, -.26), pc(1, -.26))),
        RadialGradient(g(("#00000000", pc(.55)), ("#6e3c0a47", pc(1)))),
    ])),
    "box_radial_fade": box_case(BoxLayer([
        RadialGradient(g(("#203060", 0), ("#203060c0", pc(.45)), ("#20306000", pc(.72)))),
    ], top=-.15, bottom=-.15, left=-.9, right=-.9)),
    "box_radial_ellipse": box_case(BoxLayer([
        "#d8c8a0",
        RadialGradient(g(("#20608000", pc(.6)), ("#206080", pc(.6)), ("#206080", pc(1))), size=(pc(.45), pc(.7)),
                       center=(pc(.3), pc(.4))),
        RadialGradient(g(("#c03030", 0), ("#c03030", .08), ("#c0303000", .08), ("#c0303000", .2)), circle=True,
                       center=(pc(.8), pc(.5)), repeat=True),
    ])),
    "box_conic": box_case(BoxLayer([
        "#3060c0",
        ImageFill(CHECKER, size=(.3, .3), position=(0, pc(0)), repeat_y=False),
        ImageFill(CHECKER, size=(.3, .3), position=(0, pc(1)), repeat_y=False),
    ])),
    "box_conic_sweep": box_case(BoxLayer([ConicGradient(g("#3060c0", "#c03080", "#f0a030", "#3060c0"), angle=30)])),
    "box_borders": Case([
        line("frame", padding=Insets(.26, .55, .26, .55), boxes=[BoxLayer(border=Border(.1, "#f4f1e8"), radius=.28)]),
        line("sides ivy", padding=Insets(.26, .9, .26, .9), margin_top=.18, boxes=[BoxLayer(
            ["#d8c8a0c0"], border=(Border(.12, "#c03030"), Border(.5, "#00000000"), Border(.12, "#207050"),
                                   Border(.5, "#203060")))]),
    ], interior=True),
    "box_dashed": box_case(BoxLayer(["#d8c8a0"], radius=.3, children=[
        BoxLayer(top=.1, right=.1, bottom=.1, left=.1, border=Border(.05, "#7a2e12", True), radius=.22, z=0),
    ])),
    "box_shadows": box_case(BoxLayer(["#d8c8a0"], radius=.2, shadows=[
        BoxShadow(0, .09, .14, 0, "#00000066"), BoxShadow(.17, .17, 0, 0, "#207050"),
        BoxShadow(0, 0, 0, .18, "#d8c8a0", True), BoxShadow(0, 0, 0, .09, "#c03030", True),
    ])),
    "box_shadow_glow": box_case(BoxLayer(["#20242cc0"], radius=.1, shadows=[
        BoxShadow(0, -.1, .3, -.1, "#20e0ff"), BoxShadow(0, .1, .3, -.1, "#ff30a0"),
        BoxShadow(0, 0, .4, 0, "#000000a0", True),
    ])),
    "box_clip": box_case(BoxLayer(["#d8c8a0", LinearGradient(g(("#ffffff60", 0), ("#ffffff00", pc(.4))))], clip=TEETH)),
    "box_mask": box_case(BoxLayer(["#d8c8a0"], radius=.2, mask=[
        RadialGradient(g(("#0000", pc(.98)), ("#000", pc(1))), circle=True, size=(.22, .22), center=(0, pc(.5))),
        RadialGradient(g(("#0000", pc(.98)), ("#000", pc(1))), circle=True, size=(.22, .22), center=(pc(1), pc(.5))),
        LinearGradient(g(("#0000", 0), ("#000", .45), ("#000", pc(1, -.45)), ("#0000", pc(1))), 90),
    ])),
    "box_transform_opacity": box_case(BoxLayer(["#d8c8a0"], transform=[Skew(-12, 0), Rotate(-3)], opacity=.55)),
    "box_blur": box_case(BoxLayer(["#d8c8a0"], radius=99, filters=[Blur(.1)],
                                  shadows=[BoxShadow(0, 0, .7, 0, "#c0308099")]), interior=False),
    "box_wrapper": box_case(BoxLayer(filters=[DropShadow(.06, .1, .05, "#000000b0")], children=[
        BoxLayer(["#d8c8a0"], clip=TEETH, z=0),
        BoxLayer(["#c03030"], left=-.13, right=None, top=pc(.5, -.11), bottom=None, width=.22, height=.22,
                 transform=[Rotate(45)], z=0),
    ])),
    "box_backdrop": box_case(
        BoxLayer(["#ffffff30"], radius=.45, backdrop_blur=.2), striped=True, interior=False,
    ),
    "unit_letter": Case(
        [line("Mossy Tram", [GlyphLayer(fills=["#f4f1e8"], shadows=[TextShadow(.05, .06, 0, INK)])])], size_px=64,
        unit=("letter", {"rotation": 14, "scale_y": 1.2, "dy": 6, "blur": 1.0},
              "transform:translate(0px,6px) scale(1,1.2) rotate(14deg);filter:blur(1px)"),
    ),
    "unit_word": Case(
        [line("Mossy Tram", padding=Insets(.1, .3, .1, .3), boxes=[BoxLayer(["#2d4a8a"])])], size_px=64,
        unit=("word", {"skew_x": -14, "scale_x": .8, "shadow_x": 5, "shadow_y": 5, "shadow_opacity": 1,
                       "clip_circle": .42},
              "transform:scale(.8,1) skew(-14deg,0deg);filter:drop-shadow(5px 5px 0 #000);clip-path:circle(42%)"),
    ),
    "unit_line": Case(
        [line("Mossy", padding=Insets(.1, .3, .1, .3), boxes=[BoxLayer(["#2d4a8a"])]),
         line("Tram", padding=Insets(.1, .3, .1, .3), boxes=[BoxLayer(["#8a2d55"])])], size_px=56,
        unit=("line", {"rotation": 8, "dx": 12, "opacity": .7},
              "transform:translate(12px,0) rotate(8deg);opacity:.7"),
    ),
    # Three animators on the same letters: ONE transform, ONE filter, composed per property as CSS would be.
    "unit_composed": Case(
        [line("Mossy Tram", [GlyphLayer(fills=["#f4f1e8"])])], size_px=64,
        unit=("letter", [
            {"rotation": 14, "scale_x": 1.3, "dx": 7, "opacity": .8, "hue_rotate": 90,
             "shadow_x": 6, "shadow_y": 6, "shadow_opacity": .4},
            {"rotation": 10, "scale_x": .8, "dy": 6, "brightness": .9, "skew_x": -8,
             "shadow_x": -7, "shadow_y": 5, "shadow_opacity": 1},
            {"skew_x": -6, "scale_y": 1.2, "opacity": .9, "blur": .6, "brightness": .9},
        ], "transform:translate(7px,6px) scale(1.04,1.2) rotate(24deg) skew(-14deg,0deg);opacity:.72;"
           "filter:blur(.6px) hue-rotate(90deg) brightness(.81) drop-shadow(-7px 5px 0 #000)"),
    ),
    # A mask's edge must not leave the antialiased rim of a turned box behind.
    "box_mask_turned": box_case(BoxLayer(
        ["#101018"], transform=[Rotate(-1.4)], mask=[LinearGradient(g(("#0000", 0), ("#000", pc(.02))))],
    )),
    # An animated line is an element INSIDE the transformed line: its box and clip move with it.
    "unit_line_moved": Case(
        [line("Mossy Tram", padding=Insets(.1, .3, .1, .3), boxes=[BoxLayer(["#2d4a8a"])],
              transform=[Translate(1.0, .35), Rotate(-6)])], size_px=56,
        unit=("line", {"clip_x1": .55, "clip_x2": .55, "rotation": 9},
              "transform:rotate(9deg);clip-path:polygon(0 0,55% 0,55% 100%,0 100%)"),
    ),
    # CSS order: translate, scale, rotate, skew, then the 3D tilt, all under one perspective.
    "unit_order": Case(
        [line("Mossy", [GlyphLayer(fills=["#f4f1e8"])])], size_px=88,
        unit=("letter", {"perspective": 160, "dx": 14, "dy": -9, "scale_x": 1.35, "scale_y": .8, "rotation": 24,
                         "skew_x": -18, "rotate_x": 34, "rotate_y": 40},
              "transform:perspective(160px) translate(14px,-9px) scale(1.35,.8) rotate(24deg) "
              "skew(-18deg,0deg) rotateX(34deg) rotateY(40deg)"),
    ),
    "color_mix": Case([line(
        layers=[GlyphLayer(fills=[LinearGradient(g("#ffffff", "#e04050"))], filters=[DropShadow(.06, .06, 0, "#e04050")])],
        alt_layers=[GlyphLayer(fills=[LinearGradient(g("#ffffff", "#2080e0"))], filters=[DropShadow(.06, .06, 0, "#2080e0")])],
    )], size_px=72, mix=.4, interior=True),
    "combo_sticker": Case([
        line("Sunny", [
            GlyphLayer(fills=["#ffffff"], shadows=_ring(.1, "#ffffff"), z=-2, padding=Insets(.07, .13, .07, .13),
                       offset=(-.13, 0), transform=[Translate(.05, .05)]),
            GlyphLayer(fills=["#5a2010"], shadows=[TextShadow(.01 * i, .01 * i, 0, "#5a2010") for i in (7, 5, 3, 1)],
                       z=-1, padding=Insets(.07, .13, .07, .13), offset=(-.13, 0)),
            GlyphLayer(fills=[LinearGradient(g(("#fff2c0", pc(.1)), ("#f0a020", pc(.42)), ("#d04010", pc(.92))))]),
        ], letter_padding=Insets(.07, .13, .07, .13), letter_margin=Insets(0, -.13, 0, -.13),
            filters=[DropShadow(.07, .11, .05, "#00000080")], padding=Insets(.3, .9, .3, .9),
            boxes=[BoxLayer(["#2d4a8a"], radius=.4, shadows=[BoxShadow(.17, .17, 0, 0, "#207050")])]),
        line("meadow", [GlyphLayer(fills=["#f4f1e8"], outline=Outline(.14, INK))], font="archivo-black", size=.6,
             margin_top=.18, padding=Insets(.28, .9, .28, .9), boxes=[BoxLayer(["#c03080"], radius=99)]),
    ], size_px=60),
    "combo_banner": Case([
        line("NIGHT", [GlyphLayer(fills=["#ffffff"], shadows=[
            TextShadow(0, 0, .55, "#20a0ff"), TextShadow(0, 0, .22, "#20a0ff")])],
             padding=Insets(.3, .6, .3, .6), boxes=[BoxLayer(["#10142080"], transform=[Skew(-12, 0)])]),
        line("market", [GlyphLayer(outline=Outline(.055, "#ff60c0"), filters=[DropShadow(0, 0, .09, "#ff60c0")])],
             padding=Insets(.3, .6, .3, .6), letter_spacing=.08,
             boxes=[BoxLayer(["#10142080"], transform=[Skew(-12, 0)])]),
        line("open late", [GlyphLayer(fills=["#ffd23f"])], size=.5, padding=Insets(.26, 1.2, .26, 1.2),
             boxes=[BoxLayer([LinearGradient(g("#203060", "#602050"), 90)],
                             border=(Border(.05, "#20e0ff"), None, Border(.05, "#ff30a0"), None))]),
    ], size_px=56),
}
