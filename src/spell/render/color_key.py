"""Colour keying (green screen), correcting a measured defect.

The filter is a per-pixel `skia.RuntimeEffect` (SkSL), compiled once per process.

ffmpeg's `chromakey` compares the pixel-to-key distance, in the CHROMINANCE plane,
to an ABSOLUTE radius. Every NEUTRAL pixel (grey, white, smoke) sits at the plane's
centre, so its distance to the key is exactly the KEY'S SATURATION: under a medium
green key (`0x00A000`, chroma norm 0.33) explosion smoke dies around tolerance
0.15-0.18; under a saturated green (`0x00FF00`, norm 0.53) it survives to 0.22.

THE FIX: divide the distance by the key's chroma norm,

    normalized_distance = |chroma(pixel) - chroma(key)| / |chroma(key)|

so a neutral pixel is at distance 1.0 from ANY key and thresholds are fractions of
the key-to-neutral path.

DESPILL: ffmpeg's handles only `green` and `blue`. Here the cast is a DIRECTION in
the chrominance plane: remove the projection of the pixel's chroma onto the key's,
for any key hue, at CONSTANT LUMINANCE (smoke does not darken).
"""

import struct
from functools import lru_cache

import skia

from spell.scene import ColorKey

# BT.601 chrominance matrix, the one ffmpeg itself measures its key in. Each row sums to ZERO, so a
# grey pixel (R = G = B) gives (0, 0): neutral is the plane's origin, from which the key's norm is measured.
U_601 = (-0.168736, -0.331264, 0.500000)
V_601 = (0.500000, -0.418688, -0.081312)

# Below this a key counts as NEUTRAL: 1/255, the quantum of an 8-bit channel; a key with less chroma
# has no measurable direction and dividing by its norm gives absurd thresholds.
CHROMA_PLANCHER = 1.0 / 255.0

# `main(half4)` receives a PREMULTIPLIED colour (measured: pure red at alpha 0.5 arrives as `r = 0.5`,
# not 1.0). Hence unpremultiply on entry and re-premultiply on exit: measuring chroma on premultiplied
# colour would pull translucent pixels toward neutral and eat anti-aliased edges.
SKSL = """
uniform float4 cle;        // (u, v, ‖chroma‖, inutilisé)
uniform float tolerance;   // fraction de ‖chroma‖ : en-dessous, c'est le fond
uniform float softness;    // largeur de la rampe au-delà de `tolerance`
uniform float despill;     // part de la dominante retirée aux pixels gardés

half4 main(half4 entree) {
    float a = float(entree.a);
    if (a <= 0.0) {
        return entree;
    }
    float3 rgb = float3(entree.rgb) / a;
    float2 chroma = float2(
        dot(rgb, float3(%(u)r, %(u2)r, %(u3)r)),
        dot(rgb, float3(%(v)r, %(v2)r, %(v3)r))
    );
    // Divisée par la norme de la clef : c'est CE dénominateur qui rend le
    // réglage indépendant de la saturation de la clef.
    float distance = length(chroma - cle.xy) / cle.z;
    float couverture = clamp(
        (distance - tolerance) / max(softness, 1e-6), 0.0, 1.0
    );
    // La dominante résiduelle est la projection de la chroma du pixel sur celle
    // de la clef. Bornée à 0 : une chroma OPPOSÉE à la clef (du magenta sous une
    // clef verte) n'a rien à voir avec elle, et la renforcer serait absurde.
    float2 direction = cle.xy / cle.z;
    float part = max(dot(chroma, direction), 0.0) * despill;
    float du = -part * direction.x;
    float dv = -part * direction.y;
    // L'inverse de BT.601 à luminance CONSTANTE : on ne rend que le delta de
    // chrominance, donc la fumée se dévertit sans changer de clarté.
    rgb = clamp(
        rgb + float3(1.402 * dv, -0.344136 * du - 0.714136 * dv, 1.772 * du),
        0.0, 1.0
    );
    float sortie = a * couverture;
    return half4(half3(rgb * sortie), half(sortie));
}
""" % {
    "u": U_601[0], "u2": U_601[1], "u3": U_601[2],
    "v": V_601[0], "v2": V_601[1], "v3": V_601[2],
}


def _rgb01(color: str) -> tuple[float, float, float]:
    """Return `#RRGGBB` (or short `#RGB`) as three floats in [0, 1]."""
    digits = color.lstrip("#")
    if len(digits) == 3:
        digits = "".join(c * 2 for c in digits)
    return tuple(int(digits[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def chroma(color: str) -> tuple[float, float]:
    """Return the (u, v) chroma of a colour, in the plane where neutral is the origin.

    Public so checks can predict the expected alpha without copying the formula.
    """
    rgb = _rgb01(color)
    return (
        sum(k * c for k, c in zip(U_601, rgb)),
        sum(k * c for k, c in zip(V_601, rgb)),
    )


def distance_relative(color: str, cle: str) -> float:
    """Return the normalized distance of `color` to the key `cle`.

    0 on the key itself and exactly 1.0 on ANY neutral pixel, whatever the key's
    saturation. The shader is the per-pixel translation of this formula.
    """
    cu, cv = chroma(cle)
    pu, pv = chroma(color)
    return ((pu - cu) ** 2 + (pv - cv) ** 2) ** 0.5 / (cu * cu + cv * cv) ** 0.5


@lru_cache(maxsize=1)
def _effet() -> skia.RuntimeEffect:
    """Return the compiled shader, once per process (recompiling SkSL per frame would cost more than filtering)."""
    return skia.RuntimeEffect.MakeForColorFilter(skia.String(SKSL))


@lru_cache(maxsize=32)
def _filtre(
    color: str, tolerance: float, softness: float, despill: float
) -> skia.ColorFilter:
    """Return the `ColorFilter` for one key, memoised on its four settings.

    A real edit uses few distinct keys but asks for them every frame of every layer;
    two layers sharing a key share the filter.

    Raises:
        ValueError: neutral key (chroma norm under 1/255): the key-to-neutral
            distance used as denominator does not exist.
    """
    cu, cv = chroma(color)
    norme = (cu * cu + cv * cv) ** 0.5
    if norme < CHROMA_PLANCHER:
        raise ValueError(
            f"clef d'incrustation NEUTRE ({color!r}) : sa chroma est nulle, donc "
            "la distance clef-neutre qui sert de dénominateur aux seuils relatifs "
            "n'existe pas. Choisir une couleur saturée."
        )
    # TIGHT packing, checked by measurement: a `float4` followed by three `float` is 28 bytes, so no
    # alignment padding slips in. The 4th float of `cle` completes the `float4` and is unread.
    uniformes = struct.pack(
        "<7f", cu, cv, norme, 0.0, tolerance, softness, despill
    )
    # `copy=True` is REQUIRED and its absence does not raise: `skia.Data(buf)` BORROWS the buffer (binding
    # default). The local `bytes` would be freed on return while the cached filter survives, and the shader
    # would read dead memory. Measured before the fix: ALL uniforms read zero, coverage fell to zero and the
    # key silently erased the whole image.
    return _effet().makeColorFilter(skia.Data(uniformes, copy=True))


def color_filter(key: ColorKey) -> skia.ColorFilter:
    """Return the Skia filter of a `ColorKey`; the module's only entry point."""
    return _filtre(key.color, key.tolerance, key.softness, key.despill)
