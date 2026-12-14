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
CHROMA_FLOOR = 1.0 / 255.0

# `main(half4)` receives a PREMULTIPLIED colour (measured: pure red at alpha 0.5 arrives as `r = 0.5`,
# not 1.0). Hence unpremultiply on entry and re-premultiply on exit: measuring chroma on premultiplied
# colour would pull translucent pixels toward neutral and eat anti-aliased edges.
SKSL = """
uniform float4 key_color;  // (u, v, ‖chroma‖, unused)
uniform float tolerance;   // fraction of ‖chroma‖: below it, the pixel is background
uniform float softness;    // width of the ramp beyond `tolerance`
uniform float despill;     // share of the dominant cast removed from kept pixels

half4 main(half4 in_color) {
    float a = float(in_color.a);
    if (a <= 0.0) {
        return in_color;
    }
    float3 rgb = float3(in_color.rgb) / a;
    float2 chroma = float2(
        dot(rgb, float3(%(u)r, %(u2)r, %(u3)r)),
        dot(rgb, float3(%(v)r, %(v2)r, %(v3)r))
    );
    // Divided by the norm of the key: THIS denominator makes the setting
    // independent of the key's saturation.
    float distance = length(chroma - key_color.xy) / key_color.z;
    float coverage = clamp(
        (distance - tolerance) / max(softness, 1e-6), 0.0, 1.0
    );
    // The residual cast is the projection of the pixel's chroma onto that
    // of the key. Clamped at 0: a chroma OPPOSITE to the key (magenta under a
    // green key) has nothing to do with it, and strengthening it would be absurd.
    float2 direction = key_color.xy / key_color.z;
    float part = max(dot(chroma, direction), 0.0) * despill;
    float du = -part * direction.x;
    float dv = -part * direction.y;
    // The inverse of BT.601 at CONSTANT luminance: only the chrominance delta
    // is applied, so the smoke is de-greened without changing lightness.
    rgb = clamp(
        rgb + float3(1.402 * dv, -0.344136 * du - 0.714136 * dv, 1.772 * du),
        0.0, 1.0
    );
    float out_alpha = a * coverage;
    return half4(half3(rgb * out_alpha), half(out_alpha));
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


def distance_relative(color: str, key_color: str) -> float:
    """Return the normalized distance of `color` to the key `key_color`.

    0 on the key itself and exactly 1.0 on ANY neutral pixel, whatever the key's
    saturation. The shader is the per-pixel translation of this formula.
    """
    cu, cv = chroma(key_color)
    pu, pv = chroma(color)
    return ((pu - cu) ** 2 + (pv - cv) ** 2) ** 0.5 / (cu * cu + cv * cv) ** 0.5


@lru_cache(maxsize=1)
def _runtime_effect() -> skia.RuntimeEffect:
    """Return the compiled shader, once per process (recompiling SkSL per frame would cost more than filtering)."""
    return skia.RuntimeEffect.MakeForColorFilter(skia.String(SKSL))


@lru_cache(maxsize=32)
def _cached_filter(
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
    norm = (cu * cu + cv * cv) ** 0.5
    if norm < CHROMA_FLOOR:
        raise ValueError(
            f"NEUTRAL key color ({color!r}): its chroma is zero, so "
            "the key-to-neutral distance used as the denominator of the relative thresholds "
            "does not exist. Choose a saturated color."
        )
    # TIGHT packing, checked by measurement: a `float4` followed by three `float` is 28 bytes, so no
    # alignment padding slips in. The 4th float of `key_color` completes the `float4` and is unread.
    uniforms = struct.pack(
        "<7f", cu, cv, norm, 0.0, tolerance, softness, despill
    )
    # `copy=True` is REQUIRED and its absence does not raise: `skia.Data(buf)` BORROWS the buffer (binding
    # default). The local `bytes` would be freed on return while the cached filter survives, and the shader
    # would read dead memory. Measured before the fix: ALL uniforms read zero, coverage fell to zero and the
    # key silently erased the whole image.
    return _runtime_effect().makeColorFilter(skia.Data(uniforms, copy=True))


def color_filter(key: ColorKey) -> skia.ColorFilter:
    """Return the Skia filter of a `ColorKey`; the module's only entry point."""
    return _cached_filter(key.color, key.tolerance, key.softness, key.despill)
