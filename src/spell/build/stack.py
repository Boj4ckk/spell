"""`stack`: assign `z` from position so callers need not count."""

from dataclasses import replace

from spell.scene import Layer


def stack(*layers: Layer) -> list[Layer]:
    """Return the layers with `z` = position (0, 1, 2, ...); inputs are not mutated.

    `z == 0` means "unset" and takes its position; a non-zero `z` is kept. A
    deliberate `z = 0` on a non-first layer is inexpressible: use a negative `z`.
    """
    return [replace(c, z=i) if c.z == 0 else c for i, c in enumerate(layers)]
