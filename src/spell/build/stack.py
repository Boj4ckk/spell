"""`stack` : poser les `z` par position, pour ne pas les compter à la main."""

from dataclasses import replace

from spell.scene import Layer


def stack(*layers: Layer) -> list[Layer]:
    """Les mêmes calques, `z` croissant selon la position (0, 1, 2, ...).

    Règle des `z` explicites : `Layer.z` est un entier sans valeur « absent »,
    donc `z == 0` y est lu comme « non posé » et reçoit sa position ; tout `z`
    non nul est respecté tel quel. Le seul cas inexprimable est un `z = 0` voulu
    sur un calque qui n'est pas le premier : on prend alors un `z` négatif.

    Les calques reçus ne sont pas modifiés (copies superficielles) : le sucre ne
    doit pas changer un objet que l'utilisateur tient déjà.
    """
    return [replace(c, z=i) if c.z == 0 else c for i, c in enumerate(layers)]
