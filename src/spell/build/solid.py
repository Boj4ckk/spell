"""`solid` : un aplat de couleur, la base de presque toute scène sans vidéo."""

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
    """Un calque `solid` rempli de `color` (ex. `"#101018"`).

    `at` = (x, y, largeur, hauteur), chacun en POURCENTAGE de la scène (de la
    largeur pour x et largeur, de la hauteur pour y et hauteur) ; le défaut
    couvre toute la scène. `start`, `end` : secondes de scène. `z` : ordre de
    dessin, voir `stack`. `id` : étiquette libre, sans effet sur le rendu.
    """
    x, y, w, h = at
    return Layer(
        id=id, kind="solid", z=z, start=start, end=end, x=x, y=y, width=w, height=h,
        content=SolidContent(style=Style(fill=SolidFill(color))),
    )
