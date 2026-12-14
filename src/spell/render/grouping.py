"""Briques de SCÈNE partagées par les contrôles et la planche des groupes.

Un groupe demande, pour se MESURER comme pour se MONTRER, les mêmes deux formes
de base : un rectangle de couleur unie (la forme la plus mesurable qui soit) et
le calque de groupe qui l'englobe. Les écrire deux fois — une dans `checks.py`,
une dans la planche — garantirait qu'elles divergent le jour où l'on retouche
l'une ; on les tient donc ici, en un seul point, et les deux bancs les importent.

Ce module ne mesure rien et n'affirme rien : il ne fait que CONSTRUIRE des
calques. Un banc qui juge y ajoute ses mesures ; un banc qui montre y ajoute sa
grille.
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

# Texte invisible : les briques ne peignent qu'un FOND, donc les bords restent
# nets et une mesure de barycentre ne compose avec aucune encre de police.
INVISIBLE = Style(fill=SolidFill(color="#000000", opacity=0.0))


def rect(x, y, w, h, z, color, opacity=1.0, transform=None) -> Layer:
    """Un rectangle de couleur unie — la forme la plus mesurable qui soit.

    L'opacité passe par le `Transform` du calque (une atténuation APRÈS coup),
    pas par le remplissage : un fond translucide n'est pas un calque à demi
    opaque, et confondre les deux ferait passer le contrôle central à côté.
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


def groupe(children, transform=None, x=0.0, y=0.0, w=100.0, h=100.0,
           z=0, start=0.0, end=99.0) -> Layer:
    """Un calque de groupe, ses enfants, et la boîte qui porte son pivot."""
    return Layer(
        id="groupe", kind="group", z=z, start=start, end=end,
        x=x, y=y, width=w, height=h,
        content=GroupContent(children=list(children)),
        transform=transform or Transform(),
    )
