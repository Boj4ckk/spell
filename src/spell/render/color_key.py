"""Incrustation par couleur — le fond vert, et la correction d'un défaut mesuré.

    cd backend && PYTHONPATH=src uv run python -m spell.render.primitive_checks

Le filtre vit dans un `skia.RuntimeEffect` (SkSL), compilé une fois pour le
processus : c'est un shader par pixel, donc rien ne descend en Python et aucune
dépendance nouvelle n'entre dans le projet.

CE QU'ON NE REPRODUIT PAS. `vf_chromakey` d'ffmpeg mesure la distance d'un pixel
à la clef dans le plan de CHROMINANCE, et compare ce nombre à un rayon ABSOLU.
Le piège est géométrique, et il ne saute aux yeux qu'une fois posé : tout pixel
NEUTRE — un gris, un blanc, de la fumée, un reflet — est au CENTRE de ce plan.
Sa distance à la clef vaut donc, exactement, la SATURATION DE LA CLEF.

Conséquence : le même réglage ne veut pas dire la même chose d'une clef à
l'autre. Sous une clef vert moyen (`0x00A000`, chroma de norme 0,33) la fumée
d'une explosion meurt vers 0,15–0,18 de tolérance ; sous une clef vert saturé
(`0x00FF00`, norme 0,53) la même fumée tient jusqu'à 0,22. Le pipeline de
production a donc dû régler ses deux constantes à l'œil, sur ses assets réels,
et elles ne se transportent nulle part ailleurs.

LA CORRECTION tient en un dénominateur. On divise la distance par la norme de la
chroma de la clef :

    distance_normalisée = ‖chroma(pixel) − chroma(clef)‖ / ‖chroma(clef)‖

Un pixel neutre est alors à la distance 1,0 de TOUTE clef, saturée ou non — la
norme de la clef figure au numérateur comme au dénominateur et s'annule. Les
seuils cessent d'être des longueurs pour devenir des fractions du chemin
clef → neutre, et le même nombre se comporte pareil sur les deux plateaux. C'est
exactement ce que `check_cle_saturee_ou_non` éprouve.

LE despill. ffmpeg ne sait traiter que deux plateaux (`vf_despill` n'accepte que
`green` et `blue`), parce qu'il code la dominante en dur. Nous travaillons dans
le plan de chrominance, où la dominante est une DIRECTION : la part à retirer est
la projection de la chroma du pixel sur celle de la clef. Le despill devient donc
générique pour n'importe quelle teinte de clef, et il se fait à LUMINANCE
CONSTANTE — on ne touche qu'à la chrominance, donc une fumée dévertie ne
s'assombrit pas.
"""

import struct
from functools import lru_cache

import skia

from spell.scene import ColorKey

# La matrice de chrominance de BT.601, celle dans laquelle ffmpeg lui-même mesure
# sa clef. Les deux lignes partagent la propriété qui fait tout fonctionner : leur
# somme est NULLE, donc un pixel gris (R = V = B) rend (0, 0) — le neutre est
# l'origine du plan, et c'est de cette origine que la norme de la clef se mesure.
U_601 = (-0.168736, -0.331264, 0.500000)
V_601 = (0.500000, -0.418688, -0.081312)

# Sous laquelle une clef est tenue pour NEUTRE. 1/255 : une clef dont la chroma
# ne dépasse pas le quantum d'un canal 8 bits n'a pas de direction mesurable, et
# diviser par sa norme rendrait des seuils absurdes.
CHROMA_PLANCHER = 1.0 / 255.0

# `main(half4)` reçoit une couleur PRÉMULTIPLIÉE — mesuré : un rouge pur à
# alpha 0,5 arrive en `r = 0,5` et non `r = 1,0`. On dé-prémultiplie donc à
# l'entrée et on re-prémultiplie à la sortie ; mesurer la chroma sur du
# prémultiplié rapprocherait tout pixel translucide du neutre, et un bord
# anti-aliasé se ferait manger.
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
    """``#RRGGBB`` → trois flottants dans [0, 1]. Tolère la forme courte ``#RGB``."""
    digits = color.lstrip("#")
    if len(digits) == 3:
        digits = "".join(c * 2 for c in digits)
    return tuple(int(digits[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def chroma(color: str) -> tuple[float, float]:
    """La chroma (u, v) d'une couleur, dans le plan où le neutre est l'origine.

    Exposée plutôt que privée : c'est la grandeur que les contrôles doivent
    pouvoir calculer eux-mêmes pour prédire l'alpha attendu, et la recopier dans
    la suite de contrôles serait la deuxième chance de se tromper.
    """
    rgb = _rgb01(color)
    return (
        sum(k * c for k, c in zip(U_601, rgb)),
        sum(k * c for k, c in zip(V_601, rgb)),
    )


def distance_relative(color: str, cle: str) -> float:
    """La distance normalisée d'une couleur à une clef — l'oracle du modèle.

    Vaut 0 sur la clef elle-même et exactement 1,0 sur TOUT pixel neutre, quelle
    que soit la saturation de la clef. C'est la seule formule du module, et le
    shader n'en est que la traduction par pixel.
    """
    cu, cv = chroma(cle)
    pu, pv = chroma(color)
    return ((pu - cu) ** 2 + (pv - cv) ** 2) ** 0.5 / (cu * cu + cv * cv) ** 0.5


@lru_cache(maxsize=1)
def _effet() -> skia.RuntimeEffect:
    """Le shader compilé, UNE fois pour le processus.

    Recompiler du SkSL à chaque frame coûterait plus que le filtrage lui-même.
    """
    return skia.RuntimeEffect.MakeForColorFilter(skia.String(SKSL))


@lru_cache(maxsize=32)
def _filtre(
    color: str, tolerance: float, softness: float, despill: float
) -> skia.ColorFilter:
    """Le `ColorFilter` d'une incrustation, mémoïsé sur ses quatre réglages.

    Un montage réel n'incruste qu'une poignée de clefs distinctes, mais il les
    redemande à CHAQUE frame de chaque calque : sans mémoïsation on empaquetterait
    les mêmes uniformes trente fois par seconde. La clé est le quadruplet, donc
    deux calques qui partagent la clef partagent le filtre.
    """
    cu, cv = chroma(color)
    norme = (cu * cu + cv * cv) ** 0.5
    if norme < CHROMA_PLANCHER:
        raise ValueError(
            f"clef d'incrustation NEUTRE ({color!r}) : sa chroma est nulle, donc "
            "la distance clef-neutre qui sert de dénominateur aux seuils relatifs "
            "n'existe pas. Choisir une couleur saturée."
        )
    # Empaquetage SERRÉ, vérifié par mesure : le bloc d'un `float4` suivi de
    # trois `float` fait 28 octets, donc aucun bourrage d'alignement ne s'y
    # glisse. Le quatrième flottant de `cle` complète le `float4` et n'est pas lu.
    uniformes = struct.pack(
        "<7f", cu, cv, norme, 0.0, tolerance, softness, despill
    )
    # `copy=True` est OBLIGATOIRE, et son absence ne lève pas : `skia.Data(buf)`
    # EMPRUNTE le tampon sans le copier (défaut du binding, vérifié dans sa
    # signature). Le `bytes` local serait donc libéré à la sortie de la fonction
    # alors que le filtre, lui, survit dans le cache — et le shader lirait de la
    # mémoire morte. Mesuré avant correction : TOUS les uniformes rendaient zéro,
    # donc toute couverture tombait à zéro et l'incrustation effaçait l'image
    # entière, sans un mot.
    return _effet().makeColorFilter(skia.Data(uniformes, copy=True))


def color_filter(key: ColorKey) -> skia.ColorFilter:
    """Le filtre Skia d'un `ColorKey` du modèle — la seule porte du module."""
    return _filtre(key.color, key.tolerance, key.softness, key.despill)
