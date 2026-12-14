"""Ce qu'un calque MONTRE : titre, vidéo, image, groupe, aplat — et l'incrustation.

`Word` vit ici (et est ré-exporté par `scene.scene`) : `TitleContent` en a
besoin dès sa définition, alors que `scene.scene` dépend de `layer`, qui dépend
de ce module — le définir dans `scene.scene` créerait un cycle d'imports.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Literal, Optional, Union

from .style import Background, Caret, Style

if TYPE_CHECKING:
    from .anim import TextAnimator
    from .layer import Layer


# Copie locale du type `WordBreak` de HiLite (`text_engine.model`) : le cœur
# ne dépend pas du moteur de texte de HiLite, et les deux `Literal` sont
# identiques (leur `str` l'est, ce que le signal d'identité vérifie).
WordBreak = Literal['normal', 'break_word']

# Césure à l'intérieur d'un mot, aux valeurs CSS `word-break`. Un `Literal`
# plutôt qu'un booléen : les écritures sans séparateurs (CJK) réclament
# `break_all` / `keep_all`, qu'un oui-non ne saurait pas exprimer.
#   'normal'     — un mot ne se coupe jamais, il déborde entier
#   'break_word' — on le scinde au caractère, en dernier recours


@dataclass
class Word:
    text:str
    start: float
    end: float


@dataclass
class SolidContent:
    """Un APLAT dans la boîte du calque — et tout ce qu'un `Style` sait en faire.

    On ne pouvait pas tracer un rectangle de couleur : il fallait un calque de
    texte vide, au remplissage d'opacité nulle, et un `Background` — un
    contournement qui tenait la place d'une fonctionnalité, et qu'on retrouve
    tel quel dans `main.backdrop` et `main.cadre`.

    Le contenu porte un `Style` et NON une couleur. C'est le même arbitrage que
    `Background` : un `Style` donne d'un coup le remplissage uni ou DÉGRADÉ
    (linéaire et radial), les contours multiples, les ombres portées multiples
    et les halos interne et externe avec leur étalement. Un aplat gagne ainsi
    gratuitement tout ce que le titre sait déjà faire, et un dégradé plein
    cadre, un cartouche cerné et ombré, une vignette sombre deviennent
    exprimables sans une ligne de modèle supplémentaire. Une couleur nue
    aurait forcé un second vocabulaire pour les mêmes effets.

    `shape` reprend les valeurs de `VideoContent.shape` / `ImageContent.shape`
    — `'circle'` inscrit l'ellipse dans la boîte, `'rect'` garde le rectangle.
    `radius` est en % de la HAUTEUR DE SCÈNE, comme l'épaisseur d'un contour ou
    le flou d'une ombre, et non en EM comme `Background.radius` : il n'y a ici
    aucune police dont il pourrait suivre la taille.
    """
    style: Style
    shape: Literal['rect', 'circle'] = 'rect'
    radius: float = 0.0


@dataclass
class TitleContent:
    text: str
    font_id: str
    font_size: float
    style: Style
    horizontal_align: Literal['left','center','right'] = 'center'
    vertical_align: Literal['top','center','bottom'] = 'center'
    background: Optional[Background] = None
    box_mode: Literal['box','point'] = 'box'
    overflow: Literal['visible','clip','grow'] = 'visible'
    word_break: WordBreak = 'break_word'
    words: Optional[List[Word]] = None
    # Karaoké mot-à-mot : le style du mot ACTIF à l'instant rendu. Un seul
    # style alternatif pour tout le titre, pas un par `Word` — la mise en avant
    # est une propriété du titre, et un `Word` ne porte que son timing. Laisser
    # à None rend le titre d'un seul tenant, même quand `words` est renseigné :
    # c'est ce qui permet au front de n'envoyer que les timings.
    active_style: Optional[Style] = None
    # Les animateurs de texte : des propriétés animées croisées d'un sélecteur
    # de plage. Une propriété du TEXTE et non du calque — le même texte déplacé
    # dans le montage garde son animation, et un calque vidéo n'en a pas. Vide
    # par défaut, et c'est alors la seule porte bit-exacte du rastériseur : sans
    # sélecteur, chaque titre se trace exactement comme avant (voir `_text_draw`).
    animators: List["TextAnimator"] = field(default_factory=list)
    # Le curseur posé à la frontière du texte franchi (voir `Caret`). Sur le
    # TITRE et non sur le calque : un caret n'a de sens que là où il y a des
    # frontières d'unités à épouser, et c'est le texte qui les porte. `None` est
    # la porte bit-exacte — aucun trait tracé, aucune marge réclamée.
    caret: Optional[Caret] = None

@dataclass
class SourceZone:
    """La région de la source qu'un calque vidéo REGARDE, en % de son image.

    Jusqu'ici un calque montrait l'image ENTIÈRE : le modèle ne connaissait que
    `path`. Un montage `cam-gameplay` ne montre pourtant jamais la source
    entière — la caméra est un coin de l'image, le jeu un rectangle central —
    et on ne peut pas l'obtenir en recadrant la boîte de sortie : recadrer
    après coup ne reconstitue pas un morceau qu'on n'a jamais lu.

    Les quatre champs sont en POURCENTAGE, comme `Layer.x`/`Layer.width` et les
    zones du front : la région suit ainsi la définition de la source sans
    qu'aucun pixel ne soit figé dans le montage.

    Absente (`VideoContent.source_zone is None`), la source est lue en entier —
    c'est le comportement d'avant la zone, et il doit le rester au bit près.
    """
    x: float = 0.0
    y: float = 0.0
    width: float = 100.0
    height: float = 100.0


@dataclass
class VideoContent:
    """Une source vidéo posée dans la boîte du calque.

    `source_start` est le décalage ENTRE LES DEUX TEMPS : un calque actif sur
    `[start, end)` montre la source à l'instant `source_start + (t - start)`.
    Il est explicite parce que les deux temps ne coïncident que par hasard —
    une source déjà taillée à la durée du montage les fait coïncider, et le
    premier montage qui ne commence pas à zéro casserait si on s'appuyait
    dessus.

    Ni vitesse, ni boucle : chacun demande sa propre décision (quel
    rééchantillonnage temporel, quoi faire au raccord) et aucune n'est
    nécessaire pour poser une image sous un titre.

    Pas d'audio non plus, et c'est mesuré, pas discuté. Le parser produit un
    calque par (segment × paire de zones), donc deux calques — le jeu et la
    caméra du cas cam+gameplay, c'est-à-dire le cas NORMAL de notre produit —
    partagent le même `(path, source_start)`. Un audio porté par le contenu
    serait alors mixé DEUX fois, soit +6,02 dB et un flanger si les deux
    branches n'arrondissent pas identiquement ; à quatre zones, quatre fois.
    L'audio vit donc dans `Scene.audio` : un clip par son, jamais dupliqué par
    un calque. Ce qui ne diminue en rien les trois questions ci-dessus — elles
    sont tranchées, ailleurs.
    """
    path: str
    source_start: float = 0.0
    # Comment l'image occupe la boîte quand leurs rapports d'aspect diffèrent,
    # aux valeurs de `object-fit` en CSS :
    #   'cover'   — remplit la boîte, le débordement est rogné, centré. C'est
    #               ce qu'un montage portrait depuis une source paysage veut.
    #   'contain' — l'image tient entière, au prix de bandes.
    #   'stretch' — on déforme pour remplir.
    fit: Literal['cover', 'contain', 'stretch'] = 'cover'
    # La portion de la source à lire (voir `SourceZone`), ou None pour l'image
    # entière. L'ORDRE est contraint : on découpe la zone D'ABORD, puis on
    # applique `fit` pour la faire tenir dans la boîte. L'inverse cadrerait sur
    # l'image entière avant de découper, et montrerait un bout de la zone
    # voisine dès que les rapports d'aspect diffèrent.
    source_zone: Optional[SourceZone] = None
    # Masque de la boîte. `'circle'` inscrit l'ellipse dans la boîte (la
    # pastille d'une caméra flottante) ; `'rect'` et `None` ne masquent rien.
    # Sur le CONTENU et non sur `Layer` : c'est une propriété de la source posée
    # dans la boîte, pas de la géométrie — un titre, lui, n'en a pas.
    shape: Optional[Literal['circle', 'rect']] = None


@dataclass
class ImageContent:
    """Une image posée dans la boîte du calque — FIXE ou ANIMÉE, même type.

    L'image fixe (PNG, JPEG) et l'image animée (GIF, WebP) ne diffèrent que par
    le nombre d'images que porte le fichier : le modèle qui la décrit, lui, est
    unique. Un second type « image animée » aurait forcé chaque `isinstance` du
    chemin de rendu à interroger les deux, et un sticker animé se serait comporté
    comme un intrus dans le vocabulaire du fixe.

    `fit` a pour défaut `'contain'`, et NON `'cover'` comme la vidéo : un sticker
    détouré recadré perdrait des morceaux — le logo amputé d'un coin —, là où
    une vidéo de fond, elle, veut remplir la boîte. Les deux contenus posent donc
    la même question avec une attente opposée, d'où deux défauts distincts.

    `loop` a pour défaut `'loop'`, et non le gel de la vidéo : une vidéo porte une
    durée VOULUE (le morceau qu'on a monté), un GIF une durée ACCIDENTELLE (celle
    de sa fabrication). Boucler est ce que fait le navigateur de l'aperçu et ce
    que fait la production (`stream_loop=-1`) ; geler un sticker au bout d'un
    tour le laisserait figé au milieu d'un montage.
    """

    path: str
    fit: Literal['cover', 'contain', 'stretch'] = 'contain'
    loop: Literal['loop', 'hold'] = 'loop'
    # Masque de la boîte, aux mêmes valeurs que `VideoContent.shape` : `'circle'`
    # inscrit l'ellipse, `'rect'` et `None` ne masquent rien. Une pastille de
    # sticker rond se découpe comme une caméra flottante.
    shape: Optional[Literal['circle', 'rect']] = None


@dataclass
class GroupContent:
    """Un calque de GROUPE : des ENFANTS composés ensemble, puis atténués.

    C'est la précomposition d'After Effects, le `<g>` de SVG, le groupe de
    Figma, la couche de Photoshop : on rend les enfants les uns sur les autres,
    puis on traite le résultat comme une image unique. Sa raison d'être est un
    renversement d'ORDRE — la composition se fait D'ABORD, l'opacité du groupe
    s'applique ENSUITE. Deux enfants à 50 % qui se recouvrent laissent voir le
    fond du dessous à travers celui du dessus ; les mêmes réunis dans un groupe
    à 50 % donnent leur composition, uniformément atténuée.

    Les enfants sont des `Layer` PLEINS, pas un contenu réduit : ils portent
    leur propre `z`, `start`/`end`, `transform` et `content`, donc un groupe
    n'apprend aucun vocabulaire nouveau — il range côte à côte des calques que
    le montage sait déjà décrire. Le groupe n'a pas de pixels propres : il se
    compose sur la frame (voir `compositor._draw_group`), il ne se rastérise
    pas. Le contenu reste une alternative du type `Content` plutôt qu'un champ
    de `Layer` pour que la garde `isinstance` d'un chemin de dessin n'ait qu'un
    point à interroger, comme pour un titre ou une vidéo.

    La GÉOMÉTRIE d'un enfant est en % de la SCÈNE, comme celle de tout calque :
    un groupe est un simple regroupement, pas un cadre. Introduire une seconde
    grille, relative à la boîte du groupe, donnerait à `Layer.width` deux sens
    selon le parent — une fourche sémantique que rien ici ne rachète. La boîte
    du groupe (`x`/`y`/`width`/`height`) sert donc à une seule chose, comme pour
    un calque feuille : situer le PIVOT de son propre `Transform`.
    """
    children: List["Layer"] = field(default_factory=list)


Content = Union[TitleContent, VideoContent, ImageContent, GroupContent, SolidContent]


@dataclass
class ColorKey:
    """Rendre transparent ce qui RESSEMBLE à une couleur — le fond vert.

    Le défaut que ce modèle corrige est mesurable. `vf_chromakey` d'ffmpeg
    travaille dans le plan de CHROMINANCE et mesure un rayon ABSOLU autour de
    la chroma de la clef. Or tout pixel NEUTRE — un gris, un blanc, de la fumée —
    se trouve au CENTRE de ce plan : sa distance à la clef vaut donc exactement
    la SATURATION DE LA CLEF, et pas autre chose. Le même réglage mange donc la
    fumée sous une clef peu saturée et l'épargne sous une clef franche. C'est ce
    qui a été payé en production (`assets_builder.CHROMAKEY_SIMILARITY = 0.12`,
    `CHROMAKEY_BLEND = 0.15`, réglés à l'œil après qu'un 0,22/0,08 « prudent »
    eut réduit un asset d'explosion à quelques taches orange).

    La correction tient en une normalisation : `tolerance` et `softness` sont des
    FRACTIONS de la distance entre la chroma de la clef et le neutre, jamais des
    rayons absolus. Un pixel parfaitement neutre est alors à la distance 1,0 de
    TOUTE clef, quelle que soit sa saturation — d'où un réglage qui se transpose
    d'un plateau à l'autre, et un oracle testable (voir `primitive_checks`).

      - `tolerance` : en-dessous, le pixel est du fond — alpha nul.
      - `softness`  : la largeur de la rampe au-delà de `tolerance`. Opacité
                      pleine à partir de `tolerance + softness`. À 0 le bord
                      claque, ce qui escalierait le détourage.
      - `despill`   : la part de la dominante résiduelle qu'on retire aux pixels
                      GARDÉS — le vert qui bave sur la fumée. ffmpeg ne connaît
                      que les plateaux `green` et `blue` (`vf_despill`) ; nous
                      n'avons pas cette limite, la dominante retirée est celle
                      de la TEINTE DE LA CLEF, à luminance constante. 0 n'en
                      retire rien, 1 toute la part alignée sur la clef.

    Les défauts (0,4 / 0,4 / 1,0) transposent le réglage de production : sous la
    clef `0x00A000` qu'il visait, 0,12 et 0,15 absolus valent 0,36 et 0,45 de la
    distance clef-neutre.

    Une clef NEUTRE (un gris) est refusée à la construction du filtre : sa
    distance au neutre est nulle, donc la normalisation n'a pas de dénominateur
    et aucun seuil relatif n'y a de sens. C'est une limite assumée du modèle
    relatif, et un message vaut mieux qu'une division par zéro silencieuse.
    """
    color: str
    tolerance: float = 0.4
    softness: float = 0.4
    despill: float = 1.0
