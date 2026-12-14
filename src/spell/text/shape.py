"""Shaping — du texte d'un run aux GLYPHES et à leurs positions.

C'est l'étape que `drawString` saute : Skia ne lit que `cmap` (quel glyphe pour
quel caractère) et `hmtx` (son avance), et ignore `GSUB` (quels dessins :
ligatures, `ccmp`, drapeaux, familles ZWJ) comme `GPOS` (où : `kern`, `mark`,
`mkmk`). D'où du texte juste mais mal dessiné : « AV » non créné, une famille
qui se décompose en trois personnes, un drapeau rendu « F R ».

HarfBuzz lit les deux tables. Il ne dessine rien en revanche : il rend des
numéros de glyphes que Skia pousse ensuite dans un `TextBlob`.

Pas de BiDi ici : l'arabe et l'hébreu sortiront dans le mauvais sens. Le jour
où on l'ajoutera, c'est ICI que ça se passe — `buf.direction` est déjà deviné
par `guess_segment_properties`, il resterait à réordonner les runs d'une ligne
selon l'algorithme UAX#9, ce qui est l'affaire de l'itemisation, pas du shaping.
"""

import uharfbuzz as hb

from spell.text.model import Run


def shape(run: Run) -> Run:
    """Remplit `glyphs`, `positions`, `clusters`, `offsets_y` et `width`.

    Le run est modifié SUR PLACE et renvoyé : l'itemisation l'a déjà construit
    avec sa police et son texte, le shaping ne fait qu'y ajouter les pixels.

    `info.cluster` est la traçabilité « ce glyphe vient du caractère n° j » —
    la seule chose qui permettra à la césure de couper au milieu d'un run, car
    la correspondance n'est 1-pour-1 dans aucun sens (`fi` ligaturé = 1 glyphe
    pour 2 caractères, `👨‍👩‍👧` = 1 glyphe pour 8).
    """
    buf = hb.Buffer()
    buf.add_str(run.text)
    buf.guess_segment_properties()  # script, direction et langue déduits du texte
    hb.shape(run.font.hb, buf)

    # `font.scale` est resté à (upem, upem) : les avances sortent en unités de
    # police, qu'on ramène en pixels par cette seule multiplication flottante.
    scale = run.font.size / run.font.upem

    glyphs, positions, clusters, offsets_y = [], [], [], []
    pen = 0
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        # `codepoint` porte ici un NUMÉRO DE GLYPHE, pas un codepoint Unicode :
        # après shaping le buffer a changé de nature.
        glyphs.append(info.codepoint)
        clusters.append(info.cluster)
        positions.append((pen + pos.x_offset) * scale)
        # HarfBuzz compte les y vers le HAUT, le canvas Skia vers le bas.
        offsets_y.append(-pos.y_offset * scale)
        pen += pos.x_advance

    run.glyphs, run.positions = glyphs, positions
    run.clusters, run.offsets_y = clusters, offsets_y
    run.width = pen * scale
    return run
