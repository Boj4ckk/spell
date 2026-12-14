# Cahier des charges — `build/` : le sucre, et le README qui le juge

`spell` a un modèle déclaratif, un moteur vérifié et 103 contrôles. Il lui
manque la seule chose qui fera qu'on le choisisse plutôt qu'un binding Skia :
**monter un titre stylé en un appel au lieu de quarante lignes.**

C'est la **seule phase de code NEUF** du chantier. Tout le reste était un
déplacement.

## La règle qui gouverne tout : LE SUCRE EST PUR

**Tout helper de `build/` retourne un objet de `spell.scene` que l'utilisateur
aurait pu monter à la main.** Aucun helper ne détient une capacité que le cœur
n'a pas.

Cette règle n'est pas un principe, c'est un contrôle : pour chaque helper, tu
écris un test qui asserte l'**égalité** avec l'objet équivalent construit
champ par champ. Le jour où un helper devient le seul chemin vers une
fonctionnalité, ce test devient inécrivable — et c'est le signal d'alarme.

Corollaire : **tu ne touches pas à `spell/scene/`.** Pas de méthode `.add()`
sur `Scene`, pas de champ nouveau. `Scene` est la frontière de compatibilité et
elle est gelée. La composition reste `Scene(layers=[...])`.

## Bac à sable — chemins ABSOLUS obligatoires

- destination  : `/home/boj4ck/Bureau/snowball-org/spell`
- temporaires  : `/home/boj4ck/Bureau/snowball-org/spell/_travail`
- polices      : `/home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles/backend/fonts/titles`

Exporte `TMPDIR` vers les temporaires. **N'écris JAMAIS dans `/tmp`.** Jamais de
`..` dans une commande shell : le classificateur résout le relatif contre le
répertoire de la session, pas le tien, et refuse. Un refus n'est pas un échec :
corrige le chemin, continue.

## LES UNITÉS — lis ce paragraphe deux fois

C'est l'erreur qui a coûté une mesure entière sur ce chantier. Vérifiées dans
le code (`render/compositor.py:197`, `render/rasterizer.py:455/498/915`) :

| champ | unité |
|---|---|
| `Layer.x`, `.y`, `.width`, `.height` | **pourcentage de la scène** |
| `TitleContent.font_size` | **pourcentage de la HAUTEUR** |
| `Stroke.width`, `Glow.blur`, `Glow.spread`, `Shadow.*` | **pourcentage de la HAUTEUR** |
| `Transform.dx`, `.dy` | **PIXELS** |
| `Layer.start`, `.end`, `Keyframe.time` | **secondes** (`time` relatif au `start` du calque) |

`build/` **garde ces unités** — il ne convertit pas, il ne « corrige » pas.
Un helper qui prendrait des pixels là où le cœur lit des pourcentages créerait
exactement la confusion qui m'a aveuglé.

**Chaque paramètre géométrique de chaque helper porte son unité dans la
docstring, explicitement.** Pas « la position », mais « la position, en % de la
largeur de la scène ». C'est non négociable.

## Ce qu'il faut écrire

### `src/spell/build/`

- **`title.py`** — `title(text, *, at, size, color, font, stroke, stroke_color,
  glow, background, align, start, end, z, animation, effect)`.
  Rend un `Layer(kind="title", content=TitleContent(...))`. `at` est un
  quadruplet `(x, y, width, height)` en pourcentages. `animation` accepte un
  nom simple (`"bounce"`, `"fade"`, `"typewriter"`, `"slide"`) qui se traduit
  en keyframes via `spell.contracts.title_anim`, ou `None`.
- **`clip.py`** — `clip(path, *, at, start, end, source_start, zone, z)`.
  Rend un `Layer(kind="video", content=VideoContent(...))`. `zone` découpe une
  région de la source (`SourceZone`), `at` la pose sur la scène.
- **`image.py`** — `image(path, *, at, start, end, z)` → `ImageContent`.
- **`effect.py`** — `zoom_punch`, `zoom_in`, `zoom_out`, `shake`, `shake_zoom`,
  `pulse`. Chacun rend une `Animation` de keyframes cuites, UNE PAR FRAME, à la
  cadence passée en argument. La math vient de `spell.contracts.curves` —
  **tu ne réimplémentes aucune courbe.**
- **`stack.py`** — `stack(*layers)` rend la liste avec un `z` croissant
  attribué par position, pour qui ne veut pas compter ses `z` à la main.
  Les `z` explicites déjà posés sont respectés.
- **`build/__init__.py`** avec un `__all__` explicite.

Mets à jour la façade `src/spell/__init__.py` : les helpers de `build/` y sont
exposés, et son `__all__` les liste.

### `README.md` — ÉCRIS-LE D'ABORD

Avant la première ligne de `build/`, écris l'exemple que tu veux pouvoir
montrer. Si l'API ne le rend pas possible en dix lignes, **c'est l'API qu'on
corrige, pas l'exemple.** C'est la seule méthode qui évite une couche de sucre
de quatre mille lignes.

Le README contient : ce que fait la lib en une phrase, la liste des
dépendances (dont **ffmpeg, binaire externe**), l'exemple exécutable, une
section « Fonts » expliquant que la lib n'en embarque aucune et comment
pointer `SPELL_FONTS_DIR`, et une section « Units » qui reprend le tableau
ci-dessus. En **anglais** — c'est la vitrine. Les commentaires du code
restent en français.

N'annonce **AUCUNE performance**. Il n'existe aucun banc comparatif : écrire
« fast » serait une affirmation que personne ne peut soutenir aujourd'hui.
Ce que tu peux écrire, parce que c'est mesuré : le rendu est déterministe et
les contrôles assertent des **pixels et des échantillons**, pas « ça a tourné ».

## Signaux de réussite — tous obligatoires, tous CHIFFRÉS

| # | Mesure | Succès |
|---|--------|--------|
| 1 | **L'exemple du README s'exécute.** Extrais-le du README **tel quel**, mets-le dans un fichier, exécute-le. | Il produit un mp4 **non vide**, sans exception. Donne le nombre de lignes de l'exemple, la taille du mp4, et son nombre de frames au `ffprobe`. |
| 2 | **LE SUCRE EST PUR.** Pour CHAQUE helper public, un test qui asserte l'égalité entre ce qu'il rend et l'objet équivalent construit à la main, champ par champ. | **1 test par helper, tous verts.** Donne la liste des helpers et le compte. Un helper sans ce test est un échec. |
| 3 | **`build/` n'atteint pas le moteur.** `grep -rn "spell.render\|spell.io\|^import skia\|from skia" src/spell/build/` | **0 résultat.** `build/` ne connaît que `spell.scene` et `spell.contracts` — il fabrique des objets, il ne rend rien. |
| 4 | **Les effets sont cuits à la bonne cadence.** Pour chaque effet, à 30 et à 60 i/s : le pas entre deux keyframes consécutives. | **Exactement `1/fps`**, écart `0.0` et pas « petit ». Donne le pire écart pour les six effets, aux deux cadences. (Une keyframe entre deux instants de rendu remettrait l'interpolation au travail et ruinerait la parité exacte.) |
| 5 | **Le rendu n'a pas bougé.** `_essais/juge_spell.py` à 120 frames. | `divergences : 0 / 120`. |
| 6 | **Les 103 contrôles passent toujours.** `SPELL_FONTS_DIR=<polices> uv run pytest tests/ -q` | **103 passés + tes nouveaux tests, 0 échoué.** Donne le total. |
| 7 | **HiLite est INTACT.** `git status --short` depuis `/home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles`. | **sortie VIDE.** |
| 8 | **`ruff check src tests --select F,E,B,I`** | aucune erreur. |

## FALSIFIE le signal 2

Un test d'égalité mal écrit passe toujours — c'est le piège exact de cette
phase. Pour **trois** helpers au moins, change une valeur par défaut DANS le
helper (une couleur, une marge, un alignement) sans toucher à l'objet
construit à la main, et vérifie que le test **TOMBE**. Rapporte, helper par
helper, lequel tombe et sur quel champ. Puis remets en état.

## Règles

- **Aucun commit git**, aucun `git add`, aucun `git checkout`, dans aucun dépôt.
- **Tu n'écris RIEN dans l'arbre HiLite.** Lecture seule.
- **Tu ne touches pas à `src/spell/scene/`** — frontière de compatibilité gelée.
- Tu ne modifies pas `_essais/juge_spell.py` ni les tests existants.
- Tu ne réimplémentes aucune courbe : elles sont dans `contracts/curves.py`.
- 4 tentatives maximum sur un oracle qui résiste. Au-delà tu t'ARRÊTES et tu
  rapportes la mesure, sans contourner ni affaiblir l'oracle.
- Commentaires et docstrings du CODE en **français**, denses, expliquant le
  POURQUOI. Le README en **anglais**.
- Pas de licence, pas de CI : le propriétaire ne les a pas encore tranchés.

## Données personnelles — contrainte dure

`spell` deviendra public. **Aucun identifiant, chemin, nom de fichier ou texte
venant d'un utilisateur de HiLite n'entre dans l'arbre.** L'exemple du README
utilise un média que tu FABRIQUES, ou un nom de fichier fictif évident.
Vérifie par `grep -rniE "wile3d|corpus|DAESuppy|_essais|/backend/"` → 0.

## Livrable

`/home/boj4ck/Bureau/snowball-org/spell/_travail/RAPPORT_BUILD.md` — signal par
signal avec la **mesure**, l'exemple du README recopié, le résultat des trois
falsifications, et toute décision d'API que tu as prise seul (avec le
raisonnement : c'est une API publique, chaque choix se paiera longtemps).
