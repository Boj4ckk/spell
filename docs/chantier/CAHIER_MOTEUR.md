# Cahier des charges — LE MOTEUR : `render/`, `text/`, `io/`

Le socle est posé et commité (`scene/` + `contracts/`, 25 dataclasses vérifiées
identiques, `frame_state` identique à l'exact sur 6 720 tuples). Tu déplaces
maintenant tout ce qui transforme une `Scene` en pixels puis en mp4.

**C'est un DÉPLACEMENT, pas une réécriture.** Aucune optimisation, aucun
nettoyage, aucun renommage hors de ce que ce cahier autorise. Seuls les chemins
d'import changent.

## Bac à sable — chemins ABSOLUS obligatoires

- source (LECTURE SEULE) : `/home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles/backend/src`
- polices (LECTURE SEULE) : `/home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles/backend/fonts/titles`
- destination            : `/home/boj4ck/Bureau/snowball-org/spell`
- temporaires            : `/home/boj4ck/Bureau/snowball-org/spell/_travail`

Exporte `TMPDIR` vers les temporaires avant tout appel à `uv` ou `ffmpeg`.
**N'écris JAMAIS dans `/tmp`.** Jamais de `..` dans une commande shell : le
classificateur résout le relatif contre le répertoire de la session, pas le
tien, et refuse. Un refus n'est **pas** un échec : corrige le chemin, continue.

## Ce qu'il faut déplacer

### `src/spell/render/` ← `services/edition/compositor/`

`compositor.py`, `rasterizer.py`, `raster_cache.py` (→ `cache.py`),
`grouping.py`, `easing.py`, `color_key.py`, `animation.py`, `resolver.py`,
`text_range.py`.

`render/__init__.py` ré-exporte au moins `render_frame`, avec un `__all__`.

### `src/spell/text/` ← `services/edition/text_engine/` + `font_registry.py`

`fonts.py`, `model.py`, `place.py`, `runs.py`, `shape.py`, `wrap.py` tels
quels, plus un `registry.py` qui reprend `FontRegistry`.

**Le registre change, et c'est le SEUL changement de conception autorisé :**

- `spell` **n'embarque aucune police** et **ne code aucun identifiant en dur**.
  Les `.ttf` de HiLite sont des Google Fonts sous OFL, donc redistribuables,
  mais l'alias `snowball` est une marque : rien de tout ça n'entre ici.
- `FontRegistry` prend son dossier en argument (il le fait déjà). Ce qui part,
  c'est le **singleton** `FONT_REGISTRY = FontRegistry(Path(__file__)...)` en
  bas du fichier, qui code un chemin relatif à l'arbre HiLite.
- À la place : une résolution explicite. Variable d'environnement
  `SPELL_FONTS_DIR`, et une fonction `set_fonts_dir(path)` pour la fixer par
  code. Sans dossier configuré, `get_font_path` rend `None` — le comportement
  actuel pour une police inconnue — et **ne lève pas**.
- `load_font` (qui rend une police **Pillow**) **ne part pas** : le cœur ne
  dépend pas de Pillow. Seul `get_font_path` est utilisé par le moteur de
  texte (`text_engine/fonts.py:74`). Vérifie-le avant de supprimer.
- Le `logger` de HiLite (`config.logger_conf`) ne part pas non plus. Utilise le
  module `logging` de la bibliothèque standard, avec un logger nommé `spell`.

### `src/spell/io/` ← le décodage, l'encodage, l'audio

- `io/decoder.py`   ← `compositor/decoder.py`
- `io/encoder.py`   ← `encoder/encoder.py`
- `io/audio.py`     ← `audio/plan.py`
- `io/mire.py`      ← `audio/mire.py`
- `io/mesures.py`   ← `audio/mesures.py`

Ne déplace **PAS** : `*_checks.py`, `*_board.py`, `*_demos.py`, `demos.py`,
`main.py`, `planche.py`, `sampling_measures.py`. Ce sont des instruments, ils
feront l'objet d'une phase à part.

`io/__init__.py` ré-exporte au moins `encode` et le décodeur, avec un `__all__`.

### `src/spell/__init__.py`

La façade publique peut maintenant se remplir : `Scene`, `Layer` et les
contenus, `render_frame`, `encode`. `__all__` explicite. Rien de plus — pas de
`build/`, il n'existe pas encore.

## Signaux de réussite — tous obligatoires, tous CHIFFRÉS

### Signal 1 — LES MÊMES PIXELS. C'est LE signal.

L'instrument existe et ne t'appartient pas :
`/home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles/_essais/juge_spell.py`

Il décrit une scène en données pures, l'instancie dans les DEUX arbres et
compare des empreintes SHA-256 sur les octets RGBA. Depuis
`/home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles/backend` :

```
SPELL_FONTS_DIR=/home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles/backend/fonts/titles \
PYTHONPATH=src:/home/boj4ck/Bureau/snowball-org/spell/src \
uv run python /home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles/_essais/juge_spell.py 120
```

**Succès : `divergences : 0 / 120`.** Tu donnes la ligne de sortie complète et
l'empreinte de la frame 0 des deux côtés.

Tu **ne modifies pas cet instrument**. Si tu penses qu'il est fautif, tu
t'ARRÊTES et tu le rapportes, avec la mesure qui te le fait penser.

### Les autres

| # | Mesure | Succès |
|---|--------|--------|
| 2 | **L'encodage rend les mêmes octets.** Encode la scène du juge (2 s, 30 i/s) en mp4 avec le `encode` de chaque arbre, mêmes paramètres (`codec="libx264"`, `pixel_format="yuv420p"`), puis compare les SHA-256 des deux fichiers. | **Empreintes égales.** Si elles diffèrent, compare les empreintes frame à frame du décodage des deux mp4 : **0 divergence** est alors le succès, et tu expliques l'écart de conteneur (horodatage d'encodage, par exemple). Donne les deux SHA-256 et, le cas échéant, le compte de frames divergentes. |
| 3 | **L'audio reste juste à l'échantillon.** Fabrique une mire avec `io/mire.py`, fais-la passer dans la chaîne des deux arbres, relis les repères. | **Même nombre de repères lus, même position du premier à l'échantillon près.** Donne les deux comptes et les deux positions. |
| 4 | **Le décodeur ignore stdin.** `grep -n "nostdin" src/spell/io/decoder.py`. | Au moins une occurrence. Un `q` sur stdin tronquait un rendu en silence ; le commentaire qui le documente doit avoir suivi. |
| 5 | **Aucune dépendance à HiLite.** `grep -rn "services\.edition\|from config\|buisness\|models\.editor_state" src/spell/`. | **0 résultat.** Les mentions de « HiLite » en COMMENTAIRE de provenance sont permises ; un import ne l'est pas. |
| 6 | **Ni pydantic ni Pillow dans le cœur.** `grep -rn "pydantic\|PIL\|Pillow" src/spell/`. | **0 résultat.** |
| 7 | **HiLite est INTACT.** `git status --short` depuis `/home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles`. | **sortie VIDE.** |
| 8 | **Les 15 suites de HiLite restent vertes.** Depuis son `backend`, les 15 modules via `PYTHONPATH=src uv run python -m services.edition.<module>`. | **15 codes à 0.** Donne le tableau. |
| 9 | **Le paquet s'installe.** `cd /home/boj4ck/Bureau/snowball-org/spell && uv sync && uv run python -c "import spell"`. | aucune exception. `ruff check src/` sans erreur F/E/B/I. |

## FALSIFIE le signal 1

Le juge est l'oracle de toute la phase. Prouve qu'il TOMBE : dans l'arbre
`spell` seulement, change une constante de rastérisation (l'épaisseur d'un
contour, le rayon d'un flou, une valeur d'anticrénelage), relance le juge, et
rapporte **le nombre de frames divergentes**. Puis remets en état et vérifie le
retour à 0.

Un juge qui passe avec ET sans le défaut ne mesure rien.

## Règles

- **Aucun commit git**, aucun `git add`, aucun `git checkout`, dans aucun des
  deux dépôts.
- **Tu n'écris RIEN dans l'arbre HiLite.** Lecture seule, strictement.
- Tu ne modifies pas `_essais/juge_spell.py`.
- 4 tentatives maximum sur un oracle qui résiste. Au-delà tu t'ARRÊTES et tu
  rapportes la mesure obtenue, sans contourner ni affaiblir l'oracle.
- Commentaires et docstrings en **français**, denses, expliquant le POURQUOI.

## Données personnelles — contrainte dure

`spell` deviendra public. **Aucun identifiant, chemin, nom de fichier ou texte
venant d'un utilisateur de HiLite n'entre dans l'arbre `spell`.** Si tu croises
un identifiant de clip Twitch, tu ne le recopies pas et tu le SIGNALES.

## Livrable

`/home/boj4ck/Bureau/snowball-org/spell/_travail/RAPPORT_MOTEUR.md` — signal par
signal avec la **mesure** (le nombre, pas « OK »), le résultat de la
falsification du signal 1, la liste des fichiers créés, et toute décision que tu
as dû prendre seul.
