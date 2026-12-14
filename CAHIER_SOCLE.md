# Cahier des charges — SOCLE de `spell` : le paquet, `scene/` et `contracts/`

Tu poses les fondations d'une bibliothèque de montage vidéo Python extraite du
compositeur de HiLite. **Tu ne touches PAS à HiLite.** Tu lis son arbre, tu
écris dans le nouveau.

## Bac à sable — chemins ABSOLUS obligatoires

- source (LECTURE SEULE)  : `/home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles/backend/src`
- destination (ÉCRITURE)  : `/home/boj4ck/Bureau/snowball-org/spell`
- temporaires             : `/home/boj4ck/Bureau/snowball-org/spell/_travail`

Crée le dossier de temporaires et exporte `TMPDIR` dessus avant tout appel à
`uv` ou `ffmpeg`. **N'écris JAMAIS dans `/tmp`.** N'écris jamais un chemin
relatif contenant `..` dans une commande shell : le classificateur de
permissions résout le relatif contre le répertoire de la session, pas le tien,
et ta commande sera refusée. Un refus n'est **pas** un échec de mission :
corrige le chemin et continue.

Le dépôt `spell` est vide (aucun commit). Python >= 3.11.

## Ce qu'il faut faire

### 1. Le squelette du paquet

```
/home/boj4ck/Bureau/snowball-org/spell/
├── pyproject.toml
├── .gitignore
└── src/spell/
    ├── __init__.py
    ├── scene/
    └── contracts/
```

`pyproject.toml` : `name = "spell"` (marque-place, le propriétaire tranchera),
`requires-python = ">=3.11"`, dépendances `skia-python>=144.1`,
`uharfbuzz>=0.57.0`, `numpy`. **PAS de pydantic, PAS de Pillow** — le cœur n'en
veut pas. Build backend au choix (hatchling convient), layout `src/`.

`.gitignore` : `_travail/`, `__pycache__/`, `.venv/`, `*.egg-info/`, `dist/`.

`src/spell/__init__.py` : pour l'instant un `__all__` VIDE avec un commentaire
expliquant que la façade se remplira quand `render/` et `build/` existeront.
Ne devine pas l'API publique maintenant.

### 2. `scene/` — découper, sans changer une ligne de logique

Source : `services/edition/compositor/scene.py` (650 lignes, 24 dataclasses).

Réparti ainsi :

| fichier | classes |
|---|---|
| `scene/style.py` | `SolidFill`, `GradientFill`, `Glow`, `Stroke`, `Shadow`, `Style`, `Background`, `Caret` |
| `scene/content.py` | `SolidContent`, `TitleContent`, `SourceZone`, `VideoContent`, `ImageContent`, `GroupContent`, `ColorKey` |
| `scene/anim.py` | `Transform`, `Keyframe`, `Animation`, `RangeSelector`, `TextAnimator` |
| `scene/layer.py` | `Layer` |
| `scene/audio.py` | `AudioClip` |
| `scene/scene.py` | `Scene`, `Raster`, `Word` |

`scene/__init__.py` ré-exporte les 24 avec un `__all__` explicite, pour que
`from spell.scene import Layer` marche. L'ordre de définition compte (une
dataclasse référence les précédentes) : organise les imports en conséquence.

**C'est un DÉPLACEMENT, pas une réécriture.** Les champs, leurs types, leurs
valeurs par défaut, les docstrings et les commentaires sont repris
**mot pour mot**. Tu ne renommes rien, tu ne « nettoies » rien, tu n'ajoutes
aucun champ. Si un `__post_init__` ou une méthode existe, il part avec sa
classe, inchangé.

### 3. `contracts/` — la math partagée

Trois modules, tous **sans aucune dépendance** hors `math` / `typing` :

- `contracts/curves.py` ← les 8 symboles PURS de
  `services/edition/effects_builder.py` : `cubic_bezier_y`, `zoom_punch_ramp`,
  `_noise_py`, `_edge_envelope_py`, `_CURVE_SMOOTH`, `_DEF`,
  `_PUNCH_IN_DEFAULT`, `_PUNCH_OUT_DEFAULT`. Les noms à préfixe `_` sont
  importés par d'autres modules : **renomme-les sans underscore**
  (`noise`, `edge_envelope`, `CURVE_SMOOTH`, `DEFAULTS`, `PUNCH_IN_DEFAULT`,
  `PUNCH_OUT_DEFAULT`) et documente la correspondance en tête de fichier.
  Tu NE copies PAS le reste d'`effects_builder.py` — tout ce qui construit un
  filtergraph ffmpeg reste chez HiLite.
- `contracts/title_anim.py` ← `services/edition/title_anim_builder.py`
  (`frame_state`, `typewriter_text`) + `services/edition/title_animation.py`
  (`TitleAnimationSpec` et ce qui l'accompagne). Fusionne les deux ou garde
  deux fichiers, comme tu préfères, mais les imports doivent pointer sur
  `contracts.curves`, plus sur `effects_builder`.
- `contracts/typography.py` ← `config/title_contract.py`, tel quel.

Écris en tête de `contracts/__init__.py` **pourquoi** cette couche existe :
c'est la math PARTAGÉE entre trois implémentations (le front TypeScript, la
chaîne ffmpeg de HiLite, et ce moteur). La dupliquer la ferait diverger.

## Signaux de réussite — tous obligatoires, tous CHIFFRÉS

Pour les signaux 2 à 4, tu importes **les deux arbres dans le même processus** :

```
PYTHONPATH=/home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles/backend/src:/home/boj4ck/Bureau/snowball-org/spell/src
```

| # | Mesure | Succès |
|---|--------|--------|
| 1 | `python -c "import spell.scene, spell.contracts"` | aucune exception. Imprime la liste des symboles de `spell.scene.__all__` et son **compte**. |
| 2 | **Identité champ par champ.** Pour chacune des 24 dataclasses, compare `dataclasses.fields()` de la version `spell` à celle de HiLite : nom, type (en `str`), `default` et `default_factory`. | **0 différence.** Imprime : nombre de classes comparées, nombre total de champs, nombre de différences. |
| 3 | **L'oracle d'animation est identique.** Fais tourner `spell.contracts.title_anim.frame_state` et le `frame_state` de HiLite sur une grille d'au moins **200 tuples** `(spec, effect_type, effect_intensity, text_length, duration, lt)` couvrant les 5 genres d'entrée, les 4 de sortie, le ghost, le typewriter avec curseur. | **Égalité EXACTE** (`==`, pas `isclose`) sur chaque composante retournée. Imprime le nombre de tuples et le nombre d'écarts. |
| 4 | **Les courbes sont identiques.** `cubic_bezier_y`, `zoom_punch_ramp`, `noise`, `edge_envelope` contre leurs originaux, sur **≥ 1000 points** chacune. | **Égalité EXACTE.** Imprime les quatre comptes. |
| 5 | **HiLite est INTACT.** Depuis `/home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles`, `git status --short`. | **sortie VIDE.** C'est la garantie de non-régression de cette phase : tu n'as touché à rien. |
| 6 | **Les 15 suites de HiLite restent vertes.** Depuis `/home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles/backend`, relance les 15 suites (`compositor.checks`, `cache_checks`, `video_checks`, `parser_checks`, `image_checks`, `primitive_checks`, `karaoke_checks`, `title_checks`, `effect_checks`, `asset_checks`, `aspect_checks`, `duree_checks`, `cadence_checks`, `encoder.checks`, `audio.checks`) via `PYTHONPATH=src uv run python -m services.edition.<module>`. | **15 codes de retour à 0.** Imprime le tableau. |
| 7 | **Le paquet s'installe.** `cd /home/boj4ck/Bureau/snowball-org/spell && uv sync` puis `uv run python -c "import spell.scene"`. | aucune exception. |

## FALSIFIE tes oracles

Les signaux 2, 3 et 4 sont des comparaisons : une comparaison mal écrite passe
toujours. Pour chacun, **introduis une différence exprès** — change une valeur
par défaut d'un champ, décale `frame_state` d'un epsilon, modifie un point de
contrôle d'une courbe — et vérifie que la comparaison **TOMBE**, en rapportant
le nombre d'écarts détecté dans ce cas. Puis remets en état.

Un contrôle qui passe avec ET sans le défaut ne mesure rien. C'est arrivé trois
fois sur ce chantier.

## Règles

- **Aucun commit git**, aucun `git add`, aucun `git checkout`, dans aucun des
  deux dépôts. Le propriétaire commite après vérification.
- **Tu n'écris RIEN dans l'arbre HiLite.** Lecture seule, strictement.
- 4 tentatives maximum sur un oracle qui résiste. Au-delà tu t'arrêtes et tu
  RAPPORTES la mesure obtenue, sans contourner ni affaiblir l'oracle.
- Commentaires et docstrings en **français**, denses, expliquant le POURQUOI.
- Le code doit s'importer sans erreur. `ruff check` propre si ruff est là.

## Données personnelles — contrainte dure

`spell` deviendra public. **Aucun identifiant, chemin, nom de fichier ou texte
venant d'un utilisateur de HiLite ne doit entrer dans l'arbre `spell`**, pas
même en commentaire ou en exemple. Si tu croises un identifiant de clip Twitch
(par exemple dans `compositor/aspect_checks.py`), tu ne le recopies pas et tu
le SIGNALES dans ton rapport.

## Livrable

`/home/boj4ck/Bureau/snowball-org/spell/_travail/RAPPORT_SOCLE.md` — signal par
signal, avec la **mesure** obtenue (le nombre, pas « OK »), le résultat des
trois falsifications, la liste exacte des fichiers créés, et tout ce que tu as
dû décider toi-même.
