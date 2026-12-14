# Cahier des charges — faire de `spell` une lib aux pratiques STANDARD

`spell` s'installe déjà depuis son dépôt git (`uv add "spell @ git+..."` →
roue construite, 44 fichiers dans `site-packages`, l'exemple du README rend un
mp4 correct). Ce qui manque, ce sont les pratiques d'une lib dont d'autres
dépendent.

**La licence est HORS PÉRIMÈTRE** : le propriétaire la tranchera plus tard. Tu
n'ajoutes ni `LICENSE`, ni champ `license`, ni classifier de licence. Le dépôt
reste privé.

## Bac à sable — chemins ABSOLUS obligatoires

- destination : `/home/boj4ck/Bureau/snowball-org/spell`
- temporaires : `/home/boj4ck/Bureau/snowball-org/spell/_travail`
- polices     : `/home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles/backend/fonts/titles`

Exporte `TMPDIR` vers les temporaires. **N'écris JAMAIS dans `/tmp`.** Jamais de
`..` dans une commande shell : le classificateur résout le relatif contre le
répertoire de la session, pas le tien, et refuse. Un refus n'est pas un échec :
corrige le chemin, continue.

## 1. La vérité sur les versions de Python — commence par ÇA

`pyproject.toml` déclare `requires-python = ">=3.11"`. Le seul interpréteur sur
lequel la suite ait jamais tourné est **3.15.3**. C'est une promesse non
vérifiée faite à qui installe.

**Mesure-la.** Pour chaque version de 3.11 à 3.15 : `uv venv --python 3.X`,
installe le paquet et ses dépendances, lance la suite complète avec
`SPELL_FONTS_DIR`.

- Si une version échoue à RÉSOUDRE (pas de roue `skia-python` ou `uharfbuzz`),
  note-le : ce n'est pas un défaut de `spell`.
- Si une version résout mais que des tests tombent, **rapporte lesquels** et
  n'essaie pas de les réparer dans cette phase.
- **Puis corrige `requires-python` pour qu'il dise la VÉRITÉ.** Une borne basse
  non testée est pire qu'une borne haute : elle promet à l'utilisateur ce que
  personne n'a vérifié.

Donne le tableau : version, résolution, tests passés / sautés / échoués.

## 2. Le marqueur de types

Le code est annoté, mais sans `src/spell/py.typed` **tout vérificateur de types
chez le consommateur ignore ces annotations** (PEP 561). Ajoute le fichier
(vide) et assure-toi que hatchling l'embarque dans la roue.

## 3. La version, accessible et épinglable

- `version = "0.1.0"` dans `pyproject.toml` (ce n'est plus un squelette :
  136 contrôles, un moteur vérifié au pixel).
- `spell.__version__`, lu par `importlib.metadata.version("spell")` — **une
  seule source de vérité**, pas une chaîne recopiée qui divergera. Prévois le
  cas « paquet non installé » (`PackageNotFoundError`) sans faire planter
  l'import.
- **Tu ne poses AUCUN tag git** et tu ne pousses rien : le propriétaire s'en
  charge.

## 4. Les métadonnées qui voyagent avec la roue

Dans `[project]` : `readme = "README.md"`, `keywords`, `classifiers`
(**sans** classifier de licence), et `[project.urls]` avec au moins
`Repository = "https://github.com/Boj4ckk/spell"`.

Pour les classifiers : n'en invente aucun, ils sont contrôlés. Prends-les dans
la liste officielle, et **ne déclare `Programming Language :: Python :: 3.X`
que pour les versions que l'étape 1 a réellement VALIDÉES.**

## 5. `CHANGELOG.md`

Format « Keep a Changelog », une entrée `0.1.0` qui résume les quatre commits
existants. Factuel, avec les mesures, sans superlatif.

## 6. Le CI — le vrai sujet

`.github/workflows/tests.yml`, sur `push` et `pull_request`.

**Deux jobs, parce qu'ils prouvent deux choses différentes :**

- **`tests`** — matrice sur les versions validées à l'étape 1. Installe ffmpeg
  (c'est un binaire externe, `pip` ne le fournit pas), récupère les polices,
  lance la suite complète. Succès attendu : **136 passés, 0 sauté**.
- **`sans-polices`** — une seule version, **sans** `SPELL_FONTS_DIR`. Succès
  attendu : **52 passés, 51 sautés, 0 échoué**. Ce job prouve que le chemin de
  dégradation fonctionne, et c'est lui qui tombera si quelqu'un rend un jour
  les polices obligatoires par accident.

**Les polices en CI.** La lib n'en embarque aucune, et le propriétaire n'a pas
tranché la question de les y mettre. Le CI les récupère donc à la volée depuis
le dépôt `google/fonts`, **à un commit ÉPINGLÉ** (jamais `main` : un CI qui
dépend d'une branche mouvante casse un jour sans qu'on ait rien changé), puis
fabrique le `json/fonts.json` attendu. Les identifiants nécessaires sont ceux
qu'emploient les tests — relève-les dans le code, ne les devine pas.

Ajoute aussi `ruff check src tests --select F,E,B,I` au CI.

**Tu ne mets aucun secret, aucun jeton, aucune adresse de courriel** dans le
workflow.

## Signaux de réussite — tous obligatoires, tous CHIFFRÉS

| # | Mesure | Succès |
|---|--------|--------|
| 1 | **La matrice Python.** Tableau version × (résolution, passés, sautés, échoués), de 3.11 à 3.15. | Le tableau est DONNÉ, et `requires-python` reflète exactement ce qu'il montre. |
| 2 | **`py.typed` voyage.** Construis la roue (`uv build`), ouvre-la (`unzip -l`). | `spell/py.typed` est DANS la roue. Donne la ligne. |
| 3 | **La version est unique.** `uv build` puis, dans un venv jetable, installe la roue et lis `spell.__version__`. | Vaut `0.1.0` et ÉGALE `importlib.metadata.version("spell")`. Donne les deux. |
| 4 | **L'installation depuis git marche toujours.** Dans un projet jetable **hors** de l'arbre `spell` : `uv add "spell @ git+https://github.com/Boj4ckk/spell.git"`, puis exécute l'exemple du README extrait tel quel. | mp4 de 540×960, **60 frames** au `ffprobe`. Donne les trois nombres. (Le dépôt distant est au commit d'AVANT tes changements : ce signal prouve la non-régression de l'installation, pas tes ajouts.) |
| 5 | **Le workflow est valide.** Vérifie la syntaxe YAML, et que les versions de la matrice sont exactement celles validées au signal 1. | YAML valide, aucune version non validée dans la matrice. |
| 6 | **Les 136 contrôles passent toujours.** `SPELL_FONTS_DIR=<polices> uv run pytest tests/ -q` | **136 passés, 0 échoué.** |
| 7 | **Le juge de pixels.** Commande dans `docs/chantier/CAHIER_MOTEUR.md`. | `divergences : 0 / 120`. |
| 8 | **HiLite est INTACT.** `git status --short` depuis `/home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles`. | **sortie VIDE.** |
| 9 | **Aucune licence.** `grep -rn "license\|LICENSE\|MIT\|Apache" pyproject.toml .github/ CHANGELOG.md README.md` | Aucune mention de licence ajoutée par toi. |

## FALSIFIE le signal 2

Un `py.typed` posé au mauvais endroit ne sert à rien et ne proteste pas. Retire
la ligne de configuration qui l'embarque, reconstruis la roue, et vérifie qu'il
en est ABSENT. Puis remets en état. Rapporte les deux sorties d'`unzip -l`.

## Règles

- **Aucun commit git**, aucun `git add`, aucun `git tag`, aucun `git push`,
  dans aucun dépôt.
- **Tu n'écris RIEN dans l'arbre HiLite.** Lecture seule.
- Tu ne touches ni à `src/spell/scene/`, ni aux tests existants, ni à
  `_essais/juge_spell.py`.
- Tu n'ajoutes **aucune dépendance** au cœur.
- 4 tentatives maximum sur un oracle qui résiste. Au-delà tu t'ARRÊTES et tu
  rapportes la mesure, sans contourner ni affaiblir l'oracle.
- Commentaires du code en **français** ; README, CHANGELOG et workflow en
  **anglais**.
- **Aucune annonce de performance** nulle part : il n'existe toujours aucun banc.

## Données personnelles — contrainte dure

**Aucun identifiant, chemin, nom de fichier ou texte venant d'un utilisateur de
HiLite** n'entre dans l'arbre, ni dans le CHANGELOG, ni dans le workflow.
Aucune adresse de courriel, aucun jeton. Vérifie :
`grep -rniE "wile3d|corpus|DAESuppy|_essais|/backend/|@gmail|ghp_|gho_"` → 0.

## Livrable

`/home/boj4ck/Bureau/snowball-org/spell/_travail/RAPPORT_PAQUET.md` — signal par
signal avec la **mesure**, le tableau complet de la matrice Python, le résultat
de la falsification, et toute décision prise seul.
