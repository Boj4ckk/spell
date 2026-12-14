# Cahier des charges — le CI tombe : `libEGL.so.1` introuvable

Première exécution du CI sur de vrais runners : **les 6 jobs échouent**, tous à
la même ligne, avant même le premier test.

```
tests/test_build.py:14: import spell
src/spell/scene/scene.py:9: import skia
E   ImportError: libEGL.so.1: cannot open shared object file: No such file or directory
Interrupted: 6 errors during collection
```

Ce n'est **pas** un défaut de `spell` : `skia-python` se lie à OpenGL/EGL, que
le poste de développement possède (pilotes graphiques) et qu'un runner
`ubuntu-latest` nu n'a pas. Le CI vient de trouver une dépendance système que
le README ne documente pas — c'est exactement son travail.

Mesuré par `ldd` sur le module skia, hors libc : `skia-python` embarque sa
propre fontconfig, freetype, libpng, zlib et libuuid (noms hachés). Les vraies
dépendances EXTERNES sont :

```
libEGL.so.1          -> libegl1
libGL.so.1           -> libgl1
libGLX.so.0          -> libglx0
libGLdispatch.so.0   -> libglvnd0
libX11.so.6 libxcb.so.1 libXau.so.6 libXdmcp.so.6  -> libx11-6, libxcb1 ...
libexpat.so.1 libz.so.1 libbsd.so.0 libmd.so.0
```

`libegl1` et `libgl1` tirent normalement les autres en dépendances. **À
vérifier, pas à supposer.**

## Bac à sable — chemins ABSOLUS obligatoires

- dépôt       : `/home/boj4ck/Bureau/snowball-org/spell`
- temporaires : `/home/boj4ck/Bureau/snowball-org/spell/_travail`

Exporte `TMPDIR` vers les temporaires. **N'écris JAMAIS dans `/tmp`.** Jamais de
`..` dans une commande shell : le classificateur résout le relatif contre le
répertoire de la session, pas le tien, et refuse. Un refus n'est pas un échec :
corrige le chemin, continue.

## La méthode : REPRODUIS avant de corriger

`docker` est utilisable sur cette machine. Tu ne peux pas pousser, donc tu ne
peux pas relancer le CI — mais tu peux reproduire son environnement, et c'est
une preuve plus forte qu'un correctif supposé.

1. **Relève l'image réelle du runner** dans le journal du job qui a échoué
   (`gh api repos/Boj4ckk/spell/actions/jobs/<id>/logs --allow-escape-sequences`),
   plutôt que de supposer qu'`ubuntu-latest` vaut telle version.
2. **Reproduis l'échec** dans un conteneur de cette image, monté en lecture
   seule sur le dépôt : installe `uv`, ffmpeg, les polices, lance la suite.
   Tu dois voir **le même `ImportError` sur `libEGL.so.1`**. Sans cette étape,
   tu corriges à l'aveugle.
3. **Trouve le jeu MINIMAL de paquets** qui fait passer la suite. Pars de
   `libegl1 libgl1` et vérifie par `ldd` dans le conteneur qu'aucune
   bibliothèque ne manque plus (`ldd ... | grep "not found"` doit être vide).
   N'ajoute pas un paquet « au cas où » : chaque ligne d'un CI se paie en
   minutes à chaque exécution.
4. **Puis** corrige le workflow et le README.

## Ce qu'il faut corriger

1. **`.github/workflows/tests.yml`** — les paquets système dans les **deux**
   jobs, dans l'étape `apt-get` existante (une seule invocation, pas deux).
   Commente **pourquoi** ils sont là : `skia-python` se lie à EGL/GL, et
   l'erreur arrive à l'import, pas au rendu — donc avant le moindre test.
2. **`README.md`, section Requirements** — les bibliothèques système à côté de
   ffmpeg. Un utilisateur en conteneur minimal ou sur un serveur sans affichage
   heurtera exactement ce mur, et le README est le seul endroit où il
   regardera. Donne la ligne `apt-get` pour Debian/Ubuntu et dis que le nom des
   paquets diffère ailleurs.
3. **Les actions** — le journal avertit : « Node.js 20 is deprecated » pour
   `actions/checkout@v4` et `astral-sh/setup-uv@v5`. Monte-les aux versions
   majeures qui tournent sur Node 24. **Vérifie que ces versions existent**
   (`gh api repos/actions/checkout/releases/latest`) au lieu d'incrémenter au
   hasard.

Tu ne touches à **rien d'autre** : ni `src/`, ni `tests/`, ni `pyproject.toml`.

## Signaux de réussite — tous obligatoires, tous CHIFFRÉS

| # | Mesure | Succès |
|---|--------|--------|
| 1 | **L'échec est REPRODUIT.** Conteneur de l'image du runner, SANS les nouveaux paquets. | Le même `ImportError: libEGL.so.1`. Colle la ligne. Sans cette reproduction, les autres signaux ne valent rien. |
| 2 | **Le correctif est PROUVÉ dans le conteneur.** Même conteneur, AVEC les paquets, polices montées. | **136 passés, 0 sauté, 0 échoué.** Donne la ligne de résumé de pytest. |
| 3 | **Le jeu de paquets est MINIMAL.** Pour chaque paquet ajouté, retire-le seul et relance. | Chacun fait TOMBER la suite. Donne le tableau paquet → ce qui casse. Un paquet dont le retrait ne casse rien ne doit PAS être dans le workflow. |
| 4 | **Plus aucune bibliothèque manquante.** Dans le conteneur corrigé, `ldd` sur le module skia. | `grep "not found"` rend **0 ligne**. |
| 5 | **Le job sans polices aussi.** Même conteneur corrigé, SANS `SPELL_FONTS_DIR`. | **83 passés, 53 sautés, 0 échoué.** |
| 6 | **Le YAML est valide** et les versions d'actions existent réellement. | YAML valide ; donne la version retenue de chaque action et la preuve qu'elle existe. |
| 7 | **Rien n'a bougé en local.** `SPELL_FONTS_DIR=<polices> uv run pytest tests/ -q` depuis le dépôt. | **136 passés, 0 échoué.** |
| 8 | **HiLite est INTACT.** `git status --short` depuis `/home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles`. | **sortie VIDE.** |

## Règles

- **Aucun commit git**, aucun tag, aucun push, dans aucun dépôt.
- **Tu n'écris RIEN dans l'arbre HiLite.** Lecture seule.
- Le dépôt est monté en LECTURE SEULE dans le conteneur : tu ne laisses rien
  traîner dedans, et les sorties du conteneur vont dans `_travail/`.
- Tu n'ajoutes aucune dépendance Python, aucun secret, aucune licence.
- 4 tentatives maximum sur un oracle qui résiste. Au-delà tu t'ARRÊTES et tu
  rapportes la mesure, sans contourner ni affaiblir l'oracle.
- Commentaires du code en **français** ; README et workflow en **anglais**.

## Livrable

`/home/boj4ck/Bureau/snowball-org/spell/_travail/RAPPORT_CI_EGL.md` — signal par
signal avec la **mesure**, la ligne d'erreur reproduite, le tableau du signal 3,
et la liste exacte des fichiers touchés.
