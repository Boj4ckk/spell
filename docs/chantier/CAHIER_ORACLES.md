# Cahier des charges — les ORACLES autonomes de `spell`

`spell` a un moteur vérifié mais **aucun jeu de tests à lui**. Tu portes les
5 suites de contrôles qui ne dépendent pas de l'adaptateur HiLite. Les 10 autres
passent par `parse_scene` et attendent une phase ultérieure.

## Bac à sable — chemins ABSOLUS obligatoires

- source (LECTURE SEULE)  : `/home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles/backend/src/services/edition`
- polices (LECTURE SEULE) : `/home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles/backend/fonts/titles`
- destination             : `/home/boj4ck/Bureau/snowball-org/spell`
- temporaires             : `/home/boj4ck/Bureau/snowball-org/spell/_travail`

Exporte `TMPDIR` vers les temporaires. **N'écris JAMAIS dans `/tmp`.** Jamais de
`..` dans une commande shell : le classificateur résout le relatif contre le
répertoire de la session, pas le tien, et refuse. Un refus n'est **pas** un
échec : corrige le chemin, continue.

## Ce qu'il faut porter

| destination | source | ce qu'il éprouve |
|---|---|---|
| `tests/oracles/test_compositor.py` | `compositor/checks.py` | la composition, le z, les groupes |
| `tests/oracles/test_video.py` | `compositor/video_checks.py` | le décodage, les bornes, `-nostdin` |
| `tests/oracles/test_image.py` | `compositor/image_checks.py` | les images fixes et animées |
| `tests/oracles/test_primitive.py` | `compositor/primitive_checks.py` | les primitives de dessin |
| `tests/oracles/test_encoder.py` | `encoder/checks.py` | l'encodage, la non-régression des planches |

**C'est un PORTAGE, pas une réécriture.** Les assertions, les valeurs
attendues, les commentaires et les messages restent **mot pour mot**. Seuls
changent :

1. les chemins d'import (`services.edition.compositor.X` → `spell.render.X`,
   `...compositor.scene` → `spell.scene`, `...encoder.encoder` → `spell.io`) ;
2. les chemins de fichiers, qui ne doivent plus pointer dans l'arbre HiLite.

### Les chemins de fichiers — le point délicat

Ces suites écrivent des sorties et lisent parfois des références. Tout ce qui
pointait vers `_essais/`, `backend/`, ou un dossier de l'arbre HiLite doit
devenir un chemin DANS `spell`, ou un `tmp_path` de pytest.

Si une suite lit une **référence** (une planche PNG de non-régression, par
exemple) qui n'existe pas dans `spell`, tu as deux choix et tu RAPPORTES celui
que tu prends : la régénérer dans `spell/tests/references/` en vérifiant
qu'elle est identique à celle de HiLite par SHA-256, ou sauter le contrôle avec
un message explicite. Tu ne supprimes jamais une assertion en silence.

### Les polices

Les suites qui rendent du texte ont besoin d'un dossier de polices. Elles le
prennent de `SPELL_FONTS_DIR`. Si la variable est absente, le contrôle se
SAUTE avec un message clair — jamais un échec, jamais un faux vert.

### La forme

Ces suites sont des assertions pures, sans framework, avec une sortie qui
imprime les MESURES. Garde ce style : expose chaque contrôle en fonction
`test_*` pour que `pytest` les voie, mais **ne remplace pas les `assert` par
des fixtures** et ne perds pas les `print` de mesures. Ajoute
`pytest` aux dépendances de développement
(`[dependency-groups] dev = ["pytest>=8"]`).

## Signaux de réussite — tous obligatoires, tous CHIFFRÉS

| # | Mesure | Succès |
|---|--------|--------|
| 1 | **Les 5 suites passent dans `spell`.** `cd /home/boj4ck/Bureau/snowball-org/spell && SPELL_FONTS_DIR=<polices> uv run pytest tests/ -q` | **0 échec.** Donne le compte de tests passés, sautés, échoués. |
| 2 | **Aucun contrôle perdu en route.** Compte les `assert` de chaque suite source et de chaque suite portée. | **Comptes ÉGAUX** suite par suite. Donne le tableau des 5 paires. Un écart est un échec, sauf s'il est justifié et rapporté. |
| 3 | **Le juge de pixels tient toujours.** `_essais/juge_spell.py` à 120 frames (commande dans `CAHIER_MOTEUR.md`). | `divergences : 0 / 120`. |
| 4 | **Aucune dépendance à HiLite.** `grep -rnE "services\.edition\|from config\|buisness\|models\.editor_state\|_essais\|/backend/" src/ tests/` | **0 résultat.** Un commentaire de provenance citant « HiLite » reste permis ; un chemin ou un import, non. |
| 5 | **HiLite est INTACT.** `git status --short` depuis `/home/boj4ck/Bureau/snowball-org/hilite_wksp/fix-argv-subtitles`. | **sortie VIDE.** |
| 6 | **Les 15 suites de HiLite restent vertes.** Depuis son `backend`, `PYTHONPATH=src uv run python -m services.edition.<module>`. | **15 codes à 0.** Donne le tableau. |
| 7 | **`ruff check src/ tests/ --select F,E,B,I`** | aucune erreur. |

## FALSIFIE le signal 1

Un test porté qui ne teste plus rien passe aussi. Pour **chacune** des 5 suites,
casse quelque chose que la suite est censée voir — une constante du moteur, une
borne, un ordre — et vérifie qu'**au moins un test de CETTE suite TOMBE**.
Rapporte, suite par suite, ce que tu as cassé et combien de tests sont tombés.
Puis remets en état et vérifie le retour à 0 échec.

Une suite qui ne tombe sous aucune perturbation n'éprouve rien : tu le
RAPPORTES au lieu de la garder comme un faux vert.

## Règles

- **Aucun commit git**, aucun `git add`, aucun `git checkout`, dans aucun dépôt.
- **Tu n'écris RIEN dans l'arbre HiLite.** Lecture seule, strictement.
- Tu ne modifies pas `_essais/juge_spell.py`.
- Tu ne touches pas à `src/spell/` sauf si un test révèle un VRAI défaut du
  portage — auquel cas tu le RAPPORTES explicitement, avec la mesure.
- 4 tentatives maximum sur un oracle qui résiste. Au-delà tu t'ARRÊTES et tu
  rapportes la mesure, sans contourner ni affaiblir l'oracle.
- Commentaires et docstrings en **français**, denses, expliquant le POURQUOI.

## Données personnelles — contrainte dure

`spell` deviendra public. **Aucun identifiant, chemin, nom de fichier ou texte
venant d'un utilisateur de HiLite n'entre dans l'arbre `spell`**, ni dans un
test, ni dans une référence, ni dans un commentaire. Si une suite source lit un
montage ou un clip d'utilisateur, tu ne le copies pas : tu fabriques une entrée
synthétique équivalente, ou tu sautes le contrôle, et tu le RAPPORTES.

## Livrable

`/home/boj4ck/Bureau/snowball-org/spell/_travail/RAPPORT_ORACLES.md` — signal par
signal avec la **mesure**, le tableau des comptes d'assertions, le résultat des
5 falsifications, et toute décision prise seul.
