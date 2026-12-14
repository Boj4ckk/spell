"""Décodeurs — les pixels d'une source à un instant donné.

Ce module porte DEUX décodeurs, un par nature de source. Le premier, `VideoDecoder`,
ouvre un processus ffmpeg et lit un flux séquentiel ; c'est lui que ce préambule
décrit, parce qu'il est compliqué pour la bonne raison qu'il l'est. Le second,
`ImageDecoder` (plus bas), s'appuie sur le `Codec` de Skia et tient en beaucoup
moins de code : Skia donne les durées, remonte la disposition, et décode en
mémoire. Les deux partagent le même vocabulaire — `instants`, `index_at`,
`image_at`, `image` — pour qu'un lecteur n'ait rien à réapprendre en passant de
l'un à l'autre.

Un décodeur vidéo, donc, par SOURCE, qui garde un processus ffmpeg ouvert et lit
le flux séquentiellement. C'est la seule forme viable : une invocation d'ffmpeg par
frame serait correcte et inexploitable — démarrage de processus, repositionnement
et décodage pour chaque image, là où un parcours de timeline demande justement
les frames dans l'ordre.

D'où la contrainte qui façonne tout le module : `render_frame` est un accès
DIRECT par contrat (les contrôles s'en servent dans le désordre) alors que
`frames` parcourt dans l'ORDRE. Un décodeur séquentiel doit donc servir les
deux, et c'est son ÉTAT — l'index que le processus livrera ensuite — qui fait
le pont. Trois régimes, du moins cher au plus cher :

    la frame demandée est celle déjà rendue  → le souvenir, aucune lecture
    c'est la suivante du flux                → une lecture, le cas du parcours
    elle est un peu plus loin                → lecture-et-rejet jusqu'à elle
    elle est loin devant, ou en arrière      → repositionnement du processus

Le décodeur ne COMPTE pas les frames, il LIT leur heure. À l'ouverture d'une
source, un balayage du conteneur bâtit un INDEX : une entrée par image, son
instant de présentation, et si c'est une image-clé. Traduire un instant en
image devient alors une recherche dichotomique dans cet index, et non plus un
`floor(temps × fps)` qui ne vaut que si l'image `k` s'affiche à `k / fps`.

C'est le passage du mode « approximate » au mode « exact » de TorchCodec :
l'estimation de cadence que porte le conteneur cesse de servir d'horloge. Une
source à cadence VARIABLE — un enregistrement d'écran, un jeu en pause, un
capteur de téléphone en basse lumière — n'émet une image que quand la scène
change, et sur elle l'ancien calcul dérivait SILENCIEUSEMENT : les images se
décodaient bien, les couleurs étaient justes, rien ne levait, l'image était
simplement la mauvaise. Mesuré, sur une source à 13 images par seconde dont le
conteneur annonce 30 : à 0,30 s l'ancien calcul rendait l'image de 0,867 s.

L'index paie aussi le positionnement. Il porte les images-clés, donc on sait
d'où un repositionnement ferait repartir ffmpeg, et donc ce qu'il coûterait :
l'arbitrage « lire vers l'avant ou repositionner » devient une comparaison de
deux coûts mesurés (voir `_vaut_un_saut`) là où un seuil de distance unique
ignorait le creux à redécoder.

Le format est `bgr0`, le MÊME que celui où l'encodeur pousse ses frames et que
celui des surfaces Skia (`kBGRA_8888`, 4ᵉ octet de remplissage). Même format
des deux côtés : rien à convertir, aucune permutation rouge/bleu à rater, et
l'aller-retour d'une frame non redimensionnée est bit-exact par construction.

Les contrôles :

    cd backend && PYTHONPATH=src uv run python -m spell.render.video_checks
"""

import atexit
import bisect
import json
import subprocess
from typing import Optional

import skia

# Le format du tube de décodage. Identique à `encoder.PIXEL_FORMAT` — et
# dupliqué à dessein plutôt qu'importé : le compositeur ne connaît PAS
# l'encodeur (`architecture.json` ne lui en donne pas le droit, le sens de
# dépendance est encoder → compositor), et le nom d'un format de pixels est une
# constante de ffmpeg, pas une décision que l'un des deux prendrait pour l'autre.
PIXEL_FORMAT = "bgr0"
BYTES_PER_PIXEL = 4

# Les trois coûts qui arbitrent « lire vers l'avant » contre « repositionner »,
# en millisecondes. Seuls leurs RAPPORTS comptent, l'unité s'annule.
#
# L'index remplace ici un seuil de DISTANCE par un modèle de coût, parce que la
# distance ne disait pas le prix d'un repositionnement : `-ss` ne fait pas
# sauter ffmpeg sur la frame voulue, il le fait repartir de l'image-CLÉ qui la
# précède puis décoder jusqu'à elle. Un saut a donc deux prix, un fixe et un
# proportionnel au creux qui sépare cette image-clé de la cible — et c'est
# l'index, seul, qui sait où sont les images-clés.
#
# Mesuré sur `wile3d_5/source.mp4` (H.264 1080p, 30 i/s, images-clés tous les
# 250 frames), médianes de 5 passes après rodage :
#
#   rejet par le TUBE        25/50/100/200 frames → 121/212/396/771 ms
#                            soit 3,7 ms par frame franchie
#   repositionnement         image-clé +25/+50/+100/+200/+240 frames
#                            → 210/247/287/372/397 ms
#                            soit 190 ms fixes + 0,87 ms par frame
#
# Le fait saillant, et ce que le seuil fixe ignorait : un rejet INTERNE à
# ffmpeg coûte 4 fois moins qu'un rejet par le tube (0,87 contre 3,7 ms),
# parce qu'il ne paie ni la conversion en rawvideo, ni les 8,3 Mo qui
# traversent le tube, ni notre lecture. Autrement dit « il n'y a pas
# d'image-clé entre nous et la cible, donc lire vers l'avant est forcément
# bon » est FAUX : mesuré, lire 200 frames coûte 771 ms là où repositionner en
# redécodant 230 frames en interne n'en coûte que 390.
#
# Le parcours de timeline, lui, ne dépend d'aucun de ces réglages : il demande
# toujours la frame suivante, donc l'écart est nul et il prend le chemin rapide
# quelles que soient les valeurs ici.
COUT_DEMARRAGE = 190.0
COUT_REJET_TUBE = 3.7
COUT_REJET_INTERNE = 0.87

# La tolérance de la recherche d'instant, et c'est le piège de l'index : un
# conteneur QUANTIFIE ses horodatages sur son `time_base`, alors que l'instant
# qu'on lui présente vient, lui, d'une division exacte.
#
# Mesuré : le Matroska de nos mires de contrôle a un pas de 1 ms, donc l'image
# 2 d'une source à 30 i/s y est datée 0,067 s quand la timeline demande
# 2/30 = 0,066667 s. Une comparaison nue rendrait l'image 1 — un décalage d'une
# frame sur une source parfaitement régulière, soit exactement la panne que
# l'index est censé supprimer.
#
# L'horodatage stocké étant l'ARRONDI de l'instant réel, l'écart ne dépasse
# jamais un DEMI-pas de `time_base` : c'est la tolérance juste, et elle ne peut
# pas atteindre l'image suivante tant qu'un intervalle d'image dépasse un pas
# de `time_base` — vrai en deçà de 1000 i/s pour un pas en millisecondes.
#
# Le plancher ci-dessous couvre le cas inverse, un `time_base` si fin que le
# demi-pas s'efface devant le flottant : `temps` arrive d'une division
# (`k / fps`) et peut se présenter un milliardième sous la borne qu'il vaut
# mathématiquement.
TOLERANCE_MIN = 1e-6


class DecoderError(RuntimeError):
    """Un échec de décodage, qui NOMME la source et ce qu'on lui demandait.

    Elle existe pour que l'échec soit bruyant : un décodage court ne lève pas
    de lui-même, ffmpeg rend simplement moins d'octets, et un tampon à moitié
    rempli passerait pour une image — noire sur sa moitié basse.
    """


def _fraction(texte: str) -> float:
    """``"30/1"``, ``"1/15360"`` → le flottant. Les rationnels d'ffprobe."""
    num, den = (int(n) for n in texte.split("/"))
    return num / den


def _marque(paquet: dict) -> Optional[int]:
    """L'horodatage d'un paquet, en unités de `time_base` : son pts, ou son dts.

    Le repli sur le dts est un CHOIX, pour les conteneurs qui laissent le pts
    absent ou à `N/A`. Les deux ne sont pas équivalents — le dts ordonne le
    DÉCODAGE, pas la présentation — mais l'un des deux est toujours là, et un
    flux sans images B les voit coïncider, tandis qu'un flux qui en a porte
    forcément des pts puisque c'est le seul moyen de les remettre en ordre.
    Reconstruire `k / fps` à la place serait remettre le défaut qu'on corrige,
    et en silence : c'est pour ça qu'on préfère le dts, puis l'échec bruyant.
    """
    for champ in ("pts", "dts"):
        valeur = paquet.get(champ)
        if valeur not in (None, "N/A"):
            return int(valeur)
    return None


def _index(paquets: list[dict], tick: float, path: str) -> tuple[list[float], list[int]]:
    """L'index : les instants de présentation TRIÉS, et les rangs des images-clés.

    LE TRI EST OBLIGATOIRE, et c'est le piège central du module. Un
    démultiplexeur rend les paquets en ordre de DÉCODAGE, pas de présentation :
    une image B se décode après l'image qu'elle précède à l'écran. Mesuré sur
    une source H.264 réelle, le deuxième paquet du flux porte l'instant du
    troisième — l'index brut n'est PAS trié. L'oublier ne casse rien de
    visible : la recherche rendrait une image voisine, qui se décode
    parfaitement et dont les couleurs sont justes.

    Les instants se calculent depuis l'horodatage ENTIER du conteneur et son
    `time_base`, jamais depuis le `pts_time` que ffprobe imprime : celui-ci est
    arrondi à la microseconde, et on perdrait pour rien de la précision sur une
    grandeur qui, elle, est exacte.

    Les rangs d'images-clés sont relevés APRÈS le tri, donc ce sont bien des
    rangs de présentation — les seuls avec lesquels `_vaut_un_saut` puisse
    comparer une position de lecture.
    """
    horloge = []
    for rang, paquet in enumerate(paquets):
        marque = _marque(paquet)
        if marque is None:
            raise DecoderError(
                f"{path} : le paquet {rang} n'a ni pts ni dts — conteneur sans "
                "horodatage, le décodeur ne peut pas situer ses images dans le "
                "temps (et les compter serait rouvrir le défaut qu'il corrige)"
            )
        horloge.append((marque, "K" in paquet.get("flags", "")))
    horloge.sort()
    return (
        [marque * tick for marque, _ in horloge],
        [rang for rang, (_, cle) in enumerate(horloge) if cle],
    )


def _sonde(path: str) -> dict:
    """Ce dont le décodeur a besoin : taille, cadence, et l'INDEX des images.

    La taille est indispensable parce que du rawvideo n'a pas d'en-tête : c'est
    à nous de savoir combien d'octets fait une frame. La cadence ne sert plus à
    situer les images dans le temps — c'est le rôle de l'index — mais elle
    reste la description que le conteneur donne de lui-même, et les contrôles
    la lisent.

    Le balayage des paquets et la lecture de l'en-tête tiennent dans UN seul
    ffprobe : deux processus paieraient deux démarrages pour une lecture qui,
    elle, est quasi gratuite. Mesuré sur `wile3d_5/source.mp4` (46 s, 1380
    images) : 0,067 s. La même table obtenue en DÉCODANT les images coûterait
    7,4 s, soit 114 fois plus — `-show_entries packet=…` démultiplexe, il lit
    les en-têtes de paquets et jamais leur contenu.

    Le compte de frames n'a plus besoin de repli : `nb_frames` est absent d'un
    flux ffv1 en Matroska (vérifié) alors que c'est le conteneur de nos mires,
    et le déduire de la durée était une approximation. L'index les compte pour
    de vrai — vérifié, 1380 paquets pour les 1380 frames annoncées.
    """
    lu = json.loads(subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,time_base:packet=pts,dts,flags",
            "-of", "json",
            path,
        ],
        capture_output=True, check=True,
    ).stdout)
    if not lu.get("streams"):
        raise DecoderError(f"{path} : aucun flux vidéo")
    flux = lu["streams"][0]
    tick = _fraction(flux["time_base"])
    pts, cles = _index(lu.get("packets", []), tick, path)
    if not pts:
        raise DecoderError(f"{path} : flux vidéo sans aucun paquet — source vide ?")
    return {
        "width": int(flux["width"]),
        "height": int(flux["height"]),
        "fps": _fraction(flux["r_frame_rate"]),
        "pts": pts,
        "cles": cles,
        "tick": tick,
    }


class VideoDecoder:
    """Un processus ffmpeg ouvert sur une source, et le souvenir de sa position.

    L'état utile est `_suivant` : l'index de la frame que le processus livrera
    à la prochaine lecture. C'est lui qui permet de distinguer « la frame
    demandée est la suivante » (le parcours de timeline, une lecture) de « elle
    est ailleurs » (l'accès direct, un repositionnement) — et donc de servir
    les deux contrats avec un seul décodeur séquentiel.

    L'autre état est l'INDEX, bâti une fois à l'ouverture et jamais modifié :
    `_pts`, l'instant de présentation de chaque image en ordre de présentation,
    et `_cles` les rangs de celles qui sont des images-clés. Il pèse peu — deux
    listes pour les 1380 images d'une source de 46 s, mesuré à une vingtaine de
    kilo-octets — et c'est lui qui répond aux deux seules questions que le
    décodeur se pose : quelle image à tel instant, et faut-il repositionner.
    """

    def __init__(self, path: str):
        self.path = str(path)
        infos = _sonde(self.path)
        self.width = infos["width"]
        self.height = infos["height"]
        self.fps = infos["fps"]
        self._pts = infos["pts"]
        self._cles = infos["cles"]
        self.frames = len(self._pts)
        self._tolerance = max(TOLERANCE_MIN, infos["tick"] / 2)
        # Un tampon unique, réutilisé à chaque lecture : une frame 1080p pèse
        # 8,3 Mo, en rallouer une par frame ferait travailler l'allocateur pour
        # rien. Le réutiliser est sûr parce que `skia.Image.frombytes` COPIE par
        # défaut — mesuré : muter le tampon après coup ne change pas l'image,
        # alors qu'avec `copy=False` elle suivrait la mutation.
        self._taille = self.width * self.height * BYTES_PER_PIXEL
        self._tampon = bytearray(self._taille)
        # L'octet de remplissage à forcer, prémâché une fois (voir `_lit`).
        self._opaque = b"\xff" * (self.width * self.height)
        self._proc: Optional[subprocess.Popen] = None
        self._suivant = 0
        # Le souvenir de la dernière frame rendue, pour que deux demandes
        # identiques ne coûtent qu'une lecture — le cas de plusieurs calques
        # vidéo sur la même source, et celui d'un contrôle qui redemande.
        self._index = -1
        self._image: Optional[skia.Image] = None

    # ── la position dans le temps ───────────────────────────────────────────

    @property
    def instants(self) -> list[float]:
        """Les instants de présentation des frames, en ORDRE. Une copie.

        Exposé parce que l'ordre de cette liste est l'invariant central du
        module — un démultiplexeur rend les paquets en ordre de décodage — et
        qu'un contrôle ne peut pas le vérifier sans la voir. Une copie, pour
        qu'un lecteur ne puisse pas désordonner l'index qu'il inspecte.
        """
        return list(self._pts)

    def index_at(self, temps: float) -> int:
        """L'index de la frame source visible à l'instant `temps` de la source.

        Une recherche DICHOTOMIQUE dans l'index : la frame visible est la
        dernière dont l'instant de présentation ne dépasse pas `temps`. C'est
        la définition même d'un horodatage de présentation — la frame `k` tient
        l'écran de son instant jusqu'à celui de la frame `k + 1` — et elle ne
        suppose rien de la cadence. Une source à cadence variable n'est plus un
        cas particulier, une source à cadence constante n'en est plus qu'un cas
        trivial.

        L'ancien calcul, `floor(temps × fps)`, n'était juste que si la frame
        `k` s'affichait à `k / fps`, et sur une source à cadence variable il
        dérivait SILENCIEUSEMENT. Mesuré, sur un fichier de 13 images pour une
        seconde dont le conteneur annonce pourtant 30 i/s : à 0,30 s il
        réclamait la frame 9 — celle de 0,867 s — au lieu de la frame 4, soit
        0,73 s d'avance ; et à 0,50 s il réclamait la frame 15 d'un fichier qui
        n'en a que 13.

        Borné aux frames qui existent : au-delà de la fin la source GÈLE sur sa
        dernière image. C'est le comportement le moins surprenant pour un
        montage dont un calque dépasse la source — un trou noir serait pris pour
        un bug de rendu, et boucler est hors périmètre.
        """
        index = bisect.bisect_right(self._pts, temps + self._tolerance) - 1
        return max(0, min(index, self.frames - 1))

    def image_at(self, temps: float) -> skia.Image:
        """La frame visible à l'instant `temps` de la source."""
        return self.image(self.index_at(temps))

    # ── le flux ─────────────────────────────────────────────────────────────

    def _demarre(self, index: int) -> None:
        """(Re)lance ffmpeg positionné pour livrer `index` en premier.

        `-ss` AVANT `-i` : c'est le repositionnement d'ENTRÉE, qui saute
        directement à l'image-clé utile au lieu de décoder toute la source
        depuis le début pour en jeter l'essentiel. ffmpeg 6 le rend exact, il
        décode et rejette lui-même de l'image-clé jusqu'à l'instant demandé.

        La cible est le MILIEU entre l'instant de la frame voulue et celui de
        celle qui la précède. Mesuré sur ffmpeg 6.1.1 : `-ss` en entrée rend la
        première frame dont l'horodatage est >= à l'instant demandé. Viser
        l'horodatage même tomberait pile sur la bonne frame, mais au bord, et un
        instant arrondi d'un cheveu au-dessus livrerait `index + 1` — le
        décalage d'une frame qu'on ne voit pas sur de la vraie image. Le milieu
        met la moitié d'un intervalle de marge de chaque côté.

        L'index donne cet intervalle pour de VRAI, là où l'ancien demi-pas
        `(index - 0.5) / fps` le supposait constant : sur une source à cadence
        variable, viser ce demi-pas pouvait tomber plusieurs frames à côté — et
        sur un fichier dont l'écart d'images dépasse le pas annoncé, retomber
        avant la frame précédente, donc livrer la mauvaise.

        Arguments en LISTE, jamais `shell=True` : un chemin de source qui
        contient une espace ou un point-virgule ne doit pas pouvoir être
        réinterprété par un shell.
        """
        self.close()
        depart = max(0.0, (
            self._pts[0] if index == 0
            else (self._pts[index - 1] + self._pts[index]) / 2
        ))
        self._proc = subprocess.Popen(
            [
                # `-nostdin` n'est pas une précaution, c'est une NÉCESSITÉ.
                # Sans lui ffmpeg hérite du stdin du parent et le lit pour ses
                # commandes clavier : un octet `q` qui s'y trouve le fait
                # quitter sur-le-champ. Le flux se ferme alors en plein milieu,
                # `_remplit` voit une fin de flux et `_lit` accuse la source
                # d'être illisible. Mesuré sur une source de 1673 frames :
                # stdin vide 1673, stdin portant un « q » 1017 (TRONQUÉ sans un
                # mot), avec `-nostdin` 1673. Et c'est précisément le
                # `stderr=DEVNULL` ci-dessous qui rend ce défaut invisible : le
                # vrai motif de l'arrêt est jeté, il ne reste aucune trace. En
                # service, le stdin du processus de rendu peut porter n'importe
                # quoi.
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-ss", f"{depart:.6f}",
                "-i", self.path,
                "-an",  # l'audio est hors périmètre, et le décoder coûterait
                # Le tube doit livrer les frames de la SOURCE, une pour une et
                # dans l'ordre de présentation — rien d'autre ne ferait
                # correspondre la n-ième lecture au rang n de l'index.
                #
                # Or ce n'est PAS le comportement par défaut d'ffmpeg : en mode
                # `auto`, il rend une sortie à cadence CONSTANTE, et pour y
                # arriver il DUPLIQUE et JETTE des frames. Mesuré sur la mire à
                # cadence variable : le tube rendait la frame de 0,133 s six
                # fois de suite pour remplir le trou jusqu'à 0,400 s, si bien
                # qu'un index pourtant juste lisait quand même la mauvaise
                # image. `passthrough` enlève cette conversion.
                #
                # Ce n'est pas une normalisation de plus, c'est la SUPPRESSION
                # de celle que ffmpeg faisait dans notre dos ; sur une source à
                # cadence constante elle était l'identité, ce qui explique
                # qu'elle n'ait jamais été vue.
                "-fps_mode", "passthrough",
                "-f", "rawvideo",
                "-pix_fmt", PIXEL_FORMAT,
                "-",
            ],
            stdout=subprocess.PIPE,
            # Le stderr part au néant parce que le processus VIT pendant tout le
            # parcours : un tube d'erreur que personne ne vide pendant ce
            # temps-là finirait par se remplir et bloquerait ffmpeg. Le
            # diagnostic ne se perd pas pour autant — une source illisible rend
            # zéro octet, et `_lit` lève alors en nommant la source.
            stderr=subprocess.DEVNULL,
        )
        self._suivant = index

    def _remplit(self) -> bool:
        """Lit UNE frame entière dans le tampon. Faux à la fin du flux.

        La boucle est obligatoire : un tube ne garantit pas de rendre tout ce
        qu'on lui demande d'un coup, et se contenter du premier `readinto`
        laisserait le bas de l'image sur les octets de la frame précédente.
        """
        vue = memoryview(self._tampon)
        pos = 0
        while pos < self._taille:
            lu = self._proc.stdout.readinto(vue[pos:])
            if not lu:
                return False
            pos += lu
        self._suivant += 1
        return True

    def _lit(self, index: int) -> skia.Image:
        """Lit la frame `index`, qui doit être celle que le flux livre ensuite."""
        if not self._remplit():
            raise DecoderError(
                f"{self.path} : fin de flux à la frame {index} "
                f"(source annoncée à {self.frames} frames) — source illisible ?"
            )
        # Le 4ᵉ octet de `bgr0` est du REMPLISSAGE — le format le dit dans son
        # nom — et ffmpeg n'en garantit donc pas la valeur : mesuré à 0xFF sur
        # un décodage H.264 et sur lavfi, mais à 0x00 sur un ffv1, pour une
        # image aussi opaque. Or Skia n'a pas de `kBGR_888x` : il faut bien lui
        # annoncer un alpha, et un remplissage à 0 le ferait lire comme
        # « transparent ». On le force donc à 255 avant de construire l'image.
        #
        # Ce n'est pas une précaution de principe, c'est le piège le plus
        # coûteux du module, et il est SILENCIEUX dans les deux sens : avec
        # `kPremul` et un remplissage nul, une image posée sans redimensionner
        # garde quand même ses couleurs (src-over sur du noir rend
        # `src + dst×(1−0)`, soit la couleur intacte) alors que la même image
        # redimensionnée part en noir. Autrement dit le défaut se cache
        # exactement sur le chemin qu'un contrôle d'aller-retour emprunte.
        #
        # L'affectation par tranche pas-de-4 est une boucle en C : 0,71 ms sur
        # une frame 1080p, contre ~5 ms pour la décoder.
        self._tampon[3::BYTES_PER_PIXEL] = self._opaque
        # `kPremul_AlphaType` : l'alpha valant désormais 255 partout,
        # prémultiplié et non-prémultiplié coïncident, et c'est l'alpha-type
        # natif des surfaces Skia — le composite n'a donc rien à convertir.
        self._index = index
        self._image = skia.Image.frombytes(
            bytes(self._tampon),
            (self.width, self.height),
            skia.kBGRA_8888_ColorType,
            skia.kPremul_AlphaType,
        )
        return self._image

    def _cle_de_depart(self, index: int) -> int:
        """L'image-clé d'où un repositionnement sur `index` ferait repartir ffmpeg.

        STRICTEMENT avant `index`, et c'est une conséquence mesurée de la visée
        de `_demarre` : elle cible un instant situé entre `index - 1` et
        `index`, donc la dernière image-clé dont l'horodatage ne dépasse pas
        cette cible est forcément d'un rang inférieur à `index`. Même quand
        `index` EST une image-clé : vérifié, viser la frame 250 — une image-clé
        — fait repartir ffmpeg de la frame 0 et coûte 472 ms, contre 210 ms pour
        viser la frame 275.

        Aucune image-clé relevée — un conteneur qui n'en marque aucune — fait
        répondre 0, c'est-à-dire « le saut redécoderait tout depuis le début ».
        C'est la réponse prudente : elle décourage le repositionnement, qui est
        le choix qu'on ne sait pas chiffrer.
        """
        rang = bisect.bisect_right(self._cles, index - 1) - 1
        return self._cles[rang] if rang >= 0 else 0

    def _vaut_un_saut(self, index: int) -> bool:
        """Repositionner vers `index` coûte-t-il moins cher que d'y lire ?

        Les deux branches de l'arbitrage, chiffrées (voir les constantes de coût
        en tête de module) :

            lire vers l'avant   les frames qui nous séparent de la cible,
                                rejetées une à une À TRAVERS LE TUBE
            repositionner       un démarrage de processus, plus les frames qui
                                séparent l'image-clé de départ de la cible,
                                rejetées À L'INTÉRIEUR d'ffmpeg — quatre fois
                                moins cher par frame

        C'est l'apport de l'index au positionnement : sans lui on ne connaissait
        que la distance à la cible, donc on comparait un seuil unique à une
        grandeur qui ne disait rien du creux à redécoder. Mesuré sur la source
        réelle, l'ancien seuil de 72 frames se trompait dans les deux sens — il
        repositionnait à 80 frames de distance quand l'image-clé était 230
        frames derrière (389 ms contre 298 ms à lire), et il lisait à 70 frames
        quand l'image-clé était juste là.
        """
        return (
            COUT_DEMARRAGE
            + COUT_REJET_INTERNE * (index - self._cle_de_depart(index))
            < COUT_REJET_TUBE * (index - self._suivant)
        )

    def image(self, index: int) -> skia.Image:
        """La frame `index` de la source, en `bgr0` et à sa taille native.

        Le choix du régime se lit ici, et c'est tout l'intérêt du module : la
        même méthode sert le parcours dans l'ordre et l'accès direct, sans que
        l'appelant ait à dire lequel il fait.
        """
        index = max(0, min(index, self.frames - 1))
        if index == self._index and self._image is not None:
            return self._image
        if (
            self._proc is None
            # En arrière : un flux ne revient pas, il n'y a pas à arbitrer.
            or index < self._suivant
            # Devant : seulement si le saut est le moins cher (ci-dessus).
            or self._vaut_un_saut(index)
        ):
            self._demarre(index)
        while self._suivant < index:
            # Un peu plus loin : décoder-et-jeter reste moins cher qu'un
            # redémarrage, et c'est ce qui rattrape un trou de quelques frames
            # sans casser la séquentialité.
            if not self._remplit():
                raise DecoderError(
                    f"{self.path} : fin de flux en avançant vers la frame {index}"
                )
        return self._lit(index)

    def close(self) -> None:
        """Termine le processus ffmpeg, s'il y en a un.

        Fermer le tube de sortie AVANT d'attendre : ffmpeg écrit dedans en
        continu, donc il dort probablement sur une écriture bloquée. Le `wait`
        seul attendrait qu'il finisse de décoder toute la source, et `terminate`
        sans fermeture laisserait le tube ouvert dans ce processus-ci.
        """
        proc, self._proc = self._proc, None
        if proc is None:
            return
        proc.stdout.close()
        proc.terminate()
        proc.wait()
        # Le souvenir meurt avec le processus : une image servie depuis un flux
        # refermé serait un mensonge sur l'état du décodeur, et c'est exactement
        # ce que le contrôle « séquentiel contre désordonné » cherche à attraper.
        self._index = -1
        self._image = None


# ── l'image, fixe et animée ─────────────────────────────────────────────────
#
# Une image ne se décode pas comme une vidéo, et la différence tient en une
# phrase : Skia sait tout faire. `Codec` expose le nombre d'images, la durée de
# chacune et leur chaîne de dépendances ; il remonte lui-même la mise en
# disposition (l'image `k` posée sur `k-1`, effacée ou non selon son
# `fDisposalMethod`), donc il n'y a AUCUN code de disposition GIF à écrire — le
# piège classique du format est déjà traité. Il n'y a ni source à sonder, ni
# images à réordonner, ni sous-processus à tenir : le décodeur vidéo, à côté,
# paraît compliqué pour la bonne raison qu'il l'est.

# Le plancher et le bruit des durées d'image, en millisecondes. Toute durée ≤ 10
# ms devient 100 ms. C'est la convention des navigateurs — née d'Internet
# Explorer, et adossée à aucune spec : la spec WebP dit explicitement
# « implementation-defined » —, et notre référence de conformité est l'aperçu,
# qui est un navigateur. Sans ce bornage : deux entrées identiques dans
# `instants` rendent une image INVISIBLE (on passe de l'une à l'autre au même
# instant), et un GIF à délais tous nuls donne `tour = 0`, donc un modulo par
# zéro.
DUREE_BRUIT_MS = 10.0
DUREE_PLANCHER_MS = 100.0

# Le pas d'horodatage d'une durée d'image : elle est donnée en millisecondes
# entières. La tolérance de la recherche en découle comme celle de la vidéo
# découle du `time_base` : la moitié du pas, parce que l'instant demandé vient
# d'une division et peut se présenter un cheveu sous la borne qu'il vaut.
TICK_MS = 1.0


class ImageError(RuntimeError):
    """Un échec d'ouverture d'image, qui NOMME la source et ce qu'on voulait.

    Elle existe pour que l'échec soit bruyant : `Codec.MakeFromData` rend `None`
    pour un format qu'il ne connaît pas, et un `None` propagé lèverait plus loin,
    loin du fichier qui a menti.
    """


def _instants_cumules(durees: list[float]) -> list[float]:
    """Les instants de présentation : la somme cumulée des durées, en secondes.

    L'image `k` est visible de son instant jusqu'à celui de `k+1`, donc son
    instant est la somme des durées des images qui la précèdent — la première
    commence à zéro. C'est la même définition que l'index du décodeur vidéo,
    sauf que les durées viennent du fichier au lieu d'être lues paquet par
    paquet, et qu'elles sortent déjà en ordre de présentation : rien à trier.
    """
    instants = [0.0]
    for duree in durees[:-1]:
        instants.append(instants[-1] + duree / 1000.0)
    return instants


class ImageDecoder:
    """Le codec Skia d'une image, et les instants de ses images.

    Le miroir du `VideoDecoder` en plus simple : pas de sonde (le codec donne
    ses durées), pas de tri (les images sortent en ordre), pas de tube (Skia
    décode en mémoire), et la disposition composée par Skia seul. Il n'y a donc
    ici ni `_suivant`, ni arbitrage de repositionnement, ni tampon de tube.
    """

    def __init__(self, path: str):
        self.path = str(path)
        # LE PIÈGE QUI SEGFAULTE, et il est invisible en test court : `Codec` ne
        # retient PAS son `Data`. `MakeFromData(MakeFromFileName(f))` fabrique un
        # Data TEMPORAIRE que rien ne garde ; le codec n'en porte qu'un pointeur
        # nu, et `getPixels` déréférence de la mémoire libérée dès qu'un
        # `gc.collect()` est passé — mesuré, EXIT=139 (SIGSEGV), sur un rendu
        # long. Le Data est donc un ATTRIBUT D'INSTANCE, jamais une variable
        # locale : ne pas « simplifier » cet attribut en temporaire.
        self._data = skia.Data.MakeFromFileName(self.path)
        if self._data is None or self._data.isEmpty():
            raise ImageError(f"{self.path} : fichier introuvable ou vide")
        self._codec = skia.Codec.MakeFromData(self._data)
        if self._codec is None:
            raise ImageError(f"{self.path} : format d'image non reconnu")
        # `getInfo()` et non `imageInfo()` : ce dernier n'existe pas et lève.
        # `width()`/`height()` sont des MÉTHODES, pas des attributs.
        self._info = self._codec.getInfo()
        self.width = self._info.width()
        self.height = self._info.height()
        self._origine = self._codec.getOrigin()
        self._durees = self._durees_bornees()
        self._instants = _instants_cumules(self._durees)
        # La durée totale d'un cycle, qui sert de période au modulo de `loop`.
        # Le bornage des durées est ce qui garantit qu'elle n'est JAMAIS nulle :
        # un GIF à délais tous nuls ferait sans lui un modulo par zéro.
        self.tour = self._instants[-1] + self._durees[-1] / 1000.0
        self._tolerance = max(TOLERANCE_MIN, TICK_MS / 2 / 1000.0)
        # Un tampon unique, réutilisé à chaque image. Le 2ᵉ argument de
        # `getPixels` est un BUFFER — un `bytearray` —, jamais le pointeur entier
        # que rend `Bitmap.getPixels()` : lui passer l'entier segfaulte.
        self._tampon = bytearray(
            self._info.computeByteSize(self._info.minRowBytes())
        )
        self._options = skia.Codec.Options()
        # Le souvenir des images décodées : un GIF de dix images rendu deux
        # secondes en redemande soixante fois les mêmes. Borné par le nombre
        # d'images du fichier, donc jamais une fuite.
        self._decoded: dict[int, skia.Image] = {}

    # ── la position dans le temps ───────────────────────────────────────────

    def _durees_bornees(self) -> list[float]:
        """Les durées des images, en millisecondes, BORNÉES avant la somme.

        Le bornage se fait ICI, sur chaque durée, et non sur la somme cumulée :
        une fois les instants construits, deux durées nulles ont déjà produit
        deux entrées identiques, et l'image coincée entre elles est devenue
        invisible — il est trop tard pour la sauver.

        `getFrameInfo()` rend une liste VIDE pour une image fixe (documenté) :
        elle n'a pas de durée, et comme elle n'a qu'un index elle n'en a pas
        besoin — sauf pour `tour`, qu'un zéro rendrait nul. On lui donne donc le
        plancher.
        """
        infos = self._codec.getFrameInfo()
        if not infos:
            return [DUREE_PLANCHER_MS]
        return [
            float(info.fDuration)
            if info.fDuration > DUREE_BRUIT_MS
            else DUREE_PLANCHER_MS
            for info in infos
        ]

    @property
    def animee(self) -> bool:
        """Plus d'une image ? Un fixe est le cas TRIVIAL, pas un cas à part."""
        return self._codec.getFrameCount() > 1

    @property
    def instants(self) -> list[float]:
        """Les instants de présentation des images, en ORDRE. Une copie."""
        return list(self._instants)

    def index_at(self, temps: float) -> int:
        """L'index de l'image visible à l'instant `temps` de la source.

        Dichotomique, comme la vidéo : l'image visible est la dernière dont
        l'instant ne dépasse pas `temps`. Borné aux images qui existent — une
        image fixe n'a qu'un index, donc ce calcul rend 0 sans branche `if fixe`.
        """
        index = bisect.bisect_right(self._instants, temps + self._tolerance) - 1
        return max(0, min(index, len(self._instants) - 1))

    def index_for(self, elapsed: float, loop: str) -> int:
        """L'index de l'image montrée après `elapsed` depuis l'ouverture du calque.

        L'animation repart de sa PREMIÈRE image à l'ouverture de la fenêtre du
        calque, pas sur l'horloge de la scène : c'est la raison qui fixe déjà
        l'horloge des keyframes relativement au `start` du calque — un calque
        qu'on glisse dans le montage emmène toute sa programmation avec lui, et
        un GIF resté sur l'horloge absolue se serait déphasé. `'loop'` replie sur
        un tour, `'hold'` gèle sur la dernière image au-delà d'un tour.
        """
        u = elapsed % self.tour if loop == "loop" else min(elapsed, self.tour)
        return self.index_at(u)

    def image_for(self, elapsed: float, loop: str) -> skia.Image:
        """L'image montrée après `elapsed` depuis l'ouverture du calque."""
        return self.image(self.index_for(elapsed, loop))

    # ── le flux ─────────────────────────────────────────────────────────────

    def image_at(self, temps: float) -> skia.Image:
        """L'image visible à l'instant `temps` de la source."""
        return self.image(self.index_at(temps))

    def image(self, index: int) -> skia.Image:
        """L'image `index` de la source, à sa taille NATIVE et orientée."""
        index = max(0, min(index, len(self._instants) - 1))
        if index not in self._decoded:
            self._decoded[index] = self._oriente(self._decode(index))
        return self._decoded[index]

    def _decode(self, index: int) -> skia.Image:
        """Décode l'image `index` dans le tampon, puis en fait une image Skia.

        `getPixels(info, data, rowBytes, options)` : le tampon est réutilisé
        plutôt que ralloué par image, et `fFrameIndex` désigne l'image voulue.
        L'ordre des décodages n'a pas d'importance — vérifié, tirer les images
        dans le désordre après n'avoir jamais décodé leurs prédecesseures donne
        des couleurs justes à la quantification près, donc Skia remonte bien la
        chaîne de disposition seul.
        """
        self._options.fFrameIndex = index
        resultat = self._codec.getPixels(
            self._info, self._tampon, self._info.minRowBytes(), self._options
        )
        if resultat != skia.Codec.Result.kSuccess:
            raise ImageError(
                f"{self.path} : décodage de l'image {index} en échec "
                f"({skia.Codec.ResultToString(resultat)})"
            )
        return skia.Image.frombytes(
            bytes(self._tampon),
            (self.width, self.height),
            self._info.colorType(),
            self._info.alphaType(),
        )

    def _oriente(self, image: skia.Image) -> skia.Image:
        """Applique l'orientation EXIF — le SEUL endroit qui la pose.

        `Codec.getInfo()` n'applique PAS l'orientation (mesuré : un JPEG 400×200
        marqué 6 rend toujours 400×200) là où `Image.MakeFromEncoded` l'applique
        (200×400). Puisque l'animé impose le `Codec`, le fixe y passe AUSSI : un
        JPEG tourné et un GIF s'accordent ainsi, là où deux chemins distincts
        auraient divergé sur une photo de téléphone.

        L'identité (`kTopLeft`, le cas sans EXIF) rend l'image TELLE QUELLE : la
        faire passer par une surface la rééchantillonnerait pour rien, et la
        couleur d'une image droite n'a aucune raison de bouger d'un bit.
        """
        if self._origine == skia.EncodedOrigin.kTopLeft_EncodedOrigin:
            return image
        # Passer `self.width` (un entier) et non `self._info.width` (une MÉTHODE)
        # : la méthode elle-même lève un `TypeError` peu clair.
        matrix = skia.EncodedOriginToMatrix(self._origine, self.width, self.height)
        # La matrice de Skia peut poser l'image tournée à un décalage NON nul
        # (mesuré : orientation 6 sur 400×200 donne des bornes [200, 400]×[0,
        # 400]) : on la ramène à l'origine, sinon un quart de l'image sortirait
        # de la surface. Les dimensions orientées sont celles des bornes.
        bornes = matrix.mapRect(skia.Rect.MakeWH(self.width, self.height))
        matrix.postTranslate(-bornes.left(), -bornes.top())
        surface = skia.Surface(round(bornes.width()), round(bornes.height()))
        canvas = surface.getCanvas()
        # Les rotations EXIF sont des quarts de tour : le rééchantillonnage est
        # exact, aucune interpolation ne vient altérer les couleurs.
        canvas.clear(skia.Color4f.kTransparent)
        canvas.concat(matrix)
        canvas.drawImage(image, 0, 0)
        return surface.makeImageSnapshot()

    def close(self) -> None:
        """Relâche le codec et son `Data` — le rendu est fini pour cette source."""
        self._decoded.clear()
        self._codec = None
        self._data = None


# ── le registre ─────────────────────────────────────────────────────────────
#
# Un décodeur par CHEMIN, partagé par tous les calques qui citent la même
# source. Sans ce partage, deux calques sur une même source — un fond et son
# incrustation — ouvriraient deux processus et se repositionneraient l'un après
# l'autre à chaque frame. Le registre est aussi ce qui permet au processus de
# survivre entre deux appels à `render_frame`, qui est sans état.
#
# Deux registres, un par nature : ils ne se ferment pas de la même façon (un
# processus à tuer contre un pointeur à relâcher) et n'ont pas le même état
# interne, mais `ferme_tout` les referme ensemble pour que le parcours d'une
# scène n'en laisse aucun derrière lui.

_registre: dict[str, VideoDecoder] = {}
_registre_images: dict[str, ImageDecoder] = {}


def decodeur(path: str) -> VideoDecoder:
    """Le décodeur de cette source, créé au besoin et réutilisé ensuite."""
    chemin = str(path)
    if chemin not in _registre:
        _registre[chemin] = VideoDecoder(chemin)
    return _registre[chemin]


def decodeur_image(path: str) -> ImageDecoder:
    """Le décodeur de cette image, créé au besoin et réutilisé ensuite."""
    chemin = str(path)
    if chemin not in _registre_images:
        _registre_images[chemin] = ImageDecoder(chemin)
    return _registre_images[chemin]


def ferme_tout() -> None:
    """Ferme tous les décodeurs ouverts — à la fin d'un parcours, et à la sortie.

    Appelée par `frames()` quand la séquence s'achève, et enregistrée en
    `atexit` comme filet : un processus ffmpeg qui survit au rendu est une fuite,
    et il en faudrait un par montage pour saturer une machine. Les décodeurs
    d'image n'ont pas de processus, mais leur codec et leur `Data` retiennent de
    la mémoire : on les relâche au même moment.
    """
    for decodeur_ouvert in list(_registre.values()):
        decodeur_ouvert.close()
    _registre.clear()
    for decodeur_image_ouvert in list(_registre_images.values()):
        decodeur_image_ouvert.close()
    _registre_images.clear()


atexit.register(ferme_tout)
