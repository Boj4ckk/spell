"""Les entrées/sorties : décodage des sources, encodage mp4, plan audio.

Tout ce qui parle à ffmpeg/ffprobe vit ici, pour que le cœur de rendu reste du
calcul pur. `encode` est le point d'entrée de l'export ; `decodeur` et
`decodeur_image` ouvrent une source vidéo ou image.
"""

from .decoder import decodeur, decodeur_image, ferme_tout
from .encoder import encode, extract_frame, probe

__all__ = ["decodeur", "decodeur_image", "encode", "extract_frame", "ferme_tout", "probe"]
