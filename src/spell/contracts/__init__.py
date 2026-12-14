"""Les CONTRATS : la math partagée entre trois implémentations.

Cette couche existe parce que la même math tourne en TROIS endroits : le front
TypeScript (l'aperçu de l'éditeur), la chaîne ffmpeg de HiLite (le rendu de
production) et ce moteur. Un titre qui rebondit ou une courbe d'easing doivent
donner EXACTEMENT les mêmes valeurs partout, sans quoi l'aperçu et l'export
divergent. La dupliquer dans chaque implémentation la ferait diverger ; elle
est donc écrite UNE fois ici, sans aucune dépendance hors `math`, `json` et
`typing`, et les tests de parité comparent les trois côtés au même jeu de valeurs.

  - `curves`      : courbes d'easing et bruit déterministe (`cubic_bezier_y`, ...)
  - `title_anim`  : l'échantillonneur d'animation de titre et l'état par frame
  - `typography`  : les défauts canoniques de style titre / sous-titre
"""
