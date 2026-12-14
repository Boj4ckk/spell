


from typing import Iterator, Optional

import regex

from spell.text.fonts import Font, font_for
from spell.text.model import Run


def _cluster(text:str) -> Iterator[str]:
    return regex.findall(r'\X',text)


def itemize(text:str, font_id:str, size:float) -> list[Run]:
    current_font:Optional[Font] = None
    current_text = ''
    start = 0  # index, dans `text`, du 1er caractère du run en cours

    runs = []
    for grappe in _cluster(text):
        font = font_for(ord(grappe[0]), font_id, size)
        if font != current_font:
            if current_text:
                runs.append(Run(current_font,current_text,start))
                start += len(current_text)
            current_font, current_text = font, grappe
        else:
            current_text += grappe
    if current_text:
        # `current_font`, pas `font` : la boucle peut s'être terminée sur une
        # grappe qui a prolongé le run courant sans en changer la police.
        runs.append(Run(current_font, current_text, start))
    return runs
