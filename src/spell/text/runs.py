


from typing import Iterator, Optional

import regex

from spell.text.fonts import Font, font_for
from spell.text.model import Run


def _cluster(text:str) -> Iterator[str]:
    return regex.findall(r'\X',text)


def itemize(text:str, font_id:str, size:float, letter_spacing:float = 0.0) -> list[Run]:
    """Split text into runs of one font each; `letter_spacing` (em) is carried on every run."""
    current_font:Optional[Font] = None
    current_text = ''
    start = 0  # index in `text` of the first character of the current run

    runs = []
    for grapheme in _cluster(text):
        font = font_for(ord(grapheme[0]), font_id, size)
        if font != current_font:
            if current_text:
                runs.append(Run(current_font,current_text,start,letter_spacing=letter_spacing))
                start += len(current_text)
            current_font, current_text = font, grapheme
        else:
            current_text += grapheme
    if current_text:
        # `current_font`, not `font`: the loop may end on a cluster that extended the current run.
        runs.append(Run(current_font, current_text, start, letter_spacing=letter_spacing))
    return runs
