
from typing import List

from spell.scene import Layer


def active_layers(t,layers:List[Layer]) -> list[Layer]:
        active_layers: list[Layer] = []
        for layer in layers:
            if  layer.start <= t < layer.end:
                active_layers.append(layer)
        active_layers.sort(key=lambda l:l.z)
        return active_layers

    

