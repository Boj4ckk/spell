# spell

spell turns a declarative scene (layers, keyframes, text styles) into video
frames with Skia and HarfBuzz, and encodes them to a file through ffmpeg.

## Requirements

- Python 3.11 or newer
- Python packages: `skia-python`, `uharfbuzz`, `numpy`, `regex`
- **ffmpeg and ffprobe, as external binaries on your `PATH`.** They are not
  Python packages and `pip` will not install them. Encoding and media
  decoding both shell out to them.
- **The EGL and OpenGL runtime libraries (`libEGL.so.1`, `libGL.so.1`).**
  `skia-python` links against them, so `import skia` fails with
  `ImportError: libEGL.so.1: cannot open shared object file` without them.
  Desktops have them through the graphics drivers; minimal containers,
  CI runners and headless servers usually do not. No GPU or display is
  needed, only the libraries. On Debian/Ubuntu:

  ```
  apt-get install -y ffmpeg libegl1 libgl1
  ```

  Package names differ on other distributions (for example `mesa-libEGL` and
  `mesa-libGL` on Fedora).

## Example

A 2-second portrait title card, rendered to an mp4. This is the whole program:

```python
import spell
from spell import Scene, solid, stack, title, zoom_punch

W, H, FPS, DUR = 540, 960, 30, 2.0
scene = Scene(W, H, FPS, DUR, layers=stack(
    solid("#101018", end=DUR),
    title("SPELL", at=(7, 38, 86, 20), size=9, font="anton", color="#FFFFFF",
          stroke=0.6, stroke_color="#FF2D55", end=DUR,
          animation="bounce", fps=FPS, effect=zoom_punch(0, DUR, fps=FPS)),
))
spell.encode(scene, "title.mp4", codec="libx264")
```

Run it with the fonts folder exported (see Fonts below):

```
SPELL_FONTS_DIR=/path/to/fonts python example.py
```

`solid`, `title`, `stack` and `zoom_punch` are shorthand. Each returns an
ordinary object of `spell.scene` (`Layer`, `Animation`, ...) that you could have
written field by field; nothing in `spell.build` can do what the core cannot.
The title layer of that card, without the helper (the baked `bounce` keyframes
are left out here: they are an `Animation(tracks={"scale_x": [Keyframe(...)]})`
with one `Keyframe` per frame):

```python
from spell import Layer, SolidFill, Stroke, Style, TitleContent

Layer(id="title", kind="title", z=1, start=0.0, end=2.0,
      x=7, y=38, width=86, height=20,
      content=TitleContent(text="SPELL", font_id="anton", font_size=9,
                           style=Style(fill=SolidFill("#FFFFFF"),
                                       strokes=[Stroke(0.6, SolidFill("#FF2D55"))])))
```

`Scene` is a plain dataclass: `Scene(width, height, fps, duration, layers,
audio=[])`. There is no `.add()`; composition is a list.

## What is in the box

| Helper | Returns |
|---|---|
| `title(text, at=..., size=..., font=..., end=...)` | a `Layer` of kind `title` |
| `clip(path, at=..., start=..., end=...)` | a `Layer` of kind `video` |
| `image(path, at=..., start=..., end=...)` | a `Layer` of kind `image` |
| `solid(color, end=...)` | a `Layer` of kind `solid` |
| `zoom_punch`, `zoom_in`, `zoom_out`, `shake`, `shake_zoom`, `pulse` | an `Animation`, one keyframe per rendered frame |
| `stack(*layers)` | the same layers with increasing `z` |

Effects are baked at the frame rate you pass, so every keyframe lies exactly on
a rendered instant and the renderer never has to interpolate between two of
them.

## Units

The core mixes percentages and pixels. `spell.build` keeps the core's units
exactly: it converts nothing, and every geometric parameter says which unit it
expects in its docstring.

| Field | Unit |
|---|---|
| `Layer.x`, `.y`, `.width`, `.height` (the `at` tuple of every helper) | percent of the scene |
| `TitleContent.font_size` (the `size` of `title`) | percent of the scene HEIGHT |
| `Stroke.width`, `Glow.blur`, `Glow.spread`, `Shadow.*` | percent of the scene HEIGHT |
| `Transform.dx`, `Transform.dy` | PIXELS |
| `Transform.blur`, `.shadow_x`, `.shadow_y`, `.shadow_blur` | PIXELS (`blur` and `shadow_blur` are standard deviations) |
| `Transform.hue_rotate` | degrees |
| `Transform.clip_circle`, `.clip_x0` to `.clip_y3` | fraction of the element box, as CSS `circle()` and `polygon()` |
| `TextAnimator.stagger` | seconds, signed |
| `Layer.start`, `Layer.end`, `Keyframe.time` | seconds (`time` is relative to the layer's `start`) |

The `box=(width, height)` argument of `shake` and `shake_zoom` is the one place
where you hand pixels in: the motion is baked into `Transform.dx`/`dy`, which are
pixels, so the effect needs the pixel size of the box it moves.

## Fonts

spell embeds no font. A title names a font by id (`font="anton"`), and the id is
resolved against a folder you provide, laid out as:

```
<fonts dir>/json/fonts.json    {"<id>": {"filename": "<file>.ttf"}, ...}
<fonts dir>/ttf/<file>.ttf
```

Point to that folder with the `SPELL_FONTS_DIR` environment variable (read at
each lookup), or in code with `spell.text.registry.set_fonts_dir(path)`, which
takes precedence. An unknown id or a missing folder logs a warning on the
`spell` logger and the title is not drawn; nothing raises.

## What is guaranteed

Rendering is deterministic: the same scene gives the same pixels. The test
suite asserts pixels and audio samples, not "it ran". Tests that draw text need
`SPELL_FONTS_DIR` and are skipped, visibly, without it:

```
SPELL_FONTS_DIR=/path/to/fonts uv run pytest tests/ -q
```

No speed claim is made: there is no benchmark.
