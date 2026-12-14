"""Contracts: math shared by several implementations.

The same math runs in the TypeScript front end (editor preview), the production
ffmpeg chain and this engine; values must match EXACTLY or preview and export
diverge. It is written once here (depending only on `math`, `json`, `typing`) and
parity tests compare all sides on the same inputs.

  - `curves`      : easing curves and deterministic noise
  - `title_anim`  : title animation sampler and per-frame state
  - `typography`  : canonical title / subtitle style defaults
"""
