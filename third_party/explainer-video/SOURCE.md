# explainer-video (part of it)

Copied unchanged from https://github.com/doorlessai/explainer-video, version 4.0.0,
commit `204b6bec0b8b6e8050a1fccdfd36e2de9a115537`. MIT license, see `LICENSE`.

- `runtime/` is its `core/runtime/`, without the GLB loader and the repository reader.
- `styles/` holds 55 of its 133 styles: those suited to explaining a topic whose sample has no embedded
  pictures and no map or photo data under another license.

Its renderer, speech, sound and installer parts are not used. Video Factory renders the scenes with the same closed-off
renderer as its other code-drawn scenes (`src/video_factory/motion.py`), and adds its own voice, captions and music.
`src/video_factory/explainer.py` connects the two. The styles are studies of well-known looks; the channels named
in them have no connection with this project.
