"""Named looks. A caller may use one of these names, or describe a style in plain words."""

STYLES: dict[str, str] = {
    "modern-anime": "high-end modern TV anime, crisp clean line art, cel shading with soft gradients, vivid rim light, detailed painted backgrounds, cinematic anamorphic framing",
    "battle-anime": "explosive battle anime, bold variable-width ink lines, dramatic foreshortening, speed lines, impact frames, glowing energy effects, high-contrast lighting, dynamic low camera angles",
    "retro-anime": "1990s hand-painted cel anime, slight film grain, muted palette, painted skies, soft halation, 4:3-era framing sensibility",
    "bold-manga": "flamboyant manga colour illustration, sculpted anatomy, heavy hatching, unnatural colour palettes that shift with emotion, theatrical posing, thick black shadows",
    "storybook-anime": "gentle hand-painted fantasy animation, watercolour backgrounds, lush nature, warm afternoon light, rounded friendly character shapes",
    "live-action-drama": "photorealistic prestige television drama, shallow depth of field, motivated practical lighting, natural skin texture, 35mm film look, restrained colour grade",
    "noir": "black-and-white film noir, hard single-source light, venetian blind shadows, wet streets, deep blacks, 35mm grain",
    "dream": "surreal dream imagery, impossible architecture, drifting scale, soft bloom, pearlescent haze, slow floating motion, photoreal materials",
    "clay": "stop-motion clay animation, visible fingerprints, miniature sets, tabletop lens, animated on twos",
    "papercraft": "layered cut-paper diorama, visible paper fibre and fold shadows, handmade look, warm tabletop light",
    "ink": "black ink line drawing on textured paper, expressive brush strokes, sparse single accent colour",
    "3d-cartoon": "polished 3D animated feature look, appealing stylised proportions, soft global illumination, rich subsurface skin, expressive faces",
}


def resolve_style(style: str) -> str:
    return STYLES.get(style.strip().lower().replace(" ", "-"), style)
