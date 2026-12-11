from dataclasses import dataclass, replace


@dataclass(frozen=True)
class NarrationStyle:
    key: str
    label: str
    description: str
    stability: float
    similarity_boost: float
    style: float
    speed: float = 1.0
    use_speaker_boost: bool = True


STYLE_PRESETS: dict[str, NarrationStyle] = {
    "bedtime": NarrationStyle(
        key="bedtime",
        label="睡前故事",
        description="慢一点、温柔、停顿更明显，适合孩子睡前听。",
        stability=0.72,
        similarity_boost=0.88,
        style=0.34,
        speed=0.94,
    ),
    "warm": NarrationStyle(
        key="warm",
        label="温暖讲述",
        description="自然、有亲近感，适合大多数儿童读物。",
        stability=0.62,
        similarity_boost=0.86,
        style=0.45,
        speed=0.98,
    ),
    "dramatic": NarrationStyle(
        key="dramatic",
        label="戏剧感",
        description="情绪起伏更强，适合冒险、童话和对话较多的书。",
        stability=0.48,
        similarity_boost=0.84,
        style=0.72,
        speed=1.02,
    ),
    "pingshu": NarrationStyle(
        key="pingshu",
        label="评书讲述",
        description="短句、停顿和悬念更突出，适合已定稿的评书口播稿。",
        stability=0.44,
        similarity_boost=0.84,
        style=0.86,
        speed=0.97,
    ),
    "neutral": NarrationStyle(
        key="neutral",
        label="稳定朗读",
        description="更稳、更少夸张，适合长篇内容。",
        stability=0.78,
        similarity_boost=0.88,
        style=0.2,
        speed=1.0,
    ),
}


def get_style(key: str) -> NarrationStyle:
    return STYLE_PRESETS.get(key, STYLE_PRESETS["bedtime"])


def style_with_overrides(
    key: str,
    stability: float | None = None,
    similarity_boost: float | None = None,
    style: float | None = None,
    speed: float | None = None,
    use_speaker_boost: bool | None = None,
) -> NarrationStyle:
    base = get_style(key)
    return replace(
        base,
        stability=_clamp(stability, 0.0, 1.0, base.stability),
        similarity_boost=_clamp(similarity_boost, 0.0, 1.0, base.similarity_boost),
        style=_clamp(style, 0.0, 1.0, base.style),
        speed=_clamp(speed, 0.7, 1.2, base.speed),
        use_speaker_boost=base.use_speaker_boost if use_speaker_boost is None else use_speaker_boost,
    )


def _clamp(value: float | None, minimum: float, maximum: float, fallback: float) -> float:
    if value is None:
        return fallback
    return max(minimum, min(maximum, float(value)))
