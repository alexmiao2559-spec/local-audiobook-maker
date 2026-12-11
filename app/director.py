from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace

from app.emotion import NarrationStyle
from app.text_processing import Chunk


@dataclass(frozen=True)
class DirectorCue:
    chunk_index: int
    chapter_title: str
    emotion: str
    delivery: str
    pace: str
    pause: str
    intensity: float
    tags: list[str]
    note: str
    text_preview: str
    directed_text: str
    stability: float
    similarity_boost: float
    style: float
    speed: float

    def to_dict(self) -> dict:
        return asdict(self)


def build_director_cue(chunk: Chunk, base_style: NarrationStyle, direction_mode: str) -> DirectorCue:
    text = chunk.text.strip()
    emotion, delivery, pace, pause, intensity, tags, note = _analyze_text(text)
    style = style_for_cue(base_style, emotion, delivery, pace, intensity)
    directed_text = apply_direction(text, direction_mode, tags, pause)
    return DirectorCue(
        chunk_index=chunk.index,
        chapter_title=chunk.chapter_title,
        emotion=emotion,
        delivery=delivery,
        pace=pace,
        pause=pause,
        intensity=intensity,
        tags=tags,
        note=note,
        text_preview=text[:160].replace("\n", " "),
        directed_text=directed_text,
        stability=style.stability,
        similarity_boost=style.similarity_boost,
        style=style.style,
        speed=style.speed,
    )


def apply_pingshu_performance(cue: DirectorCue, raw_text: str, direction_mode: str) -> DirectorCue:
    marks = _pingshu_marks(raw_text)

    emotion = cue.emotion
    delivery = cue.delivery
    pace = cue.pace
    pause = cue.pause
    note_parts = ["评书演绎"]

    if marks["fast"]:
        if emotion == "neutral":
            emotion = "excited"
        pace = "quick"
        delivery = "energetic"
        note_parts.append("快板动作")
    if marks["slow"] or marks["suspense"]:
        if emotion == "neutral":
            emotion = "tense"
        pace = "slow"
        pause = "long"
        note_parts.append("慢口悬念")
    if marks["low"]:
        delivery = "whisper"
        emotion = "quiet"
        note_parts.append("低声")
    if marks["hook"]:
        emotion = "curious"
        pause = "long"
        note_parts.append("钩子")
    if marks["comment"]:
        delivery = "commentary"
        note_parts.append("说书人点评")
    if not marks["has_marks"]:
        note_parts.append("自动说书口")
        if delivery == "narration":
            delivery = "commentary"
        if pause == "medium":
            pause = "long"

    intensity = min(1.0, cue.intensity + 0.24 + int(marks["pause_count"]) * 0.035)
    style = style_for_cue(cue_style(cue), emotion, delivery, pace, intensity)
    performance_text = _clean_performance_text(raw_text)
    directed_text = _apply_pingshu_direction(performance_text, direction_mode, marks)
    tags = _tags_for(emotion, delivery, pace, pause)
    return DirectorCue(
        chunk_index=cue.chunk_index,
        chapter_title=cue.chapter_title,
        emotion=emotion,
        delivery=delivery,
        pace=pace,
        pause=pause,
        intensity=round(intensity, 2),
        tags=tags,
        note="、".join(note_parts),
        text_preview=_preview_text(performance_text),
        directed_text=directed_text,
        stability=style.stability,
        similarity_boost=style.similarity_boost,
        style=style.style,
        speed=style.speed,
    )


def cue_style(cue: DirectorCue) -> NarrationStyle:
    return NarrationStyle(
        key="cue",
        label="cue",
        description="cue",
        stability=cue.stability,
        similarity_boost=cue.similarity_boost,
        style=cue.style,
        speed=cue.speed,
    )


def style_for_cue(
    base_style: NarrationStyle,
    emotion: str,
    delivery: str,
    pace: str,
    intensity: float,
) -> NarrationStyle:
    stability = base_style.stability
    style = base_style.style
    speed = base_style.speed

    if emotion in {"tense", "surprised", "excited"}:
        stability -= 0.08 + intensity * 0.08
        style += 0.08 + intensity * 0.16
    elif emotion in {"sad", "quiet"}:
        stability += 0.04
        style += 0.03 + intensity * 0.05
        speed -= 0.04
    elif emotion == "curious":
        stability -= 0.03
        style += 0.06
    elif emotion == "warm":
        stability += 0.03
        style -= 0.03

    if delivery == "whisper":
        speed -= 0.05
        style += 0.04
    elif delivery == "dialogue":
        style += 0.05
    elif delivery == "commentary":
        stability += 0.02
        style += 0.08
        speed -= 0.01

    if pace == "slow":
        speed -= 0.04
    elif pace == "quick":
        speed += 0.04

    return replace(
        base_style,
        stability=_clamp(stability, 0.2, 0.9),
        style=_clamp(style, 0.0, 0.95),
        speed=_clamp(speed, 0.78, 1.15),
    )


def apply_direction(text: str, direction_mode: str, tags: list[str], pause: str) -> str:
    if direction_mode == "v3_tags":
        prefix = " ".join(f"[{tag}]" for tag in tags[:3])
        pause_tag = {
            "short": "[short pause]",
            "medium": "[pause]",
            "long": "[long pause]",
        }.get(pause, "[pause]")
        body = re.sub(r"\n\s*\n", f"\n{pause_tag}\n", text)
        return f"{prefix}\n{body}".strip() if prefix else body

    if direction_mode == "ssml":
        break_tag = {
            "short": '<break time="0.45s" />',
            "medium": '<break time="0.8s" />',
            "long": '<break time="1.25s" />',
        }.get(pause, '<break time="0.8s" />')
        return re.sub(r"\n\s*\n", f"\n{break_tag}\n", text)

    return text


def emotion_prompt_for_cue(cue: DirectorCue) -> str:
    descriptions = {
        "warm": "温柔、亲近、自然，像睡前故事，语速稍慢。",
        "quiet": "轻声、柔和、安静，像在床边低声讲故事。",
        "curious": "好奇、轻快、带一点探索感，语气自然。",
        "sad": "低落、安慰、柔和，不要夸张，语速稍慢。",
        "tense": "紧张、压低声音、有悬念，但保持清晰。",
        "excited": "兴奋、有活力、表情丰富，但不要喊叫。",
        "surprised": "惊讶、明亮，短暂停顿后继续。",
        "neutral": "自然、清晰、稳定的有声书旁白。",
    }
    base = descriptions.get(cue.emotion, descriptions["neutral"])
    if cue.note.startswith("评书演绎"):
        base += (
            " 请按中文说书式有声书明显演绎：不是念稿，是把故事讲给孩子听。"
            "使用聊天腔，短句有收口，关键字稍重，句尾有起伏。"
            "重要画面、转折、悬念和惊讶前要留停顿，不能平铺直叙。"
            "说书人点评要稳，动作处要快，神秘处要慢并压低。"
            "人物声音只轻微区分，不要过度表演，不模仿名家嗓音、沙哑声或鼻音。"
        )
        if cue.delivery == "commentary":
            base += " 这一句偏说书人点评声，稳一点，像跟听众解释和判断。"
        if cue.pace == "quick":
            base += " 动作句节奏快，干净利落。"
        if cue.pace == "slow":
            base += " 悬念句慢一点，留空白。"
    if cue.pause == "long":
        base += " 停顿更明显。"
    elif cue.pause == "short":
        base += " 节奏稍快，停顿短。"
    return base


def _pingshu_marks(text: str) -> dict[str, object]:
    hook_phrases = [
        "您猜怎么着",
        "偏偏就在这个时候",
        "这一看不要紧",
        "这一下不要紧",
        "可坏了",
        "咱们往下说",
        "后头可",
        "有麻烦",
        "这口气先别松",
        "可他不知道",
    ]
    comment_phrases = [
        "要说",
        "诸位",
        "列位",
        "小朋友们",
        "这话听着",
        "说书",
        "换了旁人",
        "可他偏偏",
    ]
    action_words = ["跑", "冲", "追", "躲", "一把", "转身", "喊", "推开", "打开", "扑", "砰"]
    suspense_words = ["忽然", "突然", "门外", "人影", "黑", "秘密", "神秘", "咯噔", "愣住", "屏住呼吸"]

    explicit_fast = _has_marker(text, ["快", "快一点", "加快"])
    explicit_slow = _has_marker(text, ["慢", "慢一点", "悬念", "停"])
    explicit_low = _has_marker(text, ["低声", "小声", "轻声", "压低"])
    has_pause_marks = any(mark in text for mark in ["/", "——", "……"])
    hook = any(phrase in text for phrase in hook_phrases)
    comment = any(phrase in text for phrase in comment_phrases)
    auto_fast = any(word in text for word in action_words) and ("！" in text or "!" in text)
    auto_suspense = any(word in text for word in suspense_words) or "……" in text

    return {
        "has_marks": any([explicit_fast, explicit_slow, explicit_low, has_pause_marks, hook, comment, auto_fast, auto_suspense]),
        "fast": explicit_fast or auto_fast,
        "slow": explicit_slow,
        "low": explicit_low or "小声" in text or "低声" in text or "压低" in text,
        "suspense": explicit_slow or auto_suspense,
        "hook": hook,
        "comment": comment,
        "pause_count": text.count("/") + text.count("——") + text.count("……"),
    }


def _clean_performance_text(text: str) -> str:
    cleaned = text.strip()
    marker_words = r"慢|慢一点|快|快一点|加快|低声|小声|轻声|压低|轻一点|停|停顿|悬念|醒木"
    cleaned = re.sub(rf"[\[【（(]\s*(?:{marker_words})[\s。．.，,、！!？?：:；;…—-]*[\]】）)]", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _apply_pingshu_direction(text: str, direction_mode: str, marks: dict[str, object]) -> str:
    if direction_mode == "v3_tags":
        tags: list[str] = []
        if marks["low"]:
            tags.append("whispers")
        elif marks["fast"]:
            tags.append("excited")
        elif marks["suspense"]:
            tags.append("tense")
        else:
            tags.append("conversational")
        if marks["comment"]:
            tags.append("narrating")
        if marks["hook"] and "curious" not in tags:
            tags.append("curious")
        prefix = " ".join(f"[{tag}]" for tag in tags[:3])
        body = _replace_pingshu_pauses(
            text,
            slash="\n[short pause]\n",
            dash="\n[pause]\n",
            ellipsis="\n[long pause]\n",
            paragraph="\n[pause]\n",
        )
        return f"{prefix}\n{body}".strip()

    if direction_mode == "ssml":
        return _replace_pingshu_pauses(
            text,
            slash='<break time="0.35s" />',
            dash='<break time="0.85s" />',
            ellipsis='<break time="1.35s" />',
            paragraph='\n<break time="0.75s" />\n',
        )

    return _replace_pingshu_pauses(text, slash="，", dash="，", ellipsis="……", paragraph="\n\n")


def _replace_pingshu_pauses(text: str, slash: str, dash: str, ellipsis: str, paragraph: str) -> str:
    body = text.replace(" / ", slash)
    body = body.replace("/", slash)
    body = body.replace("——", dash)
    body = body.replace("……", ellipsis)
    body = re.sub(r"\n\s*\n", paragraph, body)
    return body.strip()


def _preview_text(text: str) -> str:
    return _replace_pingshu_pauses(text, slash="，", dash="，", ellipsis="……", paragraph=" ").replace("\n", " ")[:160]


def _analyze_text(text: str) -> tuple[str, str, str, str, float, list[str], str]:
    dialogue_count = len(re.findall(r"[“”\"『』「」]", text))
    exclamations = text.count("！") + text.count("!")
    questions = text.count("？") + text.count("?")

    tense_hits = _count_hits(text, ["突然", "忽然", "危险", "害怕", "紧张", "黑暗", "跑", "追", "喊", "冲", "砰"])
    warm_hits = _count_hits(text, ["妈妈", "爸爸", "笑", "轻轻", "温柔", "抱", "晚安", "睡", "梦", "星星"])
    sad_hits = _count_hits(text, ["哭", "难过", "伤心", "孤单", "眼泪", "失望"])
    quiet_hits = _count_hits(text, ["小声", "悄悄", "安静", "低声", "轻声"])

    emotion = "neutral"
    note = "稳定旁白"
    if tense_hits or exclamations >= 2:
        emotion = "tense" if tense_hits else "excited"
        note = "紧张或动作场景"
    if questions and tense_hits == 0:
        emotion = "curious"
        note = "疑问或探索语气"
    if warm_hits and tense_hits == 0:
        emotion = "warm"
        note = "温暖亲近的叙述"
    if sad_hits:
        emotion = "sad"
        note = "低落或安慰场景"
    if quiet_hits and tense_hits == 0:
        emotion = "quiet"
        note = "轻声或秘密感"

    delivery = "narration"
    if quiet_hits:
        delivery = "whisper"
    elif dialogue_count >= 2:
        delivery = "dialogue"
    elif exclamations:
        delivery = "energetic"

    pace = "normal"
    if emotion in {"warm", "sad", "quiet"}:
        pace = "slow"
    elif emotion in {"tense", "excited"}:
        pace = "quick"

    pause = "medium"
    if emotion in {"warm", "sad", "quiet"}:
        pause = "long"
    elif emotion in {"tense", "excited"}:
        pause = "short"

    intensity = min(1.0, 0.18 + tense_hits * 0.18 + exclamations * 0.12 + questions * 0.08 + sad_hits * 0.14)
    tags = _tags_for(emotion, delivery, pace, pause)
    return emotion, delivery, pace, pause, round(intensity, 2), tags, note


def _tags_for(emotion: str, delivery: str, pace: str, pause: str) -> list[str]:
    tags: list[str] = []
    if emotion == "warm":
        tags.append("softly")
    elif emotion == "quiet":
        tags.append("whispers")
    elif emotion == "curious":
        tags.append("curious")
    elif emotion == "sad":
        tags.extend(["sad", "sighs"])
    elif emotion == "tense":
        tags.append("tense")
    elif emotion == "excited":
        tags.append("excited")
    elif emotion == "surprised":
        tags.append("surprised")

    if delivery == "dialogue" and "curious" not in tags:
        tags.append("conversational")
    if delivery == "commentary" and "narrating" not in tags:
        tags.append("narrating")
    if pace == "slow" and "softly" not in tags:
        tags.append("softly")
    if pause == "long":
        tags.append("long pause")
    elif pause == "short":
        tags.append("short pause")
    return tags[:4]


def _count_hits(text: str, words: list[str]) -> int:
    return sum(text.count(word) for word in words)


def _has_marker(text: str, names: list[str]) -> bool:
    options = "|".join(re.escape(name) for name in names)
    return bool(re.search(rf"[\[【（(]\s*(?:{options})[\s。．.，,、！!？?：:；;…—-]*[\]】）)]", text))


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))
