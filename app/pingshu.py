from __future__ import annotations

import json
import re
import textwrap
from dataclasses import asdict, dataclass
from typing import Callable

import httpx

from app.text_processing import Chunk


ProgressCallback = Callable[[int, int, str], None]


@dataclass(frozen=True)
class PingshuOptions:
    mode: str = "none"
    audience: str = "亲子启蒙"
    duration_minutes: int = 8
    language_style: str = "短句、聊天腔、评点、钩子、快慢快"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout: float = 120.0


@dataclass(frozen=True)
class PingshuSegment:
    index: int
    chapter_title: str
    source_chars: int
    script: str
    tts_script: str
    method: str

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_mode(mode: str) -> str:
    if mode in {"none", "rule", "llm"}:
        return mode
    return "none"


def adapt_chunks_to_pingshu(
    chunks: list[Chunk],
    options: PingshuOptions,
    progress: ProgressCallback | None = None,
) -> tuple[str, list[PingshuSegment]]:
    mode = normalize_mode(options.mode)
    if mode == "none":
        text = "\n\n".join(chunk.text.strip() for chunk in chunks if chunk.text.strip())
        return text, []
    if not chunks:
        return "", []

    segments: list[PingshuSegment] = []
    for offset, chunk in enumerate(chunks, start=1):
        if progress:
            progress(offset, len(chunks), f"正在改写第 {offset}/{len(chunks)} 段为评书稿")
        if mode == "llm":
            script = _rewrite_with_llm(chunk, options, offset, len(chunks))
        else:
            script = _rewrite_with_rules(chunk, options, offset, len(chunks))
        segments.append(
            PingshuSegment(
                index=offset,
                chapter_title=chunk.chapter_title,
                source_chars=len(chunk.text),
                script=script.strip(),
                tts_script=script_for_tts(script),
                method=mode,
            )
        )

    markdown = _segments_to_markdown(segments, options)
    return markdown, segments


def build_llm_prompt(chunk: Chunk, options: PingshuOptions, index: int, total: int) -> list[dict[str, str]]:
    system = textwrap.dedent(
        """
        你是一个中文评书稿改编助手。

        我要把小说、故事或儿童读物改成适合“说书式有声书”的稿子。注意：不是照着原文朗读，也不是模仿名家嗓音，而是学习评书的讲述方法。

        核心目标：
        把原文当骨架，把故事“说出来”，让听众觉得像有人在讲故事，而不是在念书。

        请按下面规则改写：

        1. 用短句，不要长句。
        2. 用聊天腔，不要朗诵腔、作文腔。
        3. 重要画面前要停顿。
        4. 转折前要停顿。
        5. 包袱、悬念、惊讶前要停顿。
        6. 要有说书人的点评。
        7. 要有钩子，让人想继续听。
        8. 不要硬模仿名家嗓音、沙哑声、鼻音或老派腔。
        9. 不要乱改剧情，不要增加改变故事走向的新事件。
        10. 人物说话可以稍微区分，但不要演得过头。

        请在稿子里加入这些语音标记：

        [慢]
        用于悬念、重要画面、关键发现、神秘场景。

        [快]
        用于动作、追逐、慌乱、突然变化。

        [低声]
        用于悄悄话、害怕、紧张、秘密、神秘感。

        /
        表示一句话中间的小停顿。

        ——
        表示拉开、强调、转折前停顿。

        ……
        表示悬念停顿，比 / 更长。

        请尽量使用这些评书句式：

        “要说……”
        “这一下不要紧……”
        “偏偏就在这个时候……”
        “您猜怎么着？”
        “这事儿，后头可有麻烦。”
        “这口气先别松。”
        “咱们往下说。”
        “可他不知道……”
        “换了旁人，恐怕早就……可他偏偏……”

        输出要求：
        只输出改写后的评书稿。
        不要解释。
        不要写分析。
        不要写标题。
        不要使用 Markdown。
        不要写“以下是改写稿”。
        """
    ).strip()

    user = textwrap.dedent(
        f"""
        改写设置：
        - 听众：{options.audience}
        - 单回目标时长：约 {options.duration_minutes} 分钟
        - 语言风格：{options.language_style}
        - 当前位置：第 {index}/{total} 段
        - 章节：{chunk.chapter_title}

        下面是我要改写的原文：
        {chunk.text.strip()}
        """
    ).strip()
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _rewrite_with_llm(chunk: Chunk, options: PingshuOptions, index: int, total: int) -> str:
    if not options.llm_api_key.strip():
        raise RuntimeError("评书 LLM 模式需要在 .env 配置 PINGSHU_LLM_API_KEY。")
    if not options.llm_model.strip():
        raise RuntimeError("评书 LLM 模式需要在 .env 配置 PINGSHU_LLM_MODEL。")
    base_url = (options.llm_base_url or "https://api.openai.com/v1").rstrip("/")
    payload = {
        "model": options.llm_model,
        "messages": build_llm_prompt(chunk, options, index, total),
        "temperature": 0.72,
    }
    headers = {
        "Authorization": f"Bearer {options.llm_api_key}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=options.llm_timeout) as client:
        response = client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
    if response.status_code >= 400:
        raise RuntimeError(f"评书 LLM 改写失败：HTTP {response.status_code} {response.text[:500]}")
    data = response.json()
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"评书 LLM 返回格式异常：{json.dumps(data, ensure_ascii=False)[:500]}") from exc
    return _clean_llm_script(str(content))


def _rewrite_with_rules(chunk: Chunk, options: PingshuOptions, index: int, total: int) -> str:
    source = _compact_source(chunk.text)
    sentences = _split_sentences(source)
    if not sentences:
        return ""

    opening = _opening_line(options, index, total, chunk.chapter_title)
    body: list[str] = [opening]
    pending_hook = _setup_hook(sentences[0], index)
    if pending_hook:
        body.append(pending_hook)

    for sentence_index, sentence in enumerate(sentences, start=1):
        rewritten = _oralize_sentence(sentence)
        if not rewritten:
            continue
        if sentence_index == 1:
            body.append(_add_first_turn(rewritten, options))
            continue
        if _looks_like_dialogue(sentence):
            body.append(_dialogue_turn(sentence, rewritten))
        elif _is_action_sentence(sentence):
            body.append(_pace_marker(sentence_index, rewritten))
        elif _is_suspense_sentence(sentence):
            body.append(_suspense_marker(rewritten))
        elif sentence_index % 5 == 0:
            body.append(f"诸位，这里头有个关节 / 得听明白了。\n{rewritten}")
        else:
            body.append(rewritten)

    body.insert(min(3, len(body)), _audience_comment(options))
    body.append(_closing_hook(index, total))
    return "\n".join(line for line in body if line.strip())


def _segments_to_markdown(segments: list[PingshuSegment], options: PingshuOptions) -> str:
    lines = [
        "# 评书改写稿",
        "",
        f"- 听众：{options.audience}",
        f"- 目标时长：约 {options.duration_minutes} 分钟/回",
        f"- 语言风格：{options.language_style}",
        f"- 改写方式：{'LLM 精修' if normalize_mode(options.mode) == 'llm' else '本地规则骨架'}",
        "",
        "说明：公开发布、演出或商用前，请确认原作、改编稿和声音素材均已取得相应授权。",
        "",
    ]
    for segment in segments:
        lines.extend(
            [
                f"## 第 {segment.index} 段：{segment.chapter_title}",
                "",
                segment.script.strip(),
                "",
            ]
        )
    return "\n".join(lines).strip() + "\n"


def segments_to_tts_text(segments: list[PingshuSegment]) -> str:
    return "\n\n".join(segment.tts_script.strip() for segment in segments if segment.tts_script.strip()).strip()


def script_for_tts(script: str) -> str:
    text = script.strip()
    text = re.sub(r"^\s*\[(醒木|停)\]\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\[(醒木|停)\]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clean_llm_script(content: str) -> str:
    content = content.strip()
    content = re.sub(r"^```(?:markdown|text)?\s*", "", content)
    content = re.sub(r"\s*```$", "", content)
    lines = []
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            lines.append(line)
            continue
        if stripped.startswith("#"):
            continue
        if stripped in {"以下是改写稿", "以下是改写后的评书稿", "改写稿", "评书稿"}:
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def _compact_source(text: str) -> str:
    text = re.sub(r"\s*\n+\s*", " ", text.strip())
    text = re.sub(r"\s{2,}", " ", text)
    return text


def _split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    current: list[str] = []
    quote_depth = 0
    opening_quotes = {"“", "『", "「", "《"}
    closing_quotes = {"”", "』", "」", "》"}
    sentence_marks = {"。", "！", "？", "!", "?", "；", ";"}

    for char in text:
        current.append(char)
        if char in opening_quotes:
            quote_depth += 1
        elif char in closing_quotes:
            quote_depth = max(0, quote_depth - 1)
            previous = current[-2] if len(current) >= 2 else ""
            if quote_depth == 0 and previous in sentence_marks:
                sentences.append("".join(current).strip())
                current = []
        elif char in sentence_marks and quote_depth == 0:
            sentences.append("".join(current).strip())
            current = []

    if current:
        sentences.append("".join(current).strip())
    return [sentence for sentence in sentences if sentence and re.search(r"[\w\u4e00-\u9fff]", sentence)]


def _oralize_sentence(sentence: str) -> str:
    sentence = sentence.strip()
    if not sentence:
        return ""
    sentence = sentence.replace("然而", "可").replace("因此", "所以")
    sentence = sentence.replace("于是", "这一下").replace("随后", "跟着")
    sentence = sentence.replace("忽然", "偏偏就在这个时候")
    sentence = sentence.replace("在一个", "这")
    sentence = sentence.replace("迎来了", "碰上了")
    sentence = sentence.replace("非常", "真").replace("十分", "真")
    sentence = sentence.replace("开始", "这就")
    if _looks_like_dialogue(sentence):
        return sentence
    sentence = re.sub(r"[；;]", "。\n", sentence)
    sentence = re.sub(r"，(?=[^”]{8,})", " / \n", sentence, count=1)
    sentence = _emphasize_picture(sentence)
    if sentence[-1:] in {"。", "！", "？", "!", "?", "”", "』", "」"}:
        return sentence
    if len(sentence) <= 18:
        return f"{sentence}。"
    return f"{sentence}。\n这话听着简单 / 里头可有事。"


def _opening_line(options: PingshuOptions, index: int, total: int, chapter_title: str) -> str:
    if index == 1:
        if "亲子" in options.audience:
            return f"小朋友们，咱们这回书 / 不念稿。\n咱们把《{chapter_title}》这一段——说出来。"
        return f"列位，咱们这回书 / 不照本宣科。\n先从《{chapter_title}》这一段——说起。"
    if index == total:
        return f"书接上文 / 这就到了《{chapter_title}》这段的收口处。"
    return f"书接上文 / 咱们接着说《{chapter_title}》。"


def _setup_hook(first_sentence: str, index: int) -> str:
    if index != 1:
        return "偏偏就在这个时候 / 事儿又拐了一下。"
    if _is_suspense_sentence(first_sentence):
        return "您别急，先听这个气口。\n这事儿一露头 / 后头就不好收。"
    return "先别忙着往下赶。\n咱们把眼前这个画面 / 摆稳了再说。"


def _add_first_turn(sentence: str, options: PingshuOptions) -> str:
    if "亲子" in options.audience:
        return f"这句话要是照着念，也能懂。\n可说书，得让孩子脑子里有画面。\n{sentence}"
    return f"一开场，先把眼前这件事摆明白。\n{sentence}"


def _audience_comment(options: PingshuOptions) -> str:
    if "亲子" in options.audience:
        return "要说这事儿，小孩子听着也明白：胆子是一回事，能不能稳住神儿 / 又是另一回事。"
    if "书馆" in options.audience:
        return "诸位听书听理，热闹在外头，关节在里头。"
    return "诸位，评书最怕平。人一平，事就散；事一散，味儿就没了。"


def _pace_marker(sentence_index: int, sentence: str) -> str:
    if sentence_index % 3 == 0:
        return f"[快]\n{_shorten_for_action(sentence)}"
    return f"{sentence}\n这一停 / 就有味儿了。"


def _dialogue_turn(source: str, sentence: str) -> str:
    if any(word in source for word in ["小声", "低声", "悄悄"]):
        return f"[低声]\n{sentence}"
    if any(word in source for word in ["喊", "叫", "大声"]):
        return f"[快]\n{sentence}"
    return sentence


def _suspense_marker(sentence: str) -> str:
    return f"[慢]\n{sentence}\n这一下不要紧 / 心里可就咯噔一下。"


def _closing_hook(index: int, total: int) -> str:
    if index < total:
        hooks = [
            "这一看不要紧 / 后头的事，可就接上了。\n这口气先别松，咱们往下说。",
            "可坏了。\n偏偏就在这个时候 / 又冒出一件事来。",
            "这事儿到这儿，看着像完了。\n其实啊 / 麻烦才刚露头。",
        ]
        return hooks[(index - 1) % len(hooks)]
    return "这段书说到这儿 / 先把口封住。\n人和事都落了地，可余味——还在。"


def _looks_like_dialogue(sentence: str) -> bool:
    return any(mark in sentence for mark in "“”\"：:")


def _is_action_sentence(sentence: str) -> bool:
    action_words = ["走", "跑", "推", "拉", "拿", "看", "听", "喊", "叫", "冲", "转身", "进", "出", "打开", "关上"]
    return any(word in sentence for word in action_words)


def _is_suspense_sentence(sentence: str) -> bool:
    suspense_words = ["忽然", "突然", "门", "声音", "影", "黑", "信", "看见", "发现", "不知道", "奇怪", "愣"]
    return any(word in sentence for word in suspense_words)


def _shorten_for_action(sentence: str) -> str:
    parts = re.split(r"[，,。]", sentence)
    parts = [part.strip() for part in parts if part.strip()]
    if len(parts) <= 1:
        return sentence
    return "，\n".join(parts[:4]) + "！"


def _emphasize_picture(sentence: str) -> str:
    sentence = re.sub(r"(门)(开了|打开了)", r"\1——\2", sentence)
    sentence = re.sub(r"(看见|发现)", r"\1——", sentence, count=1)
    sentence = re.sub(r"(大厅|房间|门外|头顶|窗外)", r"\1", sentence)
    return sentence
