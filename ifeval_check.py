# -*- coding: utf-8 -*-
# Version: 0.1.0
"""IFEval 指示チェッカ (標準ライブラリのみの再実装)。

公式実装 (google-research IFEval) の instruction_id 25 種に対応する。
公式と完全一致は保証しない (特に response_language は公式の
langdetect の代わりに文字種+ストップワード判定)。ただし両モデルに
同一チェッカを当てる対応比較では、絶対値のずれは相殺される。
未知の instruction_id は False でなく None を返し、採点不能として
表に出す (黙って 0 点にしない)。
"""
import json
import re

_REL = {
    "less than": lambda a, b: a < b,
    "at least": lambda a, b: a >= b,
    "at most": lambda a, b: a <= b,
    "exactly": lambda a, b: a == b,
    "around": lambda a, b: abs(a - b) <= max(1, round(b * 0.1)),
}


def _rel(kw, value, key_num="num_words"):
    rel = kw.get("relation") or "at least"
    target = kw.get(key_num)
    if target is None:
        return None
    fn = _REL.get(rel)
    return fn(value, target) if fn else None


def _words(text):
    return re.findall(r"\b\w+\b", text)


def _sentences(text):
    # 公式は nltk sent_tokenize。ここでは終端記号分割で近似。
    parts = [p for p in re.split(r"[.!?]+(?:\s|$)", text.strip()) if p.strip()]
    return len(parts)


# response_language 用: 文字種で判別できる言語と、ラテン文字言語の
# ストップワード (公式 langdetect の代替・近似)。
_SCRIPT = {
    "ja": r"[぀-ヿ]", "ko": r"[가-힣]", "zh": r"[一-鿿]",
    "ar": r"[؀-ۿ]", "hi": r"[ऀ-ॿ]", "bn": r"[ঀ-৿]",
    "ta": r"[஀-௿]", "te": r"[ఀ-౿]", "kn": r"[ಀ-೿]",
    "ml": r"[ഀ-ൿ]", "gu": r"[઀-૿]", "pa": r"[਀-੿]",
    "ru": r"[Ѐ-ӿ]", "uk": r"[Ѐ-ӿ]", "bg": r"[Ѐ-ӿ]",
    "el": r"[Ͱ-Ͽ]", "th": r"[฀-๿]", "he": r"[֐-׿]",
    "fa": r"[؀-ۿ]", "ur": r"[؀-ۿ]",
}
_STOP = {
    "en": "the of and to in is you that it he was for on are with as his they".split(),
    "es": "el la de que y en un es se no te lo le da su por son con para".split(),
    "fr": "le la de des un une est et les du que dans qui il ne se pas ce".split(),
    "de": "der die und in den von zu mit sich des auf für ist im dem nicht".split(),
    "it": "il di che e la per un in con del sono le si dei a da lo come".split(),
    "pt": "o a de que e do da em um para com não uma os no se na por".split(),
    "nl": "de het een van ik te dat die in een hij het niet zijn is".split(),
    "sv": "och det att i en jag hon som han på den med var sig för så".split(),
    "fi": "ja on se että ei kun niin kuin mutta ovat oli hän jo myös".split(),
    "id": "yang dan di ini itu dengan untuk tidak dari adalah pada akan".split(),
    "vi": "và của là trong một có không người được cho các đã này".split(),
    "tr": "bir ve bu da ne çok için gibi daha en hiç kadar sonra".split(),
    "pl": "i w z na nie do się że to jest jak ale po za co".split(),
    "ro": "și în la de un o pe că cu din pentru mai fost sunt".split(),
}


def _language_ok(text, lang):
    if not lang:
        return None
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    if lang in _SCRIPT:
        n = len(re.findall(_SCRIPT[lang], text))
        return n / len(letters) > 0.3
    if lang in _STOP:
        ws = [w.lower() for w in _words(text)]
        scores = {k: sum(ws.count(s) for s in v) for k, v in _STOP.items()}
        best = max(scores, key=scores.get)
        return scores[best] > 0 and best == lang
    return None


def check_one(instruction_id, kw, text, prompt=""):
    """1 指示の判定。True/False、対応外は None。"""
    kw = kw or {}
    body = text.strip()
    low = body.lower()
    iid = instruction_id

    if iid == "keywords:existence":
        return all(k.lower() in low for k in kw.get("keywords", []))
    if iid == "keywords:frequency":
        n = low.count((kw.get("keyword") or "").lower())
        return _rel(kw, n, "frequency")
    if iid == "keywords:forbidden_words":
        return not any(k.lower() in low for k in kw.get("forbidden_words", []))
    if iid == "keywords:letter_frequency":
        n = low.count((kw.get("letter") or "").lower())
        return _rel(kw, n, "let_frequency")
    if iid == "language:response_language":
        return _language_ok(body, kw.get("language"))
    if iid == "length_constraints:number_sentences":
        return _rel(kw, _sentences(body), "num_sentences")
    if iid == "length_constraints:number_paragraphs":
        paras = [p for p in re.split(r"\n\s*\n|\*\*\*", body) if p.strip()]
        return _rel(kw, len(paras), "num_paragraphs")
    if iid == "length_constraints:number_words":
        return _rel(kw, len(_words(body)), "num_words")
    if iid == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        n, first = kw.get("nth_paragraph"), (kw.get("first_word") or "")
        if not n or n > len(paras):
            return False
        ws = _words(paras[n - 1])
        return bool(ws) and ws[0].lower() == first.lower()
    if iid == "detectable_content:number_placeholders":
        n = len(re.findall(r"\[[^\]]+\]", body))
        return _rel(kw, n, "num_placeholders")
    if iid == "detectable_content:postscript":
        marker = kw.get("postscript_marker") or "P.S."
        return marker.lower() in low
    if iid == "detectable_format:number_bullet_lists":
        n = len(re.findall(r"^\s*\*\s", body, re.M))
        return _rel(kw, n, "num_bullets")
    if iid == "detectable_format:constrained_response":
        return any(p in body for p in
                   ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    if iid == "detectable_format:number_highlighted_sections":
        n = len(re.findall(r"\*[^*\n]+\*", body))
        return _rel(kw, n, "num_highlights")
    if iid == "detectable_format:multiple_sections":
        splitter = kw.get("section_spliter") or kw.get("section_splitter") or "SECTION"
        n = len(re.findall(re.escape(splitter) + r"\s*\d+", body, re.I))
        return _rel(kw, n, "num_sections")
    if iid == "detectable_format:json_format":
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", body)
        try:
            json.loads(s)
            return True
        except Exception:
            return False
    if iid == "detectable_format:title":
        return bool(re.search(r"<<[^>]+>>", body))
    if iid == "combination:two_responses":
        parts = [p.strip() for p in body.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]
    if iid == "combination:repeat_prompt":
        rep = kw.get("prompt_to_repeat") or ""
        return bool(rep) and body.startswith(rep)
    if iid == "startend:end_phrase":
        phrase = kw.get("end_phrase") or ""
        return bool(phrase) and body.rstrip('." ').endswith(phrase.rstrip('." '))
    if iid == "startend:quotation":
        return body.startswith('"') and body.endswith('"') and len(body) > 1
    if iid == "change_case:capital_word_frequency":
        n = len([w for w in _words(body) if w.isupper() and len(w) > 1])
        return _rel(kw, n, "capital_frequency")
    if iid == "change_case:english_capital":
        return body == body.upper() and any(c.isalpha() for c in body)
    if iid == "change_case:english_lowercase":
        return body == body.lower() and any(c.isalpha() for c in body)
    if iid == "punctuation:no_comma":
        return "," not in body
    if iid == "first_word_answer:first_word_answer":
        first = (_words(body) or [""])[0].lower()
        return first in ("yes", "no")
    return None


def score_ifeval(task, text):
    """(正誤 or None, 詳細)。全指示を満たせば True (公式 strict 相当)。
    対応外の指示が混ざる場合は None (採点不能として表に出す)。"""
    ids = task.get("instruction_id_list") or []
    kws = task.get("kwargs") or []
    if not ids:
        return None, "no_instruction_ids"
    results = []
    for i, iid in enumerate(ids):
        kw = kws[i] if i < len(kws) else {}
        # datasets 経由だと kwargs の値が None 埋めされることがある
        kw = {k: v for k, v in (kw or {}).items() if v is not None}
        r = check_one(iid, kw, text, task.get("prompt", ""))
        results.append((iid, r))
    if any(r is None for _, r in results):
        unknown = [i for i, r in results if r is None]
        return None, f"unsupported={unknown}"
    failed = [i for i, r in results if not r]
    return not failed, ("failed=" + ",".join(failed)) if failed else "all_ok"
