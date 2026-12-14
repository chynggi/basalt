"""Request-level language output policy router (16 UCD 17.0 profiles) and control-token allow/CH_TOOL builder.

Adapted from Burntgogi/qwen4-35B-lang-output (Apache-2.0).

Supported profiles (16):
  Korean:          ko, ko-cjk
  English & Latin: en, de, fr, es, pl, vi, sr-Latn
  Cyrillic:        ru, uk, sr-Cyrl, ru-strict-script
  Japanese:        ja
  Chinese:         zh-Hans, zh-Hant
"""
from __future__ import annotations

import math
from pathlib import Path
import re

VALID_PROFILES = frozenset((
    "ko", "ko-cjk",
    "en", "de", "fr", "es", "pl", "vi", "sr-Latn",
    "ru", "uk", "sr-Cyrl", "ru-strict-script",
    "ja",
    "zh-Hans", "zh-Hant",
))
VALID_PROFILE_MODES = VALID_PROFILES | frozenset(("off", "auto"))

_EXCLUDED_RE = re.compile(
    r"```.*?```|`[^`\n]+`|https?://\S+|www\.\S+|(?:[A-Za-z]:\\|/(?:home|usr|var|etc|tmp|opt)/)[^\s\"'<>]+",
    re.S | re.I,
)
_HARNESS_TAG_NAMES = (
    "system-reminder", "t3_code_instructions", "environment_context", "tool_result", "tool_response",
    "available_skills", "user_rules", "ADDITIONAL_METADATA", "SYSTEM_MESSAGE", "runtime_info",
    "pull_request_linking", "artifacts", "messaging", "mcp_servers", "subagents", "skills",
)
_HARNESS_BLOCK_RE = re.compile(
    r"<(?P<tag>" + "|".join(_HARNESS_TAG_NAMES) + r")\b[^>]*>.*?</(?P=tag)>",
    re.S | re.I,
)
_USER_REQ_INNER_RE = re.compile(r"<user_request\b[^>]*>(.*?)</user_request>", re.S | re.I)

_SCRIPTS = {
    "hang": re.compile(r"[\u1100-\u11FF\u3130-\u318F\uAC00-\uD7A3]"),
    "han": re.compile(r"[\u3400-\u9FFF\uF900-\uFAFF\U00020000-\U0003347F]"),
    "kana": re.compile(r"[\u3040-\u30FF]"),
    "cyrl": re.compile(r"[\u0400-\u052F]"),
    "latn": re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]"),
}
_ZH_SIMP_CHARS = set("简体验语言书写测试为这国学发时实对会来与从进动经关电现机业点问说长开产高种给义认")
_ZH_TRAD_CHARS = set("簡體言語書寫測試為這國學發時實對會來與從進動經關電現機業點問說長開產高種給義認繁漢")

_WORDS = {k: frozenset(v.split()) for k, v in {
    "en": "the and that this with from for are was were have has not but which would there their about into should however because therefore conclusion summary finally done in of to is it on as by or an at be why how what when where can does do explain describe write sentences",
    "de": "der die das und ist nicht mit eine einen einer einem auf für werden wird auch sich dass oder aber nach über durch kann sind schließlich zusammenfassend",
    "fr": "les des une est que dans pour pas sur avec plus par sont mais comme cette nous vous être fait aussi tout donc enfin cependant",
    "es": "los las una que con por para del como pero más sus sobre este esta también entre desde puede son está porque finalmente embargo",
    "pl": "jest oraz przez dla się nie tak jak lub ale czy też przy przed pod nad bez między podczas ponieważ dlatego również można które który która podsumowanie",
    "vi": "của và là trong cho với không được một các này những người khi đến như nhưng vì nên cuối cùng kết luận",
    "sr-Latn": "je su da za na sa od koji koja koje ili ali kao nije može što tako ovaj ova ovo kroz prema dakle zaključak",
    "ru": "и в не на что с по это как к но из у за от для при или также чтобы если быть может которые однако таким образом итоге",
    "uk": "і в не на що з по це як до але із у за від для при або також щоб якщо бути може які проте отже підсумку",
    "sr-Cyrl": "је су да за на са од који која које ili али као није може што тако овај ова ово кроз према дакле закључак",
}.items()}
_UNIQUE = {
    "ru": set("ыэъё"), "uk": set("іїєґ"), "sr-Cyrl": set("ђјљњћџ"),
    "de": set("äöüß"), "fr": set("àâçéèêëîïôùûüœæ"), "es": set("áéíóúñ¿¡"), "pl": set("ąćęłńóśźż"),
    "sr-Latn": set("čćđšž"), "vi": set("ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ"),
}

_DIRECTIVES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (k, re.compile(p, re.I)) for k, p in (
        ("ko", r"(?:한국어|우리말|한글)(?:로만|만으로|으로만|로|만|으로)\s*(?:답|대답|써|쓰|작성|번역|설명|요약|출력|말해|정리|응답|표시|사용(?:해|하|하세|하라))|\b(?:answer|respond|reply|write|explain|summarize|output|speak|translate(?:\s+\w+){0,3})\s+(?:only\s+)?(?:in|into)\s+Korean\b|\buse\s+Korean\b|\bKorean\s+only\b"),
        ("en", r"(?:영어|영문)(?:로만|만으로|로|만)\s*(?:답|대답|써|쓰|작성|번역|설명|요약|출력|말해|정리)|\b(?:answer|respond|reply|write|explain|summarize|translate(?:\s+\w+){0,3})\s+(?:only\s+)?(?:in|into)\s+English\b"),
        ("de", r"독일어(?:로만|만으로|로|만)\s*(?:답|대답|써|쓰|작성|번역|설명|요약|출력)|\b(?:answer|respond|reply|write|explain|translate(?:\s+\w+){0,3})\s+(?:only\s+)?(?:in|into)\s+German\b|\bauf\s+Deutsch\b"),
        ("fr", r"프랑스어(?:로만|만으로|로|만)\s*(?:답|대답|써|쓰|작성|번역|설명|요약|출력)|\b(?:answer|respond|reply|write|explain|translate(?:\s+\w+){0,3})\s+(?:only\s+)?(?:in|into)\s+French\b|\ben\s+fran[cç]ais\b"),
        ("es", r"스페인어(?:로만|만으로|로|만)\s*(?:답|대답|써|쓰|작성|번역|설명|요약|출력)|\b(?:answer|respond|reply|write|explain|translate(?:\s+\w+){0,3})\s+(?:only\s+)?(?:in|into)\s+Spanish\b|\ben\s+espa[nñ]ol\b"),
        ("vi", r"베트남어(?:로만|만으로|로|만)\s*(?:답|대답|써|쓰|작성|번역|설명|요약|출력)|\b(?:answer|respond|reply|write|explain|translate(?:\s+\w+){0,3})\s+(?:only\s+)?(?:in|into)\s+Vietnamese\b|bằng\s+tiếng\s+Việt"),
        ("ru", r"러시아어(?:로만|만으로|로|만)\s*(?:답|대답|써|쓰|작성|번역|설명|요약|출력|번역해)|\b(?:answer|respond|reply|write|explain|translate(?:\s+\w+){0,3})\s+(?:only\s+)?(?:in|into)\s+Russian\b|на\s+русском"),
        ("uk", r"우크라이나어(?:로만|만으로|로|만)\s*(?:답|대답|써|쓰|작성|번역|설명)|\b(?:answer|respond|reply|write|explain|translate(?:\s+\w+){0,3})\s+(?:only\s+)?(?:in|into)\s+Ukrainian\b|українською"),
        ("pl", r"폴란드어(?:로만|만으로|로|만)\s*(?:답|대답|써|쓰|작성|번역|설명|요약|출력)|\b(?:answer|respond|reply|write|explain|summarize|translate(?:\s+\w+){0,3})\s+(?:only\s+)?(?:in|into)\s+Polish\b|\bpo\s+polsku\b"),
        ("sr-Cyrl", r"\b(?:sr-Cyrl|Serbian\s+Cyrillic)\b|세르비아어\s*키릴"),
        ("sr-Latn", r"\b(?:sr-Latn|Serbian\s+Latin)\b|세르비아어\s*라틴"),
        ("ja", r"일본어(?:로만|만으로|로|만)\s*(?:답|대답|써|쓰|작성|번역|설명|요약|출력)|\b(?:answer|respond|reply|write|explain|translate(?:\s+\w+){0,3})\s+(?:only\s+)?(?:in|into)\s+Japanese\b|日本語で"),
        ("zh-Hans", r"(?:중국어|간체자|간체)(?:로만|만으로|로|만)\s*(?:답|대답|써|쓰|작성|번역|설명|요약|출력)|\b(?:answer|respond|reply|write|explain|translate(?:\s+\w+){0,3})\s+(?:only\s+)?(?:in|into)\s+(?:Simplified\s+)?Chinese\b|用(?:简体)?中文"),
        ("zh-Hant", r"(?:번체자|번체|대만어)(?:로만|만으로|로|만)\s*(?:답|대답|써|쓰|작성|번역|설명|요약|출력)|\b(?:in|into)\s+Traditional\s+Chinese\b|用繁體中文"),
    )
)
_NEG_BEFORE_RE = re.compile(r"(?:\b(?:don'?t|do\s+not|never|not|avoid|stop)\s*)$", re.I)
_NEG_AFTER_RE = re.compile(r"^(?:\w{0,4}(?:하지\s*말|하지\s*마|말고|말아|금지|안\s*돼|않))", re.I)
_ATTR_AFTER_RE = re.compile(r"^(?:된|되는|되어|되서|돼|됐|쓰인|인|적힌|나온|나오는|였던|이었|였|했던)")
_WORD_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF\u0400-\u052F]+")


def _clean_prompt_text(text: str) -> str:
    inner = _USER_REQ_INNER_RE.findall(text)
    s = "\n".join(inner) if inner else text
    s = _HARNESS_BLOCK_RE.sub(" ", s)
    s = _EXCLUDED_RE.sub(" ", s)
    return s


def _match_directive(text: str) -> str | None:
    hits: list[tuple[int, str]] = []
    for lg, pat in _DIRECTIVES:
        for m in pat.finditer(text):
            if _NEG_BEFORE_RE.search(text[max(0, m.start() - 24) : m.start()]):
                continue
            after = text[m.end() : m.end() + 24]
            if _NEG_AFTER_RE.search(after) or _ATTR_AFTER_RE.search(after):
                continue
            hits.append((m.start(), lg))
    if not hits:
        return None
    hits.sort(key=lambda x: x[0])
    return hits[-1][1]


def _pick_by_words(cleaned: str, candidates: tuple[str, ...], default: str) -> str:
    low = cleaned.lower()
    words = _WORD_RE.findall(low)
    best_lg, best_score = default, 0
    for lg in candidates:
        u = _UNIQUE.get(lg)
        uniq_hits = sum(1 for ch in low if ch in u) if u else 0
        wset = _WORDS.get(lg, frozenset())
        word_hits = sum(1 for w in words if w in wset)
        score = uniq_hits * 3 + word_hits * 2
        if score > best_score:
            best_lg, best_score = lg, score
    return best_lg


def detect_profile_from_text(text: str, available: frozenset[str] | None = None) -> str | None:
    """Detect target language profile from the last user turn text across all 16 profiles."""
    cleaned = _clean_prompt_text(text)
    if not cleaned.strip():
        return None
    cand = _match_directive(cleaned)
    if cand is None:
        counts = {k: len(pat.findall(cleaned)) for k, pat in _SCRIPTS.items()}
        hang, han, kana, cyrl, latn = counts["hang"], counts["han"], counts["kana"], counts["cyrl"], counts["latn"]
        if hang >= 2 or (hang >= 1 and hang >= han and kana == 0):
            cand = "ko"
        elif kana >= 2:
            cand = "ja"
        elif han >= 2:
            simp = sum(1 for c in cleaned if c in _ZH_SIMP_CHARS)
            trad = sum(1 for c in cleaned if c in _ZH_TRAD_CHARS)
            cand = "zh-Hant" if trad > simp else "zh-Hans"
        elif cyrl >= 2:
            cand = _pick_by_words(cleaned, ("ru", "uk", "sr-Cyrl"), "ru")
        elif latn >= 4:
            cand = _pick_by_words(cleaned, ("en", "de", "fr", "es", "pl", "vi", "sr-Latn"), "en")
    if cand is None:
        return None
    if available is not None and cand not in available:
        return None
    return cand


def available_profiles(policy_dir: str | Path | None) -> frozenset[str]:
    if not policy_dir:
        return frozenset()
    p = Path(policy_dir)
    if not p.is_dir():
        return frozenset()
    return frozenset(f.stem for f in p.glob("*.q4lp") if f.is_file())


def _single_special_id(tok, tag: str) -> int | None:
    try:
        ids = tok.encode(tag, parse_special=True)
        if len(ids) == 1:
            return int(ids[0])
    except Exception:
        pass
    return None


def resolve_lang_sampling(
    sampling: dict | None,
    *,
    default_profile: str | None,
    policy_dir: str | None,
    tok,
    user_text: str,
    thinking: bool,
    has_tools: bool,
) -> dict | None:
    """Resolve `lang_profile`, `lang_allow`, and `lang_tool` onto a copy of `sampling` when active."""
    if not policy_dir:
        return sampling
    req_prof = (sampling or {}).get("lang_profile")
    mode = req_prof if req_prof is not None else (default_profile or "off")
    if not mode or mode == "off":
        return sampling

    avail = available_profiles(policy_dir)
    if not avail:
        return sampling

    if mode == "auto":
        profile = detect_profile_from_text(user_text, avail)
        if not profile:
            return sampling
    else:
        if mode not in avail:
            return sampling
        profile = mode

    out = dict(sampling or {})
    out["lang_profile"] = profile

    allow_ids: list[int] = []
    if "lang_allow" in out and isinstance(out["lang_allow"], str):
        for part in out["lang_allow"].split(","):
            if part.strip().isdigit():
                allow_ids.append(int(part.strip()))
    if thinking:
        for tag in ("<think>", "</think>"):
            tid = _single_special_id(tok, tag)
            if tid is not None:
                allow_ids.append(tid)
    if has_tools:
        open_id = _single_special_id(tok, "<tool_call>")
        close_id = _single_special_id(tok, "</tool_call>")
        if open_id is not None and close_id is not None and open_id != close_id:
            out.setdefault("lang_tool", f"{open_id},{close_id}")
            allow_ids.append(open_id)
            allow_ids.append(close_id)
    if allow_ids:
        out["lang_allow"] = ",".join(str(x) for x in sorted(set(allow_ids)))
    return out


def validate_lang_fields(req: dict) -> None:
    lp = req.get("lang_profile")
    if lp is not None and lp not in VALID_PROFILE_MODES:
        raise ValueError(f"lang_profile: expected 'off', 'auto', or a valid profile name, not {lp!r}")
    for key in ("lang_mthr", "lang_margin"):
        v = req.get(key)
        if v is not None:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(f"{key}: expected a finite number, not {v!r}")
            if key == "lang_mthr" and float(v) < 0.0:
                raise ValueError(f"lang_mthr: expected >= 0, not {v!r}")
