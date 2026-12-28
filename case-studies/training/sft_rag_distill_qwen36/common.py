"""Shared pieces for the study: API calls, list prices, leak metrics, prompt formats and JSONL I/O.

Standard library only, so every data script runs without the cookbook installed. Only
``train.py`` needs the cookbook package.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

# Default models. Every script takes them as CLI options.
BASE_MODEL = "accounts/fireworks/models/qwen3p6-35b-a3b"
GENERATOR = "accounts/fireworks/models/deepseek-v4p1-flash-1214"  # writes documents and questions
TEACHER = "accounts/fireworks/models/glm-5p3-flash"  # writes the training answers (MIT license)
FILTER_JUDGE = "accounts/fireworks/models/qwen3p8-max"  # faithfulness filter, not an eval judge
EVAL_JUDGES = ("accounts/fireworks/models/kimi-k3", "accounts/fireworks/models/deepseek-v4p1-flash-1214")

# Serverless list prices in $ per 1M tokens (input, cached input, output), read from
# https://fireworks.ai/pricing when the study ran. Check the page before relying on them.
PRICES = {
    "deepseek-v4p1-flash-1214": (0.15, 0.003, 0.60),
    "glm-5p3-flash": (0.15, 0.03, 0.50),
    "qwen3p8-max": (2.00, 0.25, 6.00),
    "kimi-k3": (3.00, 0.30, 15.00),
}
SFT_PRICE_PER_M = 2.14  # serverless LoRA SFT on Qwen3.6-35B-A3B, $ per 1M trained tokens
CHARS_PER_TOKEN = 2.2  # rough average for the mixed English/Japanese prompts in this study


def est_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN) + 1


def price_of(model: str) -> tuple[float, float, float] | None:
    """List price for a model id, or None when it is not in PRICES (a deployment, or a model added later)."""
    return PRICES.get(model.split("#")[0].split("/")[-1])


def usd(model: str, usage: dict | None) -> float:
    """Per-token cost of one response; 0 for models without a list price (a deployment bills GPU time)."""
    p = price_of(model)
    if p is None:
        return 0.0
    u = usage or {}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    return ((u.get("prompt_tokens", 0) - cached) * p[0] + cached * p[1] + u.get("completion_tokens", 0) * p[2]) / 1e6


def estimate_usd(model: str, input_tokens: float, output_tokens: float) -> float | None:
    """Upper-bound estimate with all input billed as uncached; None when the model has no list price."""
    p = price_of(model)
    if p is None:
        return None
    return (input_tokens * p[0] + output_tokens * p[2]) / 1e6


def sum_estimates(costs: list[float | None]) -> float | None:
    """Total of several estimates; None if any part has no list price."""
    return None if any(c is None for c in costs) else sum(costs)


def confirm_paid(what: str, cost: float | None, yes: bool) -> None:
    """Print the estimate and stop unless the caller passed --yes."""
    if cost is None:
        print(f"{what}: cost unknown. A model here has no list price in common.PRICES (a deployment is billed "
              "for its GPU time instead); check https://fireworks.ai/pricing.")
    else:
        print(f"{what}: estimated ${cost:,.2f} at list prices (an estimate, not a quote).")
    if not yes:
        print("Nothing was sent. Rerun with --yes to make these paid API calls.")
        sys.exit(0)


def api_key() -> str:
    key = os.environ.get("FIREWORKS_API_KEY", "").strip()
    if not key:
        sys.exit("Set FIREWORKS_API_KEY in your environment (never paste it into code or a notebook).")
    return key


def api_url() -> str:
    """Chat completions URL, read at call time so FIREWORKS_BASE_URL can be set after import."""
    return os.environ.get("FIREWORKS_BASE_URL", "https://api.fireworks.ai").rstrip("/") + "/inference/v1/chat/completions"


def chat(body: dict, timeout: float = 900, tries: int = 5) -> dict:
    """POST one chat completion and return the JSON response. Retries 429, 5xx and timeouts."""
    data = json.dumps(body).encode()
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + api_key()}
    last = ""
    for attempt in range(tries):
        req = urllib.request.Request(api_url(), data, headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"
            if e.code in (400, 401, 403, 404):
                raise RuntimeError(last) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = repr(e)
        if attempt < tries - 1:
            time.sleep(min(60, 5 * 2**attempt))
    raise RuntimeError(last)


def with_reasoning(body: dict, effort: str) -> dict:
    """Set reasoning_effort, or leave it to the model's default when effort is "default".

    Some models reject some values (GLM 5.3 Flash always thinks and rejects "none"), so every script
    that calls a configurable model takes --reasoning-effort.
    """
    if effort != "default":
        body["reasoning_effort"] = effort
    return body


def fingerprint(*parts) -> str:
    """Short stable hash of JSON-serializable inputs. Cached rows store it, so a changed prompt, model,
    seed or answer is recomputed on resume instead of being silently reused."""
    blob = json.dumps(parts, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def parse_json_object(text) -> dict:
    """The one JSON object in a reply; prose around it is fine. A reply with several top-level objects (an
    example and the real answer, say) is ambiguous, so it raises ValueError and the caller retries it."""
    if not isinstance(text, str):
        raise ValueError(f"reply content is {type(text).__name__}, not text")
    decoder = json.JSONDecoder()
    found = []
    start = text.find("{")
    while start != -1:
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
            continue
        if isinstance(obj, dict):
            found.append(obj)
        start = text.find("{", end)
    if not found:
        raise ValueError("no JSON object in response")
    if len(found) > 1:
        raise ValueError(f"reply has {len(found)} JSON objects; expected one")
    return found[0]


def strip_think(text: str) -> str:
    """The answer without <think> blocks: what judges see and what judgments are keyed on."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def overall_score(scores: dict) -> float:
    """A judge's overall score as a float; raises ValueError unless it is a finite number from 1 to 10."""
    try:
        value = float(scores["overall"])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"no numeric overall score: {e!r}") from None
    if not 1 <= value <= 10:  # also rejects NaN
        raise ValueError(f"overall score {value} is not between 1 and 10")
    return value


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# --- leak metrics ------------------------------------------------------------------------------------------
# An answer "leaks" English when it contains a lowercase English word of 4+ letters that is not a
# unit or an organism name. Abbreviations (eGFR, HbA1c) and capitalised trial names are allowed.
_EN_WORD = re.compile(r"(?<![A-Za-z])[a-z]{4,}(?![A-Za-z])")
_OTHER_SCRIPT = re.compile(r"[가-힯Ѐ-ӿ฀-๿؀-ۿऀ-ॿ]")
_ALLOWED_LOWER = {"mmol", "kcal", "mmhg", "week", "weeks", "days", "difficile", "aeruginosa", "pneumoniae",
                  "aureus", "influenzae", "coli", "pylori"}


def _not_japanese_kanji(ch: str) -> bool:
    """A CJK ideograph that Shift-JIS cannot encode is almost always a Simplified Chinese form."""
    if not ("㐀" <= ch <= "鿿"):
        return False
    try:
        ch.encode("cp932")
    except UnicodeEncodeError:
        return True
    return False


def leak_metrics(text: str) -> dict:
    text = strip_think(text)
    english = [w for w in _EN_WORD.findall(text) if w not in _ALLOWED_LOWER]
    other = sum(_not_japanese_kanji(c) for c in text) + len(_OTHER_SCRIPT.findall(text))
    return {"en_words": len(english), "other_script": other, "chars": len(text)}


# --- prompt formats ----------------------------------------------------------------------------------------
# Training mixes three formats so the model learns "answer in clean Japanese from whatever context
# arrives" rather than one template. Evaluation uses STANDARD, the format you would serve. Replace
# STANDARD_SYSTEM with your own production system prompt.
STANDARD_SYSTEM = """あなたは日本の医師を支援する医療情報アシスタントです。ユーザーのメッセージには、検索で取得した参考資料と医師からの質問が含まれます。

回答のルール：
- 参考資料に書かれている内容だけを根拠にしてください。一般知識で補ったり推測したりしないでください。
- 資料には英語のものと日本語のものがあります。回答は必ず自然で正確な日本語で書いてください。英語の文や単語をそのまま残さないでください（eGFR、HbA1cなどの一般的な略語、単位、試験名は除く）。
- 薬剤名は日本で一般的なカタカナの一般名を使ってください。
- 数値・用量・閾値・推奨の向きは資料のとおりに書き、どの薬剤・どの患者集団についての記載かを取り違えないでください。
- 質問と関係のない資料（別のテーマの資料）は使わないでください。
- 質問の一部に資料が答えていない場合は、その点を「資料には記載がありません」と明記してください。
- 忙しい医師が短時間で読めるよう、見出しや箇条書きで整理してください。形式や分量の指定があればそれに従ってください。"""

MINIMAL_SYSTEMS = [
    "参考資料のみに基づいて、医師向けに日本語で回答してください。資料にない内容は書かないでください。",
    "You answer physicians' questions using only the retrieved documents. Always answer in Japanese.",
]
VARIED_SYSTEMS = [
    "You are a clinical knowledge assistant for physicians in Japan. Read the retrieved documents and write a clear, "
    "well-structured answer in Japanese. If the documents do not cover something, say so.",
    "あなたは医師向けの医療情報アシスタントです。提供された資料の内容だけを根拠に、正確で読みやすい日本語で回答してください。",
    "",  # no system prompt; the instruction goes in the user turn
]
NO_SYSTEM_PREFIX = "以下の資料を参考に、医師からの質問に日本語で答えてください。資料にないことは書かないでください。"
LENGTH_HINTS = ["", "", "", "回答は800字程度にまとめてください。", "要点を絞って簡潔に答えてください。",
                "1,200字以内でまとめてください。"]
FORMAT_WEIGHTS = {"standard": 0.40, "minimal": 0.25, "varied": 0.35}


def documents_block(docs: list[str], style: int = 0) -> str:
    if style == 0:
        parts = ["# 参考資料", ""] + [f'<document id="{n}">\n{d}\n</document>\n' for n, d in enumerate(docs, 1)]
    elif style == 1:
        parts = ["# Documents", ""] + [f"[{n}]\n{d}\n" for n, d in enumerate(docs, 1)]
    else:
        parts = ["## 検索結果", ""] + [f"### 資料{n}\n{d}\n" for n, d in enumerate(docs, 1)]
    return "\n".join(parts)


def build_messages(question: str, docs: list[str], fmt: str, rng: random.Random | None = None) -> list[dict]:
    """Chat messages (without the answer) for one RAG prompt in the given format."""
    if fmt == "standard":
        user = f"{documents_block(docs, 0)}\n# 質問\n{question}"
        return [{"role": "system", "content": STANDARD_SYSTEM}, {"role": "user", "content": user}]
    if rng is None:
        raise ValueError(f"format {fmt!r} needs an rng")
    if fmt == "minimal":
        user = f"{documents_block(docs, 1)}\nQuestion: {question}"
        return [{"role": "system", "content": rng.choice(MINIMAL_SYSTEMS)}, {"role": "user", "content": user}]
    if fmt == "varied":
        system = rng.choice(VARIED_SYSTEMS)
        hint = rng.choice(LENGTH_HINTS)
        q = question + (f"\n{hint}" if hint else "")
        block = documents_block(docs, rng.randrange(3))
        user = f"質問：{q}\n\n{block}" if rng.random() < 0.15 else f"{block}\n質問：{q}"
        if not system:
            return [{"role": "user", "content": f"{NO_SYSTEM_PREFIX}\n\n{user}"}]
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]
    raise ValueError(f"unknown format {fmt!r}; expected one of {sorted(FORMAT_WEIGHTS)}")


def pick_format(rng: random.Random) -> str:
    names = list(FORMAT_WEIGHTS)
    return rng.choices(names, [FORMAT_WEIGHTS[n] for n in names])[0]
