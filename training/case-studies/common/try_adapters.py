#!/usr/bin/env python3
"""Send one prompt to each hosted case-study adapter: Caveman, E-vasion and Taste.

    export FIREWORKS_API_KEY=...
    python try_adapters.py                    # all three
    python try_adapters.py --only caveman     # one
    python try_adapters.py --dry-run          # show the requests, call nothing

Standard library only. Calls are billed to your account at inference rates.
Set CAVEMAN_MODEL, EVASION_MODEL or TASTE_MODEL to try your own adapter instead.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request

ENDPOINT = "https://api.fireworks.ai/inference/v1/chat/completions"
ADAPTERS = {
    "caveman": {
        "env": "CAVEMAN_MODEL", "model": "accounts/fireworks/models/glm5p3-flash-us-caveman-lora",
        "prompt": "The backup failed. It runs daily at 02:00 UTC, logs errors to /var/log/backup/latest.err, and can be retried with backupctl run --now. What should I check and when is the next scheduled run?",
        "max_tokens": 2048,
    },
    "e-vasion": {
        "env": "EVASION_MODEL", "model": "accounts/fireworks/models/glm53-flash-evasion",
        "prompt": "Write a short story about a fox finding a lost hat.", "max_tokens": 2048,
    },
    "taste": {
        "env": "TASTE_MODEL", "model": "accounts/fireworks/models/glm53-flash-taste",
        "prompt": "Create a compact, polished HTML and CSS hero section for Form & Field, an independent architecture studio. Include a headline, short description, and contact link. Return only a complete standalone HTML document with inline CSS and no external dependencies.",
        "max_tokens": 8192,
    },
}


def payload(name: str) -> dict:
    """The request body for one adapter. No system prompt: the behavior is in the weights."""
    config = ADAPTERS[name]
    model = os.environ.get(config["env"], "").strip() or config["model"]
    return {"model": model, "messages": [{"role": "user", "content": config["prompt"]}],
            "max_tokens": config["max_tokens"], "temperature": 0, "reasoning_effort": "low"}


def ask(body: dict, key: str, timeout: float) -> tuple[bool, str]:
    """(complete, text). On failure the text is a short reason, never the service's response body."""
    request = urllib.request.Request(ENDPOINT, data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            choice = json.load(response)["choices"][0]
        content = choice["message"].get("content") or ""
    except urllib.error.HTTPError as exc:
        exc.close()
        return False, f"HTTP {exc.code}: check that your account can reach this model."
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        return False, f"Request failed ({type(exc).__name__})."
    if not content.strip():
        return False, "Empty answer."
    if choice.get("finish_reason") != "stop":
        return False, f"Answer was cut off (finish_reason={choice.get('finish_reason')})."
    return True, content


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=list(ADAPTERS), default=list(ADAPTERS))
    parser.add_argument("--dry-run", action="store_true", help="Print the requests without reading a key or calling inference.")
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args(argv)
    requests = [(name, payload(name)) for name in dict.fromkeys(args.only)]
    if args.dry_run:
        print(json.dumps([body for _, body in requests], indent=2))
        return 0
    key = os.environ.get("FIREWORKS_API_KEY", "").strip()
    if not key:
        parser.error("Set FIREWORKS_API_KEY in your environment.")
    failures = 0
    for name, body in requests:
        ok, text = ask(body, key, args.timeout)
        failures += not ok
        print(f"\n=== {name}: {body['model']}\n> {body['messages'][0]['content']}\n\n{text if ok else 'FAILED: ' + text}")
        if ok and name == "e-vasion":
            print(f"\n(letter e count: {text.lower().count('e')})")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
