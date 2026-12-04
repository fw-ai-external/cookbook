#!/usr/bin/env python3
"""Load a promoted LoRA onto serverless inference (SMI).

Promotion makes a model READY in the registry but not callable until this step.
Prefers the control-plane API (works in agent environments where ``firectl``
mutations are blocked). Falls back to ``firectl model load-lora --serverless``.

Usage (from ``training/``)::

    python -m training.examples.skill_to_weights.deploy_smi --model-id skill-pep8-sft
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time

import requests

from .common import API_ROOT, account_id, load_env, model_resource, print_agent_summary


def _api_headers() -> dict[str, str]:
    key = os.environ.get("FIREWORKS_API_KEY")
    if not key:
        raise RuntimeError("FIREWORKS_API_KEY is not set")
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def _load_via_api(resource: str, acct: str, *, wait: bool) -> str:
    url = f"{API_ROOT}/v1/accounts/{acct}/deployedModels"
    body = {"model": resource, "serverless": True}
    print(f"POST {url} serverless=true model={resource}", flush=True)
    response = requests.post(url, headers=_api_headers(), json=body, timeout=120)
    if response.status_code >= 400:
        raise RuntimeError(f"deployedModels create failed ({response.status_code}): {response.text[:400]}")
    row = response.json()
    deployed = row.get("name") or ""
    state = row.get("state") or ""
    print(f"deployedModel: {deployed} state={state}", flush=True)
    if wait and deployed:
        deadline = time.time() + 600
        while time.time() < deadline:
            if state in {"READY", "DEPLOYED"}:
                break
            if state == "FAILED":
                raise RuntimeError(f"SMI deploy failed: {row}")
            time.sleep(5)
            got = requests.get(f"{API_ROOT}/v1/{deployed}", headers=_api_headers(), timeout=60)
            got.raise_for_status()
            row = got.json()
            state = row.get("state") or ""
            print(f"  poll state={state}", flush=True)
        if state not in {"READY", "DEPLOYED"}:
            raise RuntimeError(f"SMI deploy timed out in state={state}")
    return resource


def _load_via_firectl(resource: str, acct: str, *, wait: bool) -> str:
    if shutil.which("firectl") is None:
        raise RuntimeError("firectl is not on PATH")
    short = resource.rsplit("/", 1)[-1]
    cmd = ["firectl", "-a", acct, "model", "load-lora", short, "--serverless"]
    if wait:
        cmd.append("--wait")
    print(f"running: {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"load-lora failed ({result.returncode}): {detail or ' '.join(cmd)}")
    return resource


def load_lora_serverless(model_id: str, *, account: str | None = None, wait: bool = True) -> str:
    """Load the promoted adapter onto SMI; return the model resource name."""
    acct = account or account_id()
    resource = model_resource(model_id, acct)
    try:
        return _load_via_api(resource, acct, wait=wait)
    except Exception as api_exc:  # noqa: BLE001 - fall through to firectl with context
        print(f"API SMI path failed ({type(api_exc).__name__}: {api_exc}); trying firectl", flush=True)
        try:
            return _load_via_firectl(resource, acct, wait=wait)
        except Exception as cli_exc:  # noqa: BLE001
            raise RuntimeError(
                f"SMI load failed via API and firectl.\n"
                f"API: {api_exc}\n"
                f"firectl: {cli_exc}\n"
                f"Manual: firectl -a {acct} model load-lora {resource.rsplit('/', 1)[-1]} --serverless --wait"
            ) from cli_exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", required=True, help="Promoted model id (short or accounts/.../models/...).")
    p.add_argument("--account", default=None, help="Fireworks account id (default: FIREWORKS_ACCOUNT_ID / firectl).")
    p.add_argument("--no-wait", action="store_true", help="Do not wait for DEPLOYED/READY.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    load_env()
    resource = load_lora_serverless(args.model_id, account=args.account, wait=not args.no_wait)
    print_agent_summary(
        promoted_model=resource,
        smi_status="READY" if not args.no_wait else "SUBMITTED",
        method="deploy_smi",
        skill="n/a",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
