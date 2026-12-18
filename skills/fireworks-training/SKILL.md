---
name: fireworks-training
description: >-
  Compatibility redirect and shared reference carrier for the Fireworks
  training skills. Use research to choose method, data, evaluation, and a
  cookbook entry; use configure to plan and run training; use debug for stuck,
  failed, or low-quality runs; use migrate-tinker to port an existing Tinker
  loop. Keep this skill installed so the entry
  skills can load its progressive references.
---

# Fireworks training

Choose the workflow that fits the task:

| Goal | Skill |
|---|---|
| Choose method, data, evaluation, and cookbook entry | `research` |
| Plan, run, monitor, deploy, or resume training | `configure` |
| Diagnose a failed, stuck, or low-quality run | `debug` |
| Port an existing Tinker loop to native Fireworks | `migrate-tinker` |

Do not execute a training workflow from this file. Route to the matching skill.

This directory also carries shared detailed references used by `configure` and
`debug`. Cursor and Codex installs must include `fireworks-training` alongside
the entry skills.

## Contributing studies

Keep study code, tests and notebooks in `case-studies/training/`. Studies can
import the training Cookbook. Never import a study from the Cookbook or SDK.
Never commit or upload archives directly to this repository, including ZIP,
tarballs, compressed datasets, wheels or renamed archives. Use versioned
external storage and commit the URL, SHA-256, license and retrieval instructions.
The six existing v2 study ZIPs are frozen exceptions. Do not replace or extend them.
Run `python -m unittest discover -s tests` from the Cookbook repository root.
