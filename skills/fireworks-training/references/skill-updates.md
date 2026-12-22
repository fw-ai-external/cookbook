# Skill updates

Installed skills don't update on their own. Once per session, before the first
plan, question, or command, check that they match the published ones. Fill in
`<FIREWORKS_TRAINING_DIR>`, the installed `fireworks-training` skill folder
(the one holding this `references/` folder), and `<SKILL>`, the entry skill
you are following (`research`, `configure`, `debug`, or `migrate-tinker`). Use
`python` where `python3` doesn't exist. Run it exactly as shown, as one
command, without `cd` or other commands around it, so a user can allow it
once.

```bash
python3 "<FIREWORKS_TRAINING_DIR>/scripts/check_skills_current.py" <SKILL>
```

The script reads only the file list of fw-ai-external/cookbook main with git,
compares it with the installed files, and changes nothing. Without network
access the result is `unknown`. The first word of its output decides what to
do:

- `current` or `unknown`: continue without mentioning it. Treat the check as
  `unknown` too when it errors, is denied, prints anything else, or runs for
  more than a minute.
- `outdated`: tell the user in one line, for example "Newer Fireworks
  training skills are published."
  - When the output prints update commands, ask "Update them now?", with
    any warning the output gives (such as local edits being replaced). On no,
    continue with the installed skills. On yes, run only the printed commands
    (from the project folder, when the output names one) and follow the
    output's next step: in Claude Code, ask the user to run `/reload-plugins`.
    Until the session has the new skills loaded, read each skill's
    `SKILL.md`, and the files it links, from the folder the output names,
    including any skill you hand off to later. Don't ask the user to restart.
    If an update command fails, tell the user in one line and continue with
    the installed skills. Don't retry, and don't try other fixes such as
    deleting folders or running git. Don't update again in the same
    session, even if a later check still says `outdated`.
  - When it prints no command, tell the user how to reinstall, as it says, and
    continue with the installed skills.

The check never blocks the user's task, and you ask about updating the skills
at most once per session. Run the check once per skill per session. After a handoff
(for example research to configure), run it again with the new skill's name
unless this session already checked that skill.

## SDK updates

The Training SDK (`fireworks-ai`) and `fireworks-training-cookbook` in a
project's `.venv` don't update on their own either. Once per session, right
after the skills check, run the check below. Fill in `<PROJECT_ENV>`, the
absolute path of the project's environment folder (usually
`<project folder>/.venv`). Run it exactly as shown, as one command, without
`cd` or other commands around it:

```bash
python3 "<FIREWORKS_TRAINING_DIR>/scripts/check_sdk_current.py" "<PROJECT_ENV>"
```

It reads the installed versions from the package files in that folder,
without running anything from the project, compares them with the newest
releases on PyPI, and changes nothing. The first word of the output decides
what to do, as for the skills check:

- `current` or `unknown`: continue without mentioning it. `unknown` also
  covers a project with no `.venv` yet (setup installs the newest) and an
  install from a local checkout.
- `outdated`: tell the user in one line which package is behind.
  - When the output prints an update command, ask "Update it now?". On yes,
    run only that command, then tell the user the version pip reports on its
    last line (`Successfully installed ...`); don't run the check again. If
    it fails, tell the user in one line and continue with the installed
    packages; don't retry or try other fixes.
  - When it prints no command, don't offer to update; continue with the
    installed packages.
  - Don't offer while a run you started in this session is still going, or when
    the user is resuming or comparing against an earlier run: that run's
    results depend on its SDK version. Mention the newer version once instead.

Run the SDK check once per session, not again after a handoff. Like the
skills check, its question comes before the privacy notice and isn't one of
the skill's structured questions.
