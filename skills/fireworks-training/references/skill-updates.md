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

The check never blocks the user's task, and you ask about updating at most
once per session. Run the check once per skill per session. After a handoff
(for example research to configure), run it again with the new skill's name
unless this session already checked that skill.
