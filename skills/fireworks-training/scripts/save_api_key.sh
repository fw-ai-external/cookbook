#!/usr/bin/env bash
# Create a Fireworks API key that expires in 30 days and save it to
# <project folder>/.env without printing it.
#
# Usage: bash save_api_key.sh <project folder> [account id]
#
# Run it in your own terminal, not through a coding agent: firectl refuses to
# create keys inside an agent. The key belongs to the account you name, or to
# firectl's default account. The script signs in if needed (checked with
# api-key list, since whoami passes on a sign-in that is too old), makes sure
# git ignores .env, replaces any FIREWORKS_API_KEY line in .env (keeping the
# other lines), and keeps .env readable only by you.
set -euo pipefail

dir="${1:?usage: bash save_api_key.sh <project folder> [account id]}"
account=(); [ -n "${2:-}" ] && account=(-a "$2")
cd "$dir"

for f in .env .gitignore; do
  if [ -L "$f" ] || { [ -e "$f" ] && [ ! -f "$f" ]; }; then
    echo "$f is a link or not a regular file. Replace it with a plain file, then run this again. No key was created." >&2
    exit 1
  fi
done

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  if git ls-files --error-unmatch .env >/dev/null 2>&1; then
    echo ".env is committed to git, so a key saved there would be committed." >&2
    echo "Untrack it first (git rm --cached .env), then run this again. No key was created." >&2
    exit 1
  fi
fi
if ! grep -qxF .env .gitignore 2>/dev/null; then
  [ -s .gitignore ] && [ -n "$(tail -c 1 .gitignore)" ] && echo >> .gitignore
  echo .env >> .gitignore
fi
if git rev-parse --is-inside-work-tree >/dev/null 2>&1 && ! git check-ignore -q .env; then
  echo "git would still commit .env (look for a rule like !.env in your .gitignore files)." >&2
  echo "Fix that, then run this again. No key was created." >&2
  exit 1
fi

# Plain signin, without the account: firectl's older sign-in treats an account
# argument as that account's SSO and fails for an account without SSO.
firectl api-key list ${account[@]+"${account[@]}"} >/dev/null 2>&1 || firectl signin

expire="$(python3 -c 'import datetime as d; print(d.date.today() + d.timedelta(days=30))')"
firectl api-key create ${account[@]+"${account[@]}"} --key-name "coding-agent-$(date +%Y%m%d)" --expire-time "$expire" -o json |
python3 -c '
import json, os, re, sys, tempfile
try:
    key = json.load(sys.stdin)["key"]
except Exception:
    sys.exit("No key was created (see the firectl error above). .env is unchanged.")
lines = open(".env").read().splitlines() if os.path.exists(".env") else []
lines = [l for l in lines if not re.match(r"\s*(export\s+)?FIREWORKS_API_KEY\s*=", l)]
# mkstemp creates the file readable only by you, so the key is never in a
# file others can read; os.replace then swaps it in for .env.
# If the write is interrupted, finally deletes the temporary file so no copy
# of the key is left where git could commit it.
fd, tmp = tempfile.mkstemp(dir=".", prefix=".env.")
try:
    with os.fdopen(fd, "w") as f:
        f.write("\n".join(lines + ["FIREWORKS_API_KEY=" + key]) + "\n")
    os.replace(tmp, ".env")
finally:
    if os.path.exists(tmp):
        os.unlink(tmp)
print("Saved a new 30-day key to " + os.path.abspath(".env") + " (not printed).")'
