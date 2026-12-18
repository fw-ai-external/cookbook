"""Check two freshly built wheels without installing optional training dependencies."""

import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "fireworks_training_case_studies"


def verify(directory: Path) -> None:
    studies = ROOT / "case-studies/training"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in ("fireworks_training_cookbook", PACKAGE):
            (path,) = directory.glob(f"{name}-*.whl")
            with zipfile.ZipFile(path) as wheel:
                for member in wheel.namelist():
                    if ".dist-info/" in member:
                        continue
                    prefix = "training" if name != PACKAGE else PACKAGE
                    if (
                        not member.startswith(prefix + "/")
                        or "/case-studies/" in member
                        or member.endswith(".zip")
                    ):
                        raise ValueError(f"Unexpected file in {path.name}: {member}")
                wheel.extractall(work)

        # The only import path outside the standard library is the extracted wheels.
        subprocess.run(
            [sys.executable, "-S", "-m", PACKAGE, "workspace"],
            cwd=work,
            env={**os.environ, "PYTHONPATH": str(work)},
            check=True,
        )
        exported = work / "workspace/case-studies/training"
        for notebook in studies.glob("*/*.ipynb"):
            copy = exported / notebook.relative_to(studies)
            if copy.read_bytes() != notebook.read_bytes():
                raise ValueError(f"Notebook differs: {copy}")
        catalog = json.loads((exported / "bundles/manifest.json").read_text())
        for entry in catalog["bundles"].values():
            archive = entry["archive"]
            (exported / "bundles" / archive).write_bytes(
                (studies / "bundles" / archive).read_bytes()
            )
        for study in catalog["bundles"]:
            subprocess.run(
                [sys.executable, "-I", "-S", "common/study_data.py", study],
                cwd=exported,
                check=True,
            )


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
