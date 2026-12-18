"""Copy the installed study wheel into a new, writable workspace."""

import argparse
import shutil
from importlib.metadata import distribution
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "destination", type=Path, help="New directory for the case studies"
    )
    args = parser.parse_args()
    dist = distribution("fireworks-training-case-studies")
    resources = [
        file
        for file in dist.files or ()
        if file.parts[0] == "fireworks_training_case_studies"
        and "__pycache__" not in file.parts
        and file.name != "__main__.py"
    ]
    if not resources:
        parser.error(
            "Install the wheel or use the case-studies/training source directory directly."
        )
    args.destination.mkdir(parents=True, exist_ok=False)
    root = args.destination / "case-studies" / "training"
    for resource in resources:
        target = root.joinpath(*resource.parts[1:])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(resource.locate(), target)
    print(f"Open {root / 'README.md'} for setup and dataset instructions.")


if __name__ == "__main__":
    main()
