"""Harbor harness adapters: each runs one agent inside a Harbor sandbox."""

from importlib import import_module


HARNESSES = ("mini_swe", "pi", "opencode", "mimoagent")


def _module(name: str, module: str):
    if name not in HARNESSES:
        raise ValueError(f"Unknown Harbor harness {name!r}")
    return import_module(f"{__name__}.{name}.{module}")


def get_rollout_builder(name: str):
    """Resolve a built-in harness without importing the other agents."""
    return _module(name, "rollout").make_rollout_fn


def get_task_preparer(name: str):
    """Resolve the installer for the same harness used by the rollout."""
    return _module(name, "prepare_tasks").prepare
