import json
import random

import pytest

from training.utils.dataloader import CursorDataLoader, JsonlPromptRows, dataset_signature, CursorState


def test_cursor_starts_from_resume_point():
    loader = CursorDataLoader(["a", "b", "c"], start_cursor=1)

    assert next(loader).value == "b"
    assert loader.data_consumed == 1


def test_cursor_advances_in_order_only():
    loader = CursorDataLoader(["a", "b", "c"])

    loader.mark_resolved(1)
    assert loader.data_consumed == 0

    loader.mark_resolved(0)
    assert loader.data_consumed == 2

    loader.mark_resolved(2)
    assert loader.data_consumed == 3


def test_cursor_ignores_already_resolved_indices():
    loader = CursorDataLoader(["a", "b"], start_cursor=1)

    loader.mark_resolved(0)
    assert loader.data_consumed == 1


def test_cursor_can_resume_past_available_rows():
    loader = CursorDataLoader(["a"], start_cursor=3)

    assert loader.data_consumed == 3
    assert list(loader) == []


def test_cursor_owns_epochs_without_reusing_row_objects():
    loader = CursorDataLoader([{"id": 1}], epochs=2)

    first = next(loader)
    first.value["seen"] = True
    second = next(loader)

    assert first.index == 0
    assert second.index == 1
    assert second.value == {"id": 1}


def test_cursor_shuffle_is_deterministic_per_epoch():
    rows = list(range(10))
    first = [item.value for item in CursorDataLoader(rows, epochs=2, shuffle=True, seed=7)]
    second = [item.value for item in CursorDataLoader(rows, epochs=2, shuffle=True, seed=7)]
    unshuffled = [item.value for item in CursorDataLoader(rows, epochs=2)]

    assert first == second
    assert first != unshuffled
    assert sorted(first[:10]) == rows
    assert sorted(first[10:]) == rows


def test_cursor_resume_reconstructs_epoch_shuffle_position():
    rows = list(range(6))
    full = [item.value for item in CursorDataLoader(rows, epochs=3, shuffle=True, seed=4)]
    resumed = [
        item.value
        for item in CursorDataLoader(rows, start_cursor=8, epochs=3, shuffle=True, seed=4)
    ]

    assert resumed == full[8:]



def test_checkpoint_skips_sparse_commits_and_reconstructs_shuffle() -> None:
    rows = list(range(17))
    options = {"epochs": 3, "shuffle": True, "seed": 8}
    baseline = list(CursorDataLoader(rows, **options))
    loader = CursorDataLoader(rows, **options)
    committed = set()
    order = list(range(len(baseline)))
    random.Random(19).shuffle(order)
    for index in order:
        committed.add(index)
        loader.mark_resolved(index)
        state = loader.snapshot()
        resumed = CursorDataLoader(rows, resume_state=state, **options)
        assert resumed.remaining_items == len(baseline) - len(committed)
        assert list(resumed) == [item for item in baseline if item.index not in committed]


def test_long_lived_hole_keeps_one_range() -> None:
    rows = list(range(20_001))
    loader = CursorDataLoader(rows)
    for row in rows[1:]:
        loader.mark_resolved(row)
    assert loader.snapshot() == CursorState(0, ((1, 20_001),))
    loader.mark_resolved(0)
    assert loader.snapshot() == CursorState(20_001)


def test_sparse_checkpoint_rejects_changed_source_or_shortened_run() -> None:
    state = CursorState(0, ((4, 6),), "source-1")
    with pytest.raises(ValueError, match="dataset order changed"):
        CursorDataLoader(list(range(6)), resume_state=state, source_signature="source-2")
    with pytest.raises(ValueError, match="outside the dataset"):
        CursorDataLoader(list(range(5)), resume_state=state, source_signature="source-1")


def test_jsonl_snapshot_yields_fresh_rows_and_legacy_signature(tmp_path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text('{"id": 1, "nested": [1]}\n\n{"id": 2, "nested": [2]}\n')
    source = JsonlPromptRows(str(path), 1)
    signature = dataset_signature(source, shuffle=True, seed=3)
    assert signature == dataset_signature([{"id": 1, "nested": [1]}], shuffle=True, seed=3)

    loader = CursorDataLoader(source, epochs=2, source_signature=signature)
    next(loader).value["nested"].append("scratch")
    path.write_text('{"id": 3}\n')
    assert next(loader).value == {"id": 1, "nested": [1]}


def test_single_unshuffled_epoch_resumes_with_a_longer_verified_prefix() -> None:
    rows = [{"id": index} for index in range(6)]
    original = rows[:4]
    loader = CursorDataLoader(original, source_signature=dataset_signature(original, shuffle=False, seed=0))
    for index in (0, 2):
        loader.mark_resolved(index)
    snapshot = CursorState.from_json(json.loads(json.dumps(loader.snapshot().to_json())))
    signature = dataset_signature(rows, shuffle=False, seed=0)
    resumed = CursorDataLoader(rows, resume_state=snapshot, source_signature=signature)
    assert [item.index for item in resumed] == [1, 3, 4, 5]
    assert resumed.snapshot().appendable_source_rows == 6

    changed = [{"id": "changed"}, *rows[1:]]
    with pytest.raises(ValueError, match="dataset order changed"):
        CursorDataLoader(
            changed, resume_state=snapshot, source_signature=dataset_signature(changed, shuffle=False, seed=0)
        )
    for shuffle, epochs in ((True, 1), (False, 2)):
        with pytest.raises(ValueError, match="dataset order changed"):
            CursorDataLoader(rows, resume_state=snapshot, source_signature=signature, shuffle=shuffle, epochs=epochs)

    for shuffle, epochs in ((True, 1), (False, 2)):
        old = CursorDataLoader(
            original, source_signature=dataset_signature(original, shuffle=shuffle, seed=0),
            shuffle=shuffle, epochs=epochs,
        )
        assert old.snapshot().appendable_source_rows is None
        with pytest.raises(ValueError, match="dataset order changed"):
            CursorDataLoader(rows, resume_state=old.snapshot(), source_signature=signature)
