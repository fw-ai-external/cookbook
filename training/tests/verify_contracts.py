"""CrossHair contracts on production rollout admission and recovery code."""

from types import SimpleNamespace

from training.utils.dataloader import CursorDataLoader
from training.utils.rl.async_rl.producer import RolloutProducer, _validate_producer_args
from training.utils.rl.async_rl.selection import _validate_indices


def stale(version: int, submitted: int, ahead: int) -> bool:
    """
    pre: 0 <= submitted <= version and ahead >= 0
    post: _ == (submitted + ahead < version)
    """
    state = SimpleNamespace(_published_version=version, _max_staleness=ahead)
    return RolloutProducer._is_stale(state, submitted)


def select_pair(size: int, a: int, b: int) -> bool:
    """
    pre: size >= 2
    post: _ == (0 <= a < size and 0 <= b < size and a != b)
    """
    try:
        result = _validate_indices((a, b), size=size, count=2)
    except ValueError:
        return False
    assert result == (a, b)
    return True


def contiguous_step(cursor: int, index: int) -> int:
    """
    pre: 0 <= cursor <= 4 and 0 <= index < 4
    post: _ == cursor + (1 if index == cursor else 0)
    """
    loader = CursorDataLoader(range(4), start_cursor=cursor)
    loader.mark_resolved(index)
    return loader.data_consumed


def configuration(copies: int, slots: int, minimum: int, retries: int, ahead: int) -> bool:
    """
    post: _ == (1 <= minimum <= copies <= slots and retries >= 0 and ahead >= 0)
    """
    try:
        _validate_producer_args(
            completions_per_prompt=copies,
            prompt_groups_per_step=1,
            sampling_steps_ahead=ahead,
            max_concurrent_rollouts=slots,
            min_group_size=minimum,
            max_incomplete_group_retries=retries,
            initial_version=0,
        )
    except ValueError:
        return False
    return True
