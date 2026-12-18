"""Z3 induction obligations for the async producer and real-valued GRPO model."""

from collections.abc import Sequence

from z3 import ArithRef, BoolRef, And, If, Ints, Not, Reals, Solver, unsat


def prove(label: str, assumptions: Sequence[BoolRef], goal: BoolRef) -> None:
    solver = Solver()
    solver.add(*assumptions, Not(goal))
    result = solver.check()
    if result != unsat:
        raise AssertionError((label, result, solver.model()))
    print(label, result)


def capacity() -> None:
    # Counts in samples. A row reserves k slots until final resolution, even
    # if individual draws complete earlier. q counts queued retry rows.
    k, cap, live, reserved, q, budget, accepted, buffered = Ints("k cap live reserved q budget accepted buffered")

    def invariant(
        active: ArithRef | int,
        held: ArithRef | int,
        pending: ArithRef | int,
        trained: ArithRef | int,
        ready: ArithRef | int,
        limit: ArithRef,
    ) -> BoolRef:
        return And(
            active >= 0,
            active <= cap,
            pending >= 0,
            active + pending * k <= held,
            trained >= 0,
            ready >= 0,
            trained + held + ready <= limit,
        )

    prove("initial", [cap >= k, k > 0, budget >= 0], invariant(0, 0, 0, 0, 0, budget))
    base = [cap >= k, k > 0, invariant(live, reserved, q, accepted, buffered, budget)]

    def step(
        name: str,
        guards: list[BoolRef],
        active: ArithRef = live,
        held: ArithRef = reserved,
        pending: ArithRef = q,
        trained: ArithRef = accepted,
        ready: ArithRef = buffered,
        limit: ArithRef = budget,
    ) -> None:
        prove(name, base + guards, invariant(active, held, pending, trained, ready, limit))

    slots = live + k <= cap
    step("admit", [slots, accepted + reserved + buffered + k <= budget], live + k, reserved + k)
    step("retire draw", [live > 0], live - 1)
    complete = [live + (q + 1) * k <= reserved]
    step("queue retry", complete, pending=q + 1)
    step("dispatch retry", [q > 0, slots], live + k, pending=q - 1)
    step("reject", complete, held=reserved - k)
    step("accept", complete, held=reserved - k, trained=accepted + k)
    step("buffer", complete, held=reserved - k, ready=buffered + k)
    step("select", [buffered >= k], trained=accepted + k, ready=buffered - k)
    step("drop stale", [buffered >= k], ready=buffered - k)
    (groups,) = Ints("groups")
    step("publish", [groups > 0], limit=budget + groups * k)
    prove("retry can run when idle", base + [q > 0, live == 0], slots)


def clipping() -> None:
    ratio, adv, low, high = Reals("ratio adv low high")
    clipped = If(ratio < low, low, If(ratio > high, high, ratio))
    surrogate = If(-ratio * adv >= -clipped * adv, -ratio * adv, -clipped * adv)
    expected = If(adv >= 0, If(ratio > high, high, ratio), If(ratio < low, low, ratio))
    prove("GRPO clipped loss", [ratio > 0, low <= 1, high >= 1], surrogate == -adv * expected)


if __name__ == "__main__":
    capacity()
    clipping()
