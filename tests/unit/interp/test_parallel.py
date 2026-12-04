"""ScPar lowering (deferred item #2): parallel branches -> SPAWN/JOIN.

Each branch becomes a synthesized sub-coroutine; the ScPar desugars to one SPAWN
per branch + a JOIN. End-to-end through the oracle asserts the branches actually
run concurrently under the shared object and the parent blocks until all finish.
"""

import pytest

from zuspec.ir.core import scenario as SC
from zuspec.ir.core import stmt as S
from zuspec.ir.core import expr as E
from zuspec.ir.core.activity import JoinSpec, JoinKind

from zuspec.be.bc.interp import run_scenario, Obj
from zuspec.be.bc.lower import lower_scenario, LoweringError
from zuspec.be.bc.model import Op


def _set_field(idx, value):
    return SC.ScExecBlock(kind="body", stmts=[
        S.StmtAssign(targets=[E.ExprRefField(base=E.TypeExprRefSelf(), index=idx)],
                     value=E.ExprConstant(value=value))])


def test_parallel_all_branches_run():
    # parallel { field0 = 11; field1 = 22 }  -- both branches touch the shared obj
    coro = SC.ScCoroutine(name="root", body=[
        SC.ScPar(branches=[_set_field(0, 11), _set_field(1, 22)]),
    ])
    res = run_scenario([coro], obj=Obj(field_names=["a", "b"]))
    assert res.fields == {"a": 11, "b": 22}
    assert res.frames == 3          # root + 2 branch children


def test_parallel_join_waits_for_slowest_branch():
    # parallel { wait 3; wait 7 } -- parent resumes at t=7
    coro = SC.ScCoroutine(name="root", body=[
        SC.ScPar(branches=[
            SC.ScWait(time=E.ExprConstant(value=3)),
            SC.ScWait(time=E.ExprConstant(value=7)),
        ]),
    ])
    res = run_scenario([coro], obj=Obj(field_names=[]))
    assert res.now == 7


def test_parallel_desugars_to_spawn_join_and_synthesizes_branches():
    coro = SC.ScCoroutine(name="root", body=[
        SC.ScPar(branches=[_set_field(0, 1), _set_field(1, 2), _set_field(2, 3)]),
    ])
    model = lower_scenario([coro])
    assert len(model.coros) == 4                     # root + 3 branches
    ops = [i.op for i in model.coros[0].code]
    assert ops.count(Op.SPAWN) == 3 and ops.count(Op.JOIN) == 1
    # branch coros carry a derived, unique name and follow the top-level coro
    assert model.coros[0].name == "root"
    assert all(c.name.startswith("root$par") for c in model.coros[1:])


def test_parallel_runs_after_and_before_sequential_work():
    # x = field0; parallel { field1 = 5; field2 = 6 } (sequential prefix then fork)
    coro = SC.ScCoroutine(name="root", body=[
        _set_field(0, 9),
        SC.ScPar(branches=[_set_field(1, 5), _set_field(2, 6)]),
    ])
    res = run_scenario([coro], obj=Obj(field_names=["a", "b", "c"]))
    assert res.fields == {"a": 9, "b": 5, "c": 6}


def test_parallel_roundtrip_matches_inmemory():
    coro = SC.ScCoroutine(name="root", body=[
        SC.ScPar(branches=[_set_field(0, 11), _set_field(1, 22)]),
    ])
    def go(rt):
        return run_scenario([coro], obj=Obj(field_names=["a", "b"]),
                            round_trip=rt).fields
    assert go(True) == go(False) == {"a": 11, "b": 22}


def _wait(t):
    return SC.ScWait(time=E.ExprConstant(value=t))


def test_join_none_does_not_block_parent():
    # parallel(NONE) { wait 5 }; wait 1  -- parent resumes at t=1, branch detaches
    # and finishes at t=5 in the drain. (ALL would give t=6.)
    coro = SC.ScCoroutine(name="root", body=[
        SC.ScPar(branches=[_wait(5)], join_spec=JoinSpec(kind=JoinKind.NONE)),
        _wait(1),
    ])
    res = run_scenario([coro], obj=Obj(field_names=[]))
    assert res.now == 5
    assert res.frames == 2


@pytest.mark.parametrize("n,resume", [(1, 1), (2, 5)])
def test_join_first_n_resumes_after_n_complete(n, resume):
    # parallel(FIRST n) { wait 1; wait 5; wait 20 }; wait 100
    # Parent resumes when the n-th branch completes, then waits 100. The trailing
    # wait dominates the detached branches, so `now` reveals the resume instant.
    coro = SC.ScCoroutine(name="root", body=[
        SC.ScPar(branches=[_wait(1), _wait(5), _wait(20)],
                 join_spec=JoinSpec(kind=JoinKind.FIRST, count=E.ExprConstant(value=n))),
        _wait(100),
    ])
    res = run_scenario([coro], obj=Obj(field_names=[]))
    assert res.now == resume + 100
    assert res.frames == 4


def test_join_first_lets_the_surplus_run_on():
    # FIRST(1) { (wait 1; a=1) ; (wait 10; b=2) }; c=3 -- branch A wins at t=1
    # and the parent goes on (c=3); branch B is not cancelled (LRM join_first:
    # only a run-time dependency on the first n), so its write lands at t=10.
    def timed_write(delay, idx, val):
        return SC.ScSeq(body=[_wait(delay), _set_field(idx, val)])
    coro = SC.ScCoroutine(name="root", body=[
        SC.ScPar(branches=[timed_write(1, 0, 1), timed_write(10, 1, 2)],
                 join_spec=JoinSpec(kind=JoinKind.FIRST, count=E.ExprConstant(value=1))),
        _set_field(2, 3),
    ])
    res = run_scenario([coro], obj=Obj(field_names=["a", "b", "c"]))
    assert res.fields == {"a": 1, "b": 2, "c": 3}
    assert res.now == 10


def test_join_first_requires_constant_count():
    coro = SC.ScCoroutine(name="root", body=[
        SC.ScPar(branches=[_wait(1)],
                 join_spec=JoinSpec(kind=JoinKind.FIRST,
                                    count=E.ExprRefField(base=E.TypeExprRefSelf(), index=0))),
    ])
    with pytest.raises(LoweringError):
        lower_scenario([coro])


def _select(branches, n, **kw):
    return SC.ScPar(branches=branches,
                    join_spec=JoinSpec(kind=JoinKind.SELECT, count=E.ExprConstant(value=n)),
                    **kw)


def test_join_select_waits_for_random_branches_per_seed():
    # parallel join_select(1) { wait 1; wait 20 }; wait 100 -- the parent resumes
    # when the picked branch ends (t=1 or t=20); the other one is not cancelled.
    # Calibration: a seed sweep joins both branches (LRM 13.3.6 c).
    coro = SC.ScCoroutine(name="root", body=[_select([_wait(1), _wait(20)], 1),
                                             _wait(100)])
    ends = {run_scenario([coro], obj=Obj(field_names=[]), seed=s).now
            for s in range(16)}
    assert ends == {101, 120}


def test_join_select_two_of_three_and_same_seed_same_pick():
    coro = SC.ScCoroutine(name="root", body=[
        _select([_wait(1), _wait(5), _wait(20)], 2), _wait(100)])
    def end(seed):
        return run_scenario([coro], obj=Obj(field_names=[]), seed=seed).now
    ends = {end(s) for s in range(24)}
    assert ends == {105, 120}           # {1,5} -> 5; any set with 20 -> 20
    assert all(end(s) == end(s) for s in range(4))


def test_join_select_leaves_unjoined_branches_running():
    # join_select(1) { (wait 1; a=1); (wait 1; b=2) }: whichever is not
    # joined still runs to its end (no FIRST-style cancel).
    def timed_write(delay, idx, val):
        return SC.ScSeq(body=[_wait(delay), _set_field(idx, val)])
    coro = SC.ScCoroutine(name="root", body=[
        _select([timed_write(1, 0, 1), timed_write(9, 1, 2)], 1)])
    for seed in range(6):
        res = run_scenario([coro], obj=Obj(field_names=["a", "b"]), seed=seed)
        assert res.fields == {"a": 1, "b": 2}


@pytest.mark.parametrize("n,subset,joins", [(0, False, 0), (3, False, 1), (5, False, 1),
                                           (2, True, 1)])
def test_join_select_count_edges(n, subset, joins):
    # 0 is join_none (13.3.6 c.1); n >= branches is join all
    from zuspec.be.bc.model import INSTR_F_SUBSET
    coro = SC.ScCoroutine(name="root", body=[_select([_wait(1), _wait(2), _wait(3)], n)])
    code = lower_scenario([coro]).coros[0].code
    js = [i for i in code if i.op == Op.JOIN]
    assert len(js) == joins
    assert all(bool(i.flags & INSTR_F_SUBSET) == subset for i in js)


def test_join_branch_waits_for_named_branches_only():
    # join_branch(<branch 1>) { wait 50; wait 3 }; wait 100 -> resume at 3
    coro = SC.ScCoroutine(name="root", body=[
        SC.ScPar(branches=[_wait(50), _wait(3)], join_branches=[1],
                 join_spec=JoinSpec(kind=JoinKind.BRANCH, branch_labels=["L2"])),
        _wait(100),
    ])
    for seed in range(3):
        assert run_scenario([coro], obj=Obj(field_names=[]), seed=seed).now == 103


def test_join_branch_unjoined_branch_completes():
    def timed_write(delay, idx, val):
        return SC.ScSeq(body=[_wait(delay), _set_field(idx, val)])
    coro = SC.ScCoroutine(name="root", body=[
        SC.ScPar(branches=[timed_write(9, 0, 1), timed_write(1, 1, 2)], join_branches=[1],
                 join_spec=JoinSpec(kind=JoinKind.BRANCH, branch_labels=["L2"]))])
    res = run_scenario([coro], obj=Obj(field_names=["a", "b"]))
    assert res.fields == {"a": 1, "b": 2}
    assert res.now == 9


def test_subset_join_over_too_many_branches_rejected():
    coro = SC.ScCoroutine(name="root", body=[_select([_wait(1)] * 33, 1)])
    with pytest.raises(LoweringError, match="at most 32"):
        lower_scenario([coro])


def test_nested_parallel():
    # parallel { parallel { field0=1; field1=2 }; field2=3 }
    inner = SC.ScPar(branches=[_set_field(0, 1), _set_field(1, 2)])
    coro = SC.ScCoroutine(name="root", body=[
        SC.ScPar(branches=[inner, _set_field(2, 3)]),
    ])
    res = run_scenario([coro], obj=Obj(field_names=["a", "b", "c"]))
    assert res.fields == {"a": 1, "b": 2, "c": 3}
