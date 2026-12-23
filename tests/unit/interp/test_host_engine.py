"""The engine-level host ABI on pyvm (docs/spec/host-abi.md "Objects",
"Linking", "Listeners", "Driving every call", "Completion"; pssc
pssvm-plan step 6): object handles, linked handlers and the synchronous
non-blocking import (construction may call one), listeners for a call's
error and the VM's fatal (which releases every other call), step/pending
over every call, and "Scenario lifecycle": a private tree per root action.
"""
import types

import pytest

from zuspec.be.bc.interp.components import CompTable
from zuspec.be.bc.interp.extern import Memory, RecordingImportProvider
from zuspec.be.bc.interp.heap import (HEAP_CELL_COLL, HEAP_CELL_STR,
                                      HEAPK_LIST)
from zuspec.be.bc.interp.host import (DEFER, DONE, ERROR, NO_EXECUTOR,
                                      PEND_READY, PEND_REQS, PEND_TIME, REQS,
                                      SEV_ERROR, SEV_FATAL, HostStateError,
                                      Listener, calls_of, run_calls, run_sync)
from zuspec.be.bc.interp.ops_proc import VMError
from zuspec.be.bc.interp.vm import VM
from zuspec.be.bc.model import (BUILTIN_READ, INSTR_F_BLOCKING,
                                INSTR_F_HAS_RET, INSTR_F_SPIN, CoroDescriptor,
                                EntryPoint, Instr, Op, ZbcModel)

ns = types.SimpleNamespace
EXT, CFG = 0, 2                 # blocking import (API p), non-blocking (API q)


def _import(fn, arg, rd=1, blocking=True):
    return [Instr(Op.CONST, args=(0,), imm=arg),
            Instr(Op.IMPORT, args=(fn, rd, 0),
                  flags=INSTR_F_HAS_RET | (INSTR_F_BLOCKING if blocking else 0))]


def _spin_on(addr, at=0):
    return [Instr(Op.CONST, args=(0,), imm=addr),
            Instr(Op.IMPORT, args=(BUILTIN_READ[32], 1, 0), flags=INSTR_F_HAS_RET),
            Instr(Op.BRZ, args=(1, at + 4)),
            Instr(Op.RET, (1,)),
            Instr(Op.YIELD, flags=INSTR_F_SPIN),
            Instr(Op.BR, args=(1 + at,))]


def _model(init=None):
    """A tree: root ``C`` (field ``x``, slot 0) with instance ``sub`` of
    ``S`` (field ``y``, slot 1). ``$comp_init`` is ``init`` (default: x =
    cfg(7), a non-blocking import). Entries: action ``A`` (a = ext(cfg(5)):
    its field ``a``), functions ``C::get`` (x), ``S::get`` (y) and
    ``C::spin`` (until read32(0x200) != 0)."""
    if init is None:
        init = _import(CFG, 7, blocking=False) + [
            Instr(Op.ST_COMP, args=(1, 0)), Instr(Op.RET)]
    act = (_import(CFG, 5, rd=2, blocking=False)
           + [Instr(Op.IMPORT, args=(EXT, 1, 2), flags=INSTR_F_HAS_RET | INSTR_F_BLOCKING),
              Instr(Op.ST_FIELD, args=(1, 0)), Instr(Op.RET)])
    get = [Instr(Op.LD_COMP, args=(0, 0)), Instr(Op.RET, (0,))]
    coros = [("A", act), ("C::get", get), ("S::get", get),
             ("C::spin", _spin_on(0x200)), ("$comp_init", init)]
    m = ZbcModel(coros=[CoroDescriptor(name=n, code=c) for n, c in coros],
                 entry_coro=0)
    m.entries = {
        "A": EntryPoint(coro=0, kind="action", qname="pss_top::A"),
        "C::get": EntryPoint(coro=1, kind="function", comp_type="C"),
        "S::get": EntryPoint(coro=2, kind="function", comp_type="S"),
        "C::spin": EntryPoint(coro=3, kind="function", comp_type="C"),
    }
    m.obj_layouts = {0: ["a"]}
    m.imports = {"p::ext": {"fn_id": EXT, "blocking": True, "api": 16},
                 "q::cfg": {"fn_id": CFG, "blocking": False, "api": 17}}
    m.apis = [{"id": 0, "name": "mem", "kind": "builtin"},
              {"id": 16, "name": "p", "kind": "user"},
              {"id": 17, "name": "q", "kind": "user"}]
    m.components = CompTable(ns(root="C", fields=[ns(name="x", slot=0),
                                                  ns(name="sub.y", slot=1)],
                                instances=[ns(base=0, path="", type_qname="C"),
                                           ns(base=1, path="sub", type_qname="S")]),
                             4)
    return m


def _vm(m=None, **kw):
    return VM(m or _model(), memory=Memory(), out=lambda l: None, **kw)


def _engine(cfg=lambda q: q.args[0] * 10):
    vm = _vm()
    t = calls_of(vm)
    t.link("q", cfg)
    return vm, t


class _Rec(Listener):
    def __init__(self):
        self.errors, self.fatals = [], []

    def on_error(self, ev):
        self.errors.append(ev)

    def on_fatal(self, ev):
        self.fatals.append(ev)


# -- handles ------------------------------------------------------------------ #

def test_new_constructs_the_root_and_calls_are_keyed_by_handle():
    vm, t = _engine()
    root = t.new("C")
    sub = t.sub(root, "sub")
    assert root and sub and root != sub
    assert vm.cobj.get_field(0) == 70              # x = cfg(7), at construction
    vm.cobj.set_field(1, 9)
    assert run_sync(t.call(root, "get")) == 70
    assert run_sync(t.call(sub, "get")) == 9       # S::get in instance sub
    a = t.new("pss_top::A", root)
    run_sync(t.call(a), import_provider=RecordingImportProvider({EXT: lambda x: x[0] + 1}))
    assert t.field(a, "a") == 51                    # ext(cfg(5)) = 50 + 1


def test_a_released_handle_is_refused_by_name():
    vm, t = _engine()
    root = t.new("C")
    sub, a = t.sub(root, "sub"), t.new("A", root)
    t.release(sub)
    with pytest.raises(HostStateError, match=r"handle 2 \(component sub: S\) "
                       "was released"):
        t.call(sub, "get")
    with pytest.raises(HostStateError, match="no handle 99"):
        t.release(99)
    t.release(root)                                 # frees everything under it
    for h in (root, a):
        with pytest.raises(HostStateError, match=f"handle {h} .* was released"):
            t.call(h)
    assert vm.cobj is None
    assert t.new("C") == 4                          # a new tree; ids never reused


def test_release_is_refused_while_a_call_runs_on_what_it_frees():
    vm, t = _engine()
    root = t.new("C")
    a = t.new("A", root)
    c = t.call(a)
    assert c.run().status == REQS                   # parked on ext
    with pytest.raises(HostStateError, match="a call runs on it"):
        t.release(a)
    with pytest.raises(HostStateError, match=r"calls are live \(A\)"):
        t.release(root)
    with pytest.raises(HostStateError, match="one root per engine"):
        t.new("C")
    c.end()
    t.release(root)


def test_new_names_what_it_cannot_build():
    vm, t = _engine()
    with pytest.raises(HostStateError, match="no root candidate 'D'.*has C"):
        t.new("D")
    root = t.new("C")
    with pytest.raises(HostStateError, match="no action entry 'B'"):
        t.new("B", root)
    with pytest.raises(HostStateError, match="S has no function entry 'put'"):
        t.call(t.sub(root, "sub"), "put")


# -- linking --------------------------------------------------------------- #

def test_link_check_names_each_import_with_no_handler():
    vm = _vm()
    t = calls_of(vm)
    with pytest.raises(HostStateError) as e:
        t.link_check()
    msg = str(e.value)
    assert "p: p::ext" in msg and "q: q::cfg" in msg and "mem: read32" in msg
    t.link("p", RecordingImportProvider({}))
    t.link("q", lambda q: 0)
    with pytest.raises(HostStateError, match=r"no handler linked for mem: read32$"):
        t.link_check()
    t.link("mem", Memory(), ctx=NO_EXECUTOR)        # every context the image has
    t.link_check()
    t.link("mem", None, ctx=NO_EXECUTOR)
    t.link("*", lambda q: 0)                         # a backstop covers the rest
    t.link_check()


def test_a_non_blocking_import_with_a_handler_is_synchronous():
    # no request for cfg: the handler answers at the import; ext (blocking)
    # is still a request, which the host completes
    seen = []
    vm, t = _engine(lambda q: seen.append((q.name, q.api, q.args)) or 4)
    root = t.new("C")
    c = t.call(t.new("A", root))
    assert c.run().status == REQS
    (q,) = [c.take()]
    assert c.take() is None
    assert (q.name, q.api, q.args) == ("p::ext", 16, [4])   # the API's own id
    c.complete(q.req_id, 8)
    assert c.run().status == DONE
    assert seen == [("q::cfg", 17, [7]), ("q::cfg", 17, [5])]   # init, then A


def test_construction_without_a_handler_is_a_located_fatal():
    vm = _vm()
    t = calls_of(vm)
    with pytest.raises(VMError, match="construct-yield: import q::cfg with no "
                       "linked handler"):
        t.new("C")                                 # no listener: raised
    assert vm.cobj is None and t.fatal_exc is not None
    blocking = _model(init=_import(EXT, 1) + [Instr(Op.RET)])
    vm = _vm(blocking)
    rec = _Rec()
    calls_of(vm).add_listener(rec)
    with pytest.raises(VMError, match="construct-yield: blocking import p::ext"):
        calls_of(vm).new("C")
    assert [e.sev for e in rec.fatals] == [SEV_FATAL] and not rec.errors


def test_a_linked_blocking_handler_serves_the_sync_loop():
    vm, t = _engine()
    t.link(16, RecordingImportProvider({EXT: lambda a: a[0] + 2}))
    root = t.new("C")
    a = t.new("A", root)
    run_sync(t.call(a), import_provider=RecordingImportProvider({}))
    assert t.field(a, "a") == 52


# -- listeners --------------------------------------------------------------- #

def test_a_listener_hears_a_calls_error_and_the_vm_goes_on():
    vm, t = _engine()
    rec = _Rec()
    t.add_listener(rec)
    root = t.new("C")
    c = t.call(t.new("A", root))
    assert c.run().status == REQS
    c.fail(c.take().req_id, VMError("bus error"))
    r = c.run()
    assert r.status == ERROR
    (ev,) = rec.errors
    assert (ev.sev, ev.call_id, ev.entry, ev.msg) == (SEV_ERROR, c.id, "A",
                                                      "bus error")
    assert not rec.fatals
    assert run_sync(t.call(root, "get")) == 70     # the next call runs


def _deadlocked(t, root):
    """A traversal parked on ext, a function spinning on what nothing
    writes, and a second traversal, not started."""
    a = t.call(t.new("A", root))
    spin = t.call(root, "spin")
    b = t.call(t.new("A", root))
    return a, spin, b


def test_a_deadlock_is_a_fatal_the_default_listener_ends_the_run_with():
    vm, t = _engine()
    root = t.new("C")
    a = t.call(t.new("A", root))
    spin, w = t.call(root, "spin"), t.call(root, "spin")
    b = t.call(t.new("A", root))
    assert a.run().status == REQS                   # parked on ext; no loop serves it
    with pytest.raises(VMError, match=r"deadlock: .*spin \(waits on an event\)"):
        run_calls([spin, w])
    # released, not hanging: every call is over, started or not
    assert all(c.over and c.status == ERROR for c in (a, spin, w, b))
    assert t.live == [] and t.calls == []
    assert a.run().status == ERROR                  # a released call says so again


def test_a_listener_that_only_records_a_fatal_lets_the_host_decide():
    vm, t = _engine()
    rec = _Rec()
    t.add_listener(rec)
    root = t.new("C")
    a, spin, b = _deadlocked(t, root)
    assert a.run().status == REQS                   # parked on ext; no loop serves it
    rs = run_calls([spin])                          # no raise
    assert [r.status for r in rs] == [ERROR]
    (ev,) = rec.fatals
    assert ev.sev == SEV_FATAL and ev.call_id == 0 and "deadlock" in ev.msg
    assert not rec.errors                           # released calls: no events
    assert a.over and b.over and a.request.error["message"] == ev.msg
    # the VM refuses every later call, naming the fatal, until a new tree
    r = t.call(root, "get").run()
    assert r.status == ERROR and r.error["message"].startswith(
        "refused: the engine stopped on a fatal error: deadlock")
    t.release(root)
    assert run_sync(t.call(t.new("C"), "get")) == 70


def test_a_raising_listener_ends_the_loop_after_the_release():
    class _Stop(Exception):
        pass

    class _L(Listener):
        def on_fatal(self, ev):
            # synchronous, at the failure: no call has returned yet
            assert not (a.over or spin.over or b.over)
            raise _Stop(ev.msg)

    vm, t = _engine()
    t.add_listener(_L())
    root = t.new("C")
    a, spin, b = _deadlocked(t, root)
    assert a.run().status == REQS
    with pytest.raises(_Stop):
        run_calls([spin])
    assert a.over and spin.over and b.over          # released all the same


# -- step, pending, completion ------------------------------------------------- #

def test_step_runs_every_call_and_pending_says_what_is_left():
    vm, t = _engine()
    root = t.new("C")
    a = t.call(t.new("A", root))
    g = t.call(root, "get")
    b = t.call(t.new("A", root))
    assert t.pending().flags == PEND_READY and t.pending().ready == 3
    done = []
    g.on_done(lambda c, r: done.append((c.id, r.status)))
    assert t.step() == 3                             # a parks, g ends, b parks
    assert done == [(g.id, DONE)] and g.result == 70
    assert a.request.status == b.request.status == REQS
    p = t.pending()
    assert (p.ready, p.reqs, p.flags) == (0, 2, PEND_REQS)
    assert t.step() == 0                             # nothing can run
    q = a.take()
    assert q.name == "p::ext" and a.take() is None
    a.complete(q.req_id, 3)
    assert t.pending().ready == 1
    assert t.step(budget=1) == 1 and a.status == DONE
    assert t.step() == 0 and not b.over              # b waits for its own
    assert not t.pending().ready and t.pending().reqs == 1


def test_step_serves_linked_requests_and_a_deferred_one_later():
    vm, t = _engine()
    later = []
    t.link("p", lambda q: later.append(q) or DEFER)
    root = t.new("C")
    a = t.new("A", root)
    c = t.call(a)
    assert t.step() == 1 and c.take() is None        # the handler took it
    assert t.pending().flags == PEND_REQS
    c.complete(later[0].req_id, 1)                   # the token, completed later
    assert t.step() == 1 and c.status == DONE
    assert t.field(a, "a") == 1


def test_step_moves_a_timer_only_when_the_host_clock_reaches_it():
    m = _model()
    m.coros.append(CoroDescriptor(name="C::nap", code=[
        Instr(Op.CONST, args=(0,), imm=10), Instr(Op.WAIT, args=(0,)),
        Instr(Op.RET)]))
    m.entries["C::nap"] = EntryPoint(coro=5, kind="function", comp_type="C")
    vm = _vm(m)
    t = calls_of(vm)
    t.link("q", lambda q: 0)
    c = t.call(t.new("C"), "nap")
    assert t.step() == 1 and c.request.on == "TIME"
    p = t.pending()
    assert p.flags == PEND_TIME and p.next_time == 10
    assert t.step() == 0
    t.set_time(10)
    assert t.step() == 1 and c.status == DONE


def test_a_timer_goes_on_waiting_while_other_calls_make_progress():
    """A scenario with a thread on a timer and one that waits for ``y``: a
    function call's progress runs the second on, and the timer waits for the
    host's clock."""
    m = _model()
    n = len(m.coros)
    m.coros += [
        CoroDescriptor(name="Nap", code=[
            Instr(Op.SPAWN, args=(n + 1,)), Instr(Op.SPAWN, args=(n + 2,)),
            Instr(Op.JOIN), Instr(Op.RET)]),
        CoroDescriptor(name="Nap$0", code=[Instr(Op.WAIT, imm=10)]
                       + _import(CFG, 1, blocking=False) + [Instr(Op.RET)]),
        CoroDescriptor(name="Nap$1", code=[
            Instr(Op.LD_COMP, args=(0, 1)), Instr(Op.BRZ, args=(0, 5))]
            + _import(CFG, 2, blocking=False) + [
            Instr(Op.RET), Instr(Op.YIELD, flags=INSTR_F_SPIN),
            Instr(Op.BR, args=(0,))]),
        CoroDescriptor(name="C::irq", code=[
            Instr(Op.CONST, args=(0,), imm=1), Instr(Op.ST_COMP, args=(0, 1)),
            Instr(Op.RET)])]
    m.entries["Nap"] = EntryPoint(coro=n, kind="action", qname="pss_top::Nap")
    m.entries["C::irq"] = EntryPoint(coro=n + 3, kind="function", comp_type="C")
    m.obj_layouts[n] = []
    t = calls_of(_vm(m))
    seen = []
    t.link("q", lambda q: seen.append(q.args[0]) or 0)
    root = t.new("C")
    seen.clear()
    t.set_time(0)
    c = t.call(t.new("Nap", root))
    assert t.step() == 1 and t.pending().next_time == 10
    f = t.call(root, "irq")
    t.step()
    assert f.status == DONE and seen == [2]
    assert not c.over and t.pending().next_time == 10
    t.set_time(4)
    t.call(root, "irq")
    t.step()
    assert not c.over and seen == [2] and t.pending().next_time == 10
    t.set_time(10)
    t.step()
    assert c.status == DONE and seen == [2, 1]


def test_on_done_on_a_call_already_over_runs_at_once():
    vm, t = _engine()
    c = t.call(t.new("C"), "get")
    run_sync(c)
    seen = []
    c.on_done(lambda call, r: seen.append(r.status))
    assert seen == [DONE]


def test_the_shim_reports_a_fatal_and_releases_the_other_calls(capsys):
    # under SV (pyhdl-if shim): the shim's listener keeps the fatal for
    # fatal(), which SV's run loop gives its listeners (or $fatal); the
    # call SV is serving ends too (-1), not hangs
    from zuspec.be.bc.share.py import pssvm_dpi_shim as shim

    class _Mocks(RecordingImportProvider):
        def is_mocked(self, fn):
            return fn == EXT

    def lost(args):
        e = VMError("engine lost")
        e.fatal = True
        raise e

    vm = _vm(import_provider=_Mocks({EXT: lost}))
    t = calls_of(vm)
    t.link("q", lambda q: 1)
    root = t.new("C")
    eng = shim.Engine()
    eng.session = ns(vm=vm)
    hs = eng._started(t.call(root, "spin"), "C::spin")
    ha = eng._started(t.call(t.new("A", root)), "A")
    assert eng.run(hs) == 1 and eng.take(hs) >= 0  # a read SV serves
    assert eng.run(ha) == -1
    assert eng.fatal() == "engine lost"
    assert "PSSVM FATAL" not in capsys.readouterr().out   # SV says it
    assert eng.run(hs) == -1 and "engine lost" in eng.error(hs)


# -- scenario lifecycle: a private tree per root action ------------------------- #

def _scenarios(hooks=False):
    """:func:`_model` with action ``W``: ``x = x + 1; ext(x); a = x``, and
    function ``C::bump``: ``x = x + 10; ext(x); return x``. ``hooks``: a
    ``$run_start`` that does ``y = y + 1; cfg(100)`` and a ``$run_end``,
    ``cfg(y + 200)``."""
    m = _model()

    def add(by):
        return [Instr(Op.LD_COMP, args=(1, 0)), Instr(Op.CONST, args=(2,), imm=by),
                Instr(Op.ADD, args=(1, 1, 2)), Instr(Op.ST_COMP, args=(1, 0)),
                Instr(Op.IMPORT, args=(EXT, 3, 1),
                      flags=INSTR_F_HAS_RET | INSTR_F_BLOCKING),
                Instr(Op.LD_COMP, args=(1, 0))]

    if hooks:
        m.components.run_hooks = True
        m.coros += [
            CoroDescriptor(name="$run_start", code=[
                Instr(Op.LD_COMP, args=(1, 1)), Instr(Op.CONST, args=(2,), imm=1),
                Instr(Op.ADD, args=(1, 1, 2)), Instr(Op.ST_COMP, args=(1, 1))]
                + _import(CFG, 100, blocking=False) + [Instr(Op.RET)]),
            CoroDescriptor(name="$run_end", code=[
                Instr(Op.LD_COMP, args=(1, 1)), Instr(Op.CONST, args=(2,), imm=200),
                Instr(Op.ADD, args=(0, 1, 2)),
                Instr(Op.IMPORT, args=(CFG, 1, 0), flags=INSTR_F_HAS_RET),
                Instr(Op.RET)])]
    n = len(m.coros)
    m.coros += [CoroDescriptor(name="W", code=add(1) + [
                    Instr(Op.ST_FIELD, args=(1, 0)), Instr(Op.RET)]),
                CoroDescriptor(name="C::bump", code=add(10) + [Instr(Op.RET, (1,))])]
    m.entries["W"] = EntryPoint(coro=n, kind="action", qname="pss_top::W")
    m.entries["C::bump"] = EntryPoint(coro=n + 1, kind="function", comp_type="C")
    m.obj_layouts[n] = ["a"]
    vm = _vm(m)
    t = calls_of(vm)
    seen = []
    t.link("q", lambda q: seen.append(q.args[0]) or q.args[0] * 10)
    root = t.new("C")
    seen.clear()                                    # construction's cfg(7)
    return vm, t, root, seen


def _answer(c):
    q = c.take()
    c.complete(q.req_id, 0)
    return q.args[0]


def test_each_scenario_sees_only_its_own_component_writes():
    vm, t, root, _ = _scenarios()
    init = vm.cobj
    o1, o2 = t.new("W", root), t.new("W", root)
    a, b = t.call(o1), t.call(o2)
    assert len({id(init), id(a.root.cobj), id(b.root.cobj)}) == 3
    assert a.run().status == b.run().status == REQS   # both live
    assert vm.cobj is init and init.get_field(0) == 70
    assert (_answer(a), _answer(b)) == (71, 71)       # not 71, 72
    assert a.run().status == b.run().status == DONE
    assert t.field(o1, "a") == t.field(o2, "a") == 71
    # one after another is the same: each starts from what creation left
    o3 = t.new("W", root)
    run_sync(t.call(o3))
    assert t.field(o3, "a") == 71 and init.get_field(0) == 70


def test_run_start_and_run_end_run_once_per_action_on_its_own_tree():
    vm, t, root, seen = _scenarios(hooks=True)
    a, b = t.call(t.new("W", root)), t.call(t.new("W", root))
    assert a.run().status == b.run().status == REQS
    assert seen == [100, 100]                         # before each body
    _answer(a), _answer(b)
    assert b.run().status == DONE and seen == [100, 100, 201]
    assert a.run().status == DONE and seen == [100, 100, 201, 201]
    run_sync(t.call(root, "get"))                     # not around a function
    assert len(seen) == 4 and vm.cobj.get_field(1) == 0
    with pytest.raises(HostStateError, match="no function entry .\\$run_end"):
        t.call(root, "$run_end")


@pytest.mark.parametrize("start", ["call", "start_function"])
def test_a_function_runs_on_the_one_live_scenario(start):
    vm, t, root, _ = _scenarios()

    def fn():
        return (t.call(root, "bump") if start == "call"
                else t.start_function("C::bump"))

    # none live: a temporary copy each, dropped with the call
    f, g = fn(), fn()
    assert f.root.cobj is not g.root.cobj
    assert f.run().status == g.run().status == REQS
    assert (_answer(f), _answer(g)) == (80, 80)
    assert f.run().status == g.run().status == DONE
    assert vm.cobj.get_field(0) == 70
    # one: its tree, both ways
    o = t.new("W", root)
    a = t.call(o)
    assert a.run().status == REQS and _answer(a) == 71
    f = fn()
    assert f.run().status == REQS and _answer(f) == 81
    assert a.run().status == DONE and t.field(o, "a") == 81
    assert f.run().status == DONE and f.result == 81  # it outlives the action
    # two: refused, naming both, and nothing is left behind
    a, b = t.call(t.new("W", root)), t.call(t.new("W", root))
    with pytest.raises(HostStateError, match="several scenarios are live.*: "
                       rf"W \(call {a.id}\), W \(call {b.id}\)"):
        fn()
    assert t.calls == [a, b]
    b.end()
    assert fn().root.cobj is a.root.cobj


def test_share_tree_keeps_writes_from_one_call_to_the_next():
    # a test runner's: set-up, the test and tear-down on the initial tree
    vm, t, root, _ = _scenarios()
    init = vm.cobj
    t.share_tree = True
    f = t.call(root, "bump")
    assert f.run().status == REQS and _answer(f) == 80 and f.run().status == DONE
    o = t.new("W", root)
    a = t.call(o)
    assert a.root.cobj is init
    assert a.run().status == REQS and _answer(a) == 81
    # a function does not ask which scenario it is for
    b = t.call(t.new("W", root))
    f = t.start_function("C::bump")
    assert f.run().status == REQS and _answer(f) == 91
    for c in (a, b, f):
        c.end()
    assert vm.cobj is init and init.get_field(0) == 91   # not freed
    t.share_tree = False
    a = t.call(t.new("W", root))
    assert a.root.cobj is not init
    assert a.run().status == REQS and _answer(a) == 92 and a.run().status == DONE
    assert init.get_field(0) == 91


def test_a_failed_scenario_ends_only_the_calls_into_it():
    vm, t, root, _ = _scenarios()
    rec = _Rec()
    t.add_listener(rec)
    a = t.call(t.new("W", root))
    f, g = t.call(root, "bump"), t.call(root, "bump")
    b = t.call(t.new("W", root))
    for c in (a, f, g, b):
        assert c.run().status == REQS
    g.fail(g.take().req_id, VMError("handler lost"))  # a function's error is
    assert g.run().status == ERROR                    # its own
    assert not (a.over or f.over or b.over)
    a.fail(a.take().req_id, VMError("bus error"))
    assert a.run().status == ERROR
    assert f.over and f.request.error["message"] == "bus error"
    assert [e.msg for e in rec.errors] == ["handler lost", "bus error"]
    assert not rec.fatals and not b.over
    _answer(b)
    assert b.run().status == DONE and t.calls == []


def test_a_call_run_from_inside_another_gives_the_vm_back():
    # a linked non-blocking import is called on the call's own thread: what
    # it runs there must leave the outer call its host, scheduler and tree
    vm, t, root, _ = _scenarios()
    inner = []

    def cfg(q):
        if q.args[0] == 5 and not inner:
            before = vm.host, vm.sched, vm.cobj
            c = t.call(t.new("W", root))
            inner.append(c)
            assert c.run().status == REQS and _answer(c) == 71
            assert (vm.host, vm.sched, vm.cobj) == before
            assert c.run().status == DONE
            assert (vm.host, vm.sched, vm.cobj) == before
        return 6

    t.link("q", cfg)
    init = vm.cobj
    a = t.new("A", root)
    c = t.call(a)
    assert c.run().status == REQS and _answer(c) == 6   # still a request
    assert c.run().status == DONE and inner[0].status == DONE
    assert vm.cobj is init and init.get_field(0) == 70 and t.running == []


def test_a_scenarios_strings_and_collections_are_copied_and_freed():
    vm, t, root, _ = _scenarios()
    vm.model.components.slot_types = [{"kind": "int"}, {"kind": "list"}]
    heap, init = vm.heap, vm.cobj
    s = heap.new_str(b"abc")
    lst = heap.alloc(HEAPK_LIST, [s], cell=HEAP_CELL_STR)
    init.set_field(1, lst)
    live, size = heap.live, heap.bytes
    a, b = t.call(t.new("W", root)), t.call(t.new("W", root))
    assert heap.live == live + 4                      # a list, a string: twice
    mine = a.root.cobj.get_field(1)
    assert mine != lst and heap.text(heap.obj(mine).data[0]) == b"abc"
    heap.free(mine, HEAP_CELL_COLL)                   # as a store does
    a.root.cobj.set_field(1, 0)
    assert heap.text(heap.obj(lst).data[0]) == b"abc"
    assert a.run().status == REQS
    b.end()                                           # never started
    f = t.call(root, "bump")                          # shares a's copy
    a.root.cobj.set_field(1, heap.alloc(HEAPK_LIST, []))
    _answer(a)
    assert a.run().status == DONE and heap.live == live + 1
    f.end()                                           # the last call on it
    assert (heap.live, heap.bytes) == (live, size)
    run_sync(t.call(root, "get"))                     # a temporary copy
    assert (heap.live, heap.bytes) == (live, size)


# -- contexts: a function call names its scenario and executor ------------------ #

def _on_executor(vm, ex):
    """``C::who``: its executor; and ``W`` moves to executor ``ex`` first."""
    m = vm.model
    who = next(c for c in m.coros if c.name == "C::get")
    who.code = [Instr(Op.EXEC_GET, args=(0,)), Instr(Op.RET, (0,))]
    w = next(c for c in m.coros if c.name == "W")
    w.code = [Instr(Op.CONST, args=(0,), imm=ex),
              Instr(Op.EXEC_SET, args=(0,))] + w.code


def test_a_context_names_the_scenario_and_the_executor():
    vm, t, root, _ = _scenarios()
    _on_executor(vm, 3)
    a, b = t.call(t.new("W", root)), t.call(t.new("W", root))
    assert a.run().status == b.run().status == REQS
    qa, qb = a.take(), b.take()
    assert qa.ctx and qb.ctx and qa.ctx != qb.ctx
    assert qa.ctx == a.context(3) != a.context()
    assert t.is_live(qa.ctx) and not t.is_live(0)
    for start in (lambda n, c: t.call(root, n, ctx=c),
                  lambda n, c: t.start_function(f"C::{n}", ctx=c)):
        assert run_sync(start("get", qa.ctx)) == 3
        assert run_sync(start("get", b.context())) == NO_EXECUTOR
        f = start("bump", qb.ctx)
        assert f.root.cobj is b.root.cobj and f.scenario is b
        f.end()
    f = t.call(root, "bump", ctx=qb.ctx)
    assert f.run().status == REQS
    q = f.take()                      # its requests are the scenario's too
    assert q.args == [81] and q.ctx == qb.ctx
    # b ends, and f goes on in it: its tree and contexts are there until f ends
    b.complete(qb.req_id, 0)
    assert b.run().status == DONE and t.is_live(qb.ctx)
    f.complete(q.req_id, 0)
    assert f.run().status == DONE and not t.is_live(qb.ctx)
    # never another scenario, though only a is live now
    with pytest.raises(HostStateError,
                       match=rf"C::bump: the scenario its context names \(call "
                             rf"{b.id}\) has ended"):
        t.call(root, "bump", ctx=qb.ctx)
    for bad in (7, 999 << 32):
        assert not t.is_live(bad)
        with pytest.raises(HostStateError, match="is not a context"):
            t.call(root, "bump", ctx=bad)
    with pytest.raises(HostStateError, match="takes none"):
        t.call(t.new("W", root), ctx=qa.ctx)
    assert t.calls == [a]


def test_a_null_context_inside_a_handler_is_the_requests():
    # both ways a handler is called: from the sync loop for a blocking
    # import, on the call's own thread for a non-blocking one
    vm, t, root, _ = _scenarios()
    _on_executor(vm, 3)
    got = []

    def ext(q):
        if not got:                   # b starts while a's import is served
            got.append(None)
            run_sync(t.call(t.new("W", root)))
        got.append((q.ctx, run_sync(t.call(root, "get"))))
        f = t.call(root, "bump")
        got.append(t.calls[0] is f.scenario or f.scenario.id)
        f.end()
        return 0

    t.link("p", ext)
    a = t.call(t.new("W", root))
    run_sync(a)
    b = a.id + 1
    assert got[1:] == [(b << 32 | 4, 3), b, (a.context(3), 3), True]

    got.clear()

    def cfg(q):
        f = t.call(root, "get")
        got.append((f.scenario, f.root.cobj is f.scenario.root.cobj, q.ctx))
        f.end()
        return 0

    t.link("p", lambda q: 0)
    t.link("q", cfg)
    x, y = t.call(t.new("A", root)), t.call(t.new("A", root))
    run_sync(y), run_sync(x)
    assert got == [(y, True, y.context()), (x, True, x.context())]
    assert t.serving == [] and t.calls == []


def test_a_null_context_inside_a_function_on_its_own_copy_is_that_copy():
    vm, t, root, _ = _scenarios()
    trees = []

    def ext(q):
        if len(trees) < 2:
            f = t.call(root, "bump")
            trees.append(f.root.cobj)
            run_sync(f)
        return 0

    t.link("p", ext)
    f = t.call(root, "bump")
    tree = f.root.cobj
    # 80, then 90 and 100 from the calls inside
    assert run_sync(f) == 100 and trees == [tree, tree]
    assert vm.cobj.get_field(0) == 70 and not t._private


def test_a_context_with_share_tree_gives_only_the_executor():
    vm, t, root, _ = _scenarios()
    _on_executor(vm, 3)
    t.share_tree = True
    a, b = t.call(t.new("W", root)), t.call(t.new("W", root))
    f = t.call(root, "get", ctx=a.context(3))
    assert f.root.cobj is vm.cobj and run_sync(f) == 3
    a.end()
    with pytest.raises(HostStateError, match="has ended"):
        t.call(root, "get", ctx=a.context(3))
    b.end()


def test_the_shim_passes_a_context_on():
    from zuspec.be.bc.share.py import pssvm_dpi_shim as shim
    vm, t, root, _ = _scenarios()
    a, b = t.call(t.new("W", root)), t.call(t.new("W", root))
    inst = ns(id=0, type_qname="C")
    eng = shim.Engine()
    eng.session = ns(vm=vm, model=vm.model, seed=0, instance=lambda p: inst)
    assert eng.call_start("C::bump") == 0 and "null context" in eng.error(0)
    h = eng.call_start("C::bump", "", b.context())
    assert h and eng.calls[h].scenario is b
    assert eng.call_start("W", "", b.context()) == 0
    assert "takes none" in eng.error(0)


def _shim(vm):
    from zuspec.be.bc.share.py import pssvm_dpi_shim as shim
    eng = shim.Engine()
    inst = ns(id=0, type_qname="C")
    eng.session = ns(vm=vm, model=vm.model, seed=0, instance=lambda p: inst)
    return eng


def test_a_context_from_before_a_rebuild_stays_dead():
    vm, t, root, _ = _scenarios()
    eng = _shim(vm)
    old = eng.calls[eng.call_obj(t.new("W", root))].context()
    assert eng.is_live(old) == 1
    vm2, t2, root2, _ = _scenarios()       # what ``fresh`` leaves: a new VM
    eng.session = _shim(vm2).session
    new = eng.calls[eng.call_obj(t2.new("W", root2))].context()
    assert eng.is_live(new) == 1 and new != old
    assert eng.is_live(old) == 0
    assert eng.call_start("C::bump", "", old) == 0 and "has ended" in eng.error(0)


def test_the_shim_serves_a_request_in_its_context():
    """A host that answers ``take``'s requests itself says which it serves:
    a null context means that one, on both kinds of call."""
    vm, t, root, _ = _scenarios()
    eng = _shim(vm)
    h1, h2 = (eng.call_obj(t.new("W", root)) for _ in range(2))
    a, b = eng.calls[h1], eng.calls[h2]
    assert eng.call_obj(root, "bump") == 0 and "null context" in eng.error(0)
    h = eng.call_obj(root, "bump", b.context())
    assert h and eng.calls[h].scenario is b
    eng.run(h1)
    ctx = eng.req_u64(h1, eng.take(h1), "ctx")
    assert ctx and ctx == a.context()
    assert eng.serving(ctx) == 0
    assert eng.calls[eng.call_start("C::bump")].scenario is a
    assert eng.calls[eng.call_obj(root, "bump")].scenario is a
    assert eng.call_obj(root, "bump", 77 << 32) == 0
    assert "is not a context" in eng.error(0)
    w = eng.call_obj(t.new("W", root))      # an action: a scenario of its own
    assert w and eng.calls[w].scenario is None
    assert eng.serving(0) == ctx
    assert eng.call_start("C::bump") == 0 and "null context" in eng.error(0)
    assert eng.is_live(ctx) == 1 and eng.is_live(0) == 0


def test_comp_get_is_the_instance_the_frame_runs_in():
    vm, t, root, _ = _scenarios()
    for c in vm.model.coros:
        if c.name in ("C::get", "S::get"):
            c.code = [Instr(Op.COMP_GET, args=(0,)), Instr(Op.RET, (0,))]
    assert run_sync(t.call(root, "get")) == 0
    assert run_sync(t.call(t.sub(root, "sub"), "get")) == 1


def test_exec_ctx_is_the_context_the_threads_requests_carry():
    """``executor().get_context()``: EXEC_CTX of EXEC_GET."""
    vm, t, root, _ = _scenarios()
    _on_executor(vm, 3)
    who = next(c for c in vm.model.coros if c.name == "C::get")
    who.code = [Instr(Op.EXEC_GET, args=(0,)), Instr(Op.EXEC_CTX, args=(1, 0)),
                Instr(Op.RET, (1,))]
    a, b = t.call(t.new("W", root)), t.call(t.new("W", root))
    assert a.run().status == b.run().status == REQS
    qa, qb = a.take(), b.take()
    assert run_sync(t.call(root, "get", ctx=qa.ctx)) == qa.ctx
    assert run_sync(t.call(root, "get", ctx=qb.ctx)) == qb.ctx != qa.ctx
