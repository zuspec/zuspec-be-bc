"""
control.py -- non-suspending structured control flow -> BR/BRZ (deferred item #1).

``CoroutineFSMPass`` keeps ``ScIf`` / ``ScLoop`` / ``ScMatch`` opaque *within* a
block as long as they contain no suspend point, so their bodies are
straight-line/structured orchestration + procedural code that executes inside one
``idx`` block.  This module lowers those constructs to **code-absolute** ``BR`` /
``BRZ`` (the VM already executes those; see ``interp.ops_proc.exec_branch``).

A construct that *does* contain a suspend is rejected upstream by the FSM pass
(loop/branch-aware FSM lowering is Phase 5), so nothing here has to split blocks:
every branch target is a plain instruction index within the current coroutine.
"""

from zuspec.ir.core import scenario as SC
from zuspec.ir.core import expr as E

from ..model import Op
from .context import CoroCtx
from .procedural import (eval_expr, ev, type_of, _array_len, _is_list, _Var,
                         proc_state, compare_regs, _message)
from ..model import BUILTIN_ERROR_MSG
from .types import I32
from .errors import LoweringError


def _patch_target(ctx: CoroCtx, at: int, target: int) -> None:
    """Backpatch the branch emitted at instruction ``at`` to jump to ``target``.

    Both ``BR`` and ``BRZ`` carry the target as their *last* arg (``BR`` = (target,),
    ``BRZ`` = (cond, target)), so patching ``args[-1]`` works for either.
    """
    ins = ctx.code[at]
    args = list(ins.args)
    args[-1] = int(target)
    ins.args = tuple(args)


def lower_if(ctx: CoroCtx, s: SC.ScIf) -> None:
    """``if cond: then_body [else: else_body]`` -> BRZ over the taken arm."""
    cond = eval_expr(ctx, s.cond)
    brz = ctx.emit(Op.BRZ, (cond, 0))   # target backpatched below
    ctx.scope_enter(getattr(s, "then_scope", None))
    _lower_body(ctx, s.then_body)
    if s.else_body:
        br_end = ctx.emit(Op.BR, (0,))  # then-arm skips the else-arm
        _patch_target(ctx, brz, len(ctx.code))      # BRZ -> else-arm start
        ctx.scope_enter(getattr(s, "else_scope", None))
        _lower_body(ctx, s.else_body)
        _patch_target(ctx, br_end, len(ctx.code))   # BR  -> join point
    else:
        _patch_target(ctx, brz, len(ctx.code))       # BRZ -> join point


def lower_loop(ctx: CoroCtx, s: SC.ScLoop) -> None:
    """Counted (``repeat``) and conditional (``whiledo`` / ``dowhile``) loops.

    ``foreach`` over a fixed-size data array is a counted loop of the array's
    size, its index the foreach index variable; over a list, map or set see
    ``_lower_foreach_coll``.
    """
    if s.kind == "repeat":
        _lower_counted(ctx, s)
    elif s.kind == "foreach":
        n = _array_len(ctx, s.collection) if s.collection is not None else None
        if n is None and s.collection is not None and _is_list(ctx, s.collection):
            _lower_foreach_coll(ctx, s)
            return
        if n is None:
            raise LoweringError(
                "foreach in an activity is supported over a fixed-size array "
                "only", loc=getattr(s, "loc", None))
        _lower_counted(ctx, SC.ScLoop(
            kind="repeat", count=E.ExprConstant(value=n), index_var=s.index_var,
            body=s.body, scope=s.scope).copy_loc(s), check_neg=False)
    elif s.kind == "whiledo":
        _lower_whiledo(ctx, s)
    elif s.kind == "dowhile":
        _lower_dowhile(ctx, s)
    else:
        raise LoweringError(
            f"ScLoop kind {s.kind!r} lowering is deferred (M1 covers "
            f"repeat / whiledo / dowhile)",
            loc=getattr(s, "loc", None),
        )


def _lower_foreach_coll(ctx: CoroCtx, s: SC.ScLoop) -> None:
    """``foreach`` over a list or set (11.4.3): a counted loop of its
    run-time size, read once when the loop starts; the body reads the
    iterator as ``coll[index]`` (ast2ir), a set by position in insertion
    order (a ``with`` reads it as an input array of the solve). Over a map
    it is refused."""
    ct = type_of(ctx, s.collection)
    if ct.kind == "map":
        raise LoweringError(
            "foreach over a map in an activity is not supported by bc; "
            "foreach over a list of its keys instead",
            loc=getattr(s, "loc", None))
    if ct.kind == "set" and s.index_var and not s.index_var.endswith("$i"):
        # 11.4.3: "For sets, an index variable shall not be specified"
        # (ast2ir names a hidden index ``<iterator>$i``)
        raise LoweringError(
            "foreach over a set cannot name an index variable ('%s')"
            % s.index_var, loc=getattr(s, "loc", None))
    count = E.ExprCall(func=E.ExprAttribute(value=s.collection, attr="size"),
                       args=[])
    _lower_counted(ctx, SC.ScLoop(
        kind="repeat", count=count, index_var=s.index_var, body=s.body,
        scope=s.scope).copy_loc(s), check_neg=False)


def _lower_counted(ctx: CoroCtx, s: SC.ScLoop, check_neg: bool = True) -> None:
    if s.count is None:
        raise LoweringError("repeat loop has no count expression",
                            loc=getattr(s, "loc", None))
    # Evaluate the bound once; keep the induction variable in a frame-local slot
    # so the body's references to ``index_var`` resolve to the live counter.
    n, nt = ev(ctx, s.count)
    if check_neg and nt.signed and not (
            isinstance(s.count, E.ExprConstant)
            and isinstance(s.count.value, int) and s.count.value >= 0):
        _check_count_not_negative(ctx, s, n)
    slot = ctx.local_slot(s.index_var or _synthetic_index(ctx))
    ctx.emit(Op.ST_LOCAL, (ctx.emit_const(0), slot))

    top = len(ctx.code)
    i = ctx.new_reg()
    ctx.emit(Op.LD_LOCAL, (i, slot))
    lt = ctx.new_reg()
    ctx.emit(Op.CMP_LT, (lt, i, n))
    brz = ctx.emit(Op.BRZ, (lt, 0))      # exit when !(i < n)

    ctx.scope_enter(getattr(s, "scope", None))
    if s.index_var:
        # The index reads as an int in the body's own expressions (a
        # `match (i)` that picks a handle-array element, an `if (i == 0)`).
        st = proc_state(ctx)
        st.scopes.append({s.index_var: _Var(slot=s.index_var, type=I32)})
        try:
            _lower_body(ctx, s.body)
        finally:
            st.scopes.pop()
    else:
        _lower_body(ctx, s.body)

    i2 = ctx.new_reg()
    ctx.emit(Op.LD_LOCAL, (i2, slot))
    inc = ctx.new_reg()
    ctx.emit(Op.ADD, (inc, i2, ctx.emit_const(1)))
    ctx.emit(Op.ST_LOCAL, (inc, slot))
    ctx.emit(Op.BR, (top,))
    _patch_target(ctx, brz, len(ctx.code))


def _check_count_not_negative(ctx: CoroCtx, s: SC.ScLoop, n: int) -> None:
    """Stop the run when a signed repeat/replicate count is negative.

    LRM 11.5.1.1 a): a replicate count is a non-negative integer; repeat
    gets the same check (and the same text).  Registers hold the raw two's-complement bits, so
    the loop's own ``i < n`` would read -1 as a huge unsigned bound and run
    (nearly) forever.
    """
    what = getattr(s, "construct", "repeat") or "repeat"
    neg = compare_regs(ctx, Op.CMP_LT, n, ctx.emit_const(0), I32)
    ok = ctx.emit(Op.BRZ, (neg, 0))
    call = E.ExprCall(func=E.ExprRefUnresolved(name="error"), args=[
        E.ExprConstant(value="%s count evaluated to %%d (LRM 11.5.1.1 a)" % what),
        s.count]).copy_loc(s)
    _message(ctx, call, BUILTIN_ERROR_MSG)
    _patch_target(ctx, ok, len(ctx.code))


def _lower_whiledo(ctx: CoroCtx, s: SC.ScLoop) -> None:
    if s.cond is None:
        raise LoweringError("whiledo loop has no condition",
                            loc=getattr(s, "loc", None))
    top = len(ctx.code)
    c = eval_expr(ctx, s.cond)
    brz = ctx.emit(Op.BRZ, (c, 0))       # exit when cond is false
    ctx.scope_enter(getattr(s, "scope", None))
    _lower_body(ctx, s.body)
    ctx.emit(Op.BR, (top,))
    _patch_target(ctx, brz, len(ctx.code))


def _lower_dowhile(ctx: CoroCtx, s: SC.ScLoop) -> None:
    if s.cond is None:
        raise LoweringError("dowhile loop has no condition",
                            loc=getattr(s, "loc", None))
    top = len(ctx.code)
    ctx.scope_enter(getattr(s, "scope", None))
    _lower_body(ctx, s.body)
    c = eval_expr(ctx, s.cond)
    # Loop back while cond is true: test (cond == 0); BRZ branches when that is 0,
    # i.e. when cond is non-zero.
    ez = ctx.new_reg()
    ctx.emit(Op.CMP_EQ, (ez, c, ctx.emit_const(0)))
    ctx.emit(Op.BRZ, (ez, top))


def _choice_pred(ctx: CoroCtx, subj: int, st_, pat) -> int:
    """A 0/1 register for 'the subject is in match choice *pat*': an
    ``open_range_list`` (``ExprRangeList``: ``[v]``, ``[a, b]``, ``[a..b]``,
    8.5.9.1), or a single value. Compared at the merged type of subject and
    bound, as an exec block's ``match`` is."""
    from .procedural import _match_cmp, _op
    items = pat.ranges if isinstance(pat, E.ExprRangeList) else [pat]
    acc = None
    for it in items:
        if isinstance(it, E.ExprRange):
            if it.upper is None:
                r = _match_cmp(ctx, Op.CMP_EQ, subj, st_, it.lower)
            elif it.lower is None:
                r = _match_cmp(ctx, Op.CMP_LE, subj, st_, it.upper)
            else:
                r = _op(ctx, Op.AND, _match_cmp(ctx, Op.CMP_GE, subj, st_, it.lower),
                        _match_cmp(ctx, Op.CMP_LE, subj, st_, it.upper))
        else:
            r = _match_cmp(ctx, Op.CMP_EQ, subj, st_, it)
        acc = r if acc is None else _op(ctx, Op.OR, acc, r)
    if acc is None:
        raise LoweringError("a match choice with an empty range list",
                            loc=getattr(pat, "loc", None))
    return acc


def lower_match(ctx: CoroCtx, s: SC.ScMatch) -> None:
    """``match (subject) { [r0]: b0; [r1]: b1; default: bd }`` (LRM 11.4.6) ->
    a compare/BRZ chain.

    The subject is evaluated once; each non-default choice tests it against
    its open_range_list and branches over its body on a miss. A default
    choice (``pattern is None``) runs when no choice matched; with no
    default, no match is an error (11.4.6 g). Where several choices match,
    one of them is drawn at random (11.4.6 d): every predicate is evaluated
    up front, and with two or more hits ``urandom_range(0, hits - 1)`` on
    the frame's seed stream picks the k-th; a single hit draws nothing, so
    seeds of non-overlapping matches are unchanged.
    """
    if not s.cases:
        return
    from .procedural import ev, _runtime_error
    subj, st_ = ev(ctx, s.subject)
    if _may_overlap([c.pattern for c in s.cases if c.pattern is not None]):
        _lower_match_random(ctx, s, subj, st_)
        return
    default = None
    end_jumps = []
    for case in s.cases:
        if case.pattern is None:
            default = case          # run only if nothing else matched
            continue
        eq = _choice_pred(ctx, subj, st_, case.pattern)
        miss = ctx.emit(Op.BRZ, (eq, 0))   # skip this body if subject != pattern
        ctx.scope_enter(getattr(case, "scope", None))
        _lower_body(ctx, case.body)
        end_jumps.append(ctx.emit(Op.BR, (0,)))   # matched: jump past the rest
        _patch_target(ctx, miss, len(ctx.code))    # miss -> next case
    if default is not None:
        ctx.scope_enter(getattr(default, "scope", None))
        _lower_body(ctx, default.body)
    else:
        _runtime_error(ctx, "match: no choice matches and there is no "
                            "default (LRM 11.4.6 g)")
    for j in end_jumps:
        _patch_target(ctx, j, len(ctx.code))


def _const_spans(pat):
    """``[(lo, hi), ...]`` of a choice whose bounds are integer constants
    (None: some bound is not, or is open)."""
    items = pat.ranges if isinstance(pat, E.ExprRangeList) else [pat]
    out = []
    for it in items:
        lo, hi = ((it.lower, it.upper if it.upper is not None else it.lower)
                  if isinstance(it, E.ExprRange) else (it, it))
        if not all(isinstance(b, E.ExprConstant) and isinstance(b.value, int)
                   for b in (lo, hi)):
            return None
        out.append((lo.value, hi.value))
    return out


def _may_overlap(pats) -> bool:
    """Whether two of the choices *pats* can match one subject value; with
    constant bounds this is decided here, so the plain chain is kept."""
    if len(pats) < 2:
        return False
    spans = []
    for i, p in enumerate(pats):
        sp = _const_spans(p)
        if sp is None:
            return True
        spans += [(lo, hi, i) for lo, hi in sp]
    spans.sort()
    reach = []                  # (hi, choice) of each choice seen so far
    for lo, hi, i in spans:
        if any(h >= lo and j != i for h, j in reach):
            return True
        reach.append((hi, i))
    return False


def _lower_match_random(ctx: CoroCtx, s: SC.ScMatch, subj: int, st_) -> None:
    """:func:`lower_match` with two or more non-default choices: choice i
    runs when it matches and is the k-th match, k drawn among the hits."""
    from .procedural import _op, _runtime_error, emit_import
    from ..model import INSTR_F_HAS_RET, BUILTIN_URANDOM_RANGE
    cases = [c for c in s.cases if c.pattern is not None]
    default = next((c for c in s.cases if c.pattern is None), None)
    preds = [_choice_pred(ctx, subj, st_, c.pattern) for c in cases]
    before = [ctx.emit_const(0)]          # hits before choice i
    for p in preds:
        before.append(_op(ctx, Op.ADD, before[-1], p))
    hits = before[-1]
    n = 0
    while f"$m{n}" in ctx.local_slots:
        n += 1
    slot = ctx.local_slot(f"$m{n}")
    ctx.emit(Op.ST_LOCAL, (ctx.emit_const(0), slot))
    many = _op(ctx, Op.CMP_LT, ctx.emit_const(1), hits)
    one = ctx.emit(Op.BRZ, (many, 0))     # at most one hit: k stays 0
    k = ctx.new_reg()
    emit_import(ctx, "urandom_range", BUILTIN_URANDOM_RANGE, k,
                [ctx.emit_const(0), _op(ctx, Op.SUB, hits, ctx.emit_const(1))],
                INSTR_F_HAS_RET, loc=getattr(s, "loc", None))
    ctx.emit(Op.ST_LOCAL, (k, slot))
    _patch_target(ctx, one, len(ctx.code))
    k = ctx.new_reg()
    ctx.emit(Op.LD_LOCAL, (k, slot))
    end_jumps = []
    for case, p, b in zip(cases, preds, before):
        take = _op(ctx, Op.AND, p, _op(ctx, Op.CMP_EQ, b, k))
        miss = ctx.emit(Op.BRZ, (take, 0))
        ctx.scope_enter(getattr(case, "scope", None))
        _lower_body(ctx, case.body)
        end_jumps.append(ctx.emit(Op.BR, (0,)))
        _patch_target(ctx, miss, len(ctx.code))
    if default is not None:
        ctx.scope_enter(getattr(default, "scope", None))
        _lower_body(ctx, default.body)
    else:
        _runtime_error(ctx, "match: no choice matches and there is no "
                            "default (LRM 11.4.6 g)")
    for j in end_jumps:
        _patch_target(ctx, j, len(ctx.code))


def _lower_body(ctx: CoroCtx, body) -> None:
    from .orchestration import lower_orch_stmt  # late import: break the cycle

    for st in body:
        lower_orch_stmt(ctx, st, is_suspend=False)


def _synthetic_index(ctx: CoroCtx) -> str:
    """A stable, collision-free counter name when the loop has no index_var."""
    n = 0
    while f"$i{n}" in ctx.local_slots:
        n += 1
    return f"$i{n}"
