"""
orchestration.py -- Scenario orchestration stmts -> orchestration opcodes (P1-2).

Each orchestration statement maps 1:1 to an orchestration opcode (design D§4.1).
The FSM pass has already split the coroutine at suspend points, so the driver
knows which statement ends a block; :func:`lower_orch_stmt` takes an
``is_suspend`` hint so INVOKE/IMPORT get the blocking flag exactly when they are
the block's suspend.

M1 scope: WAIT/JOIN/INVOKE/SPAWN/IMPORT/SOLVE, plus ScPar (ALL join) which desugars
to branch sub-coroutines + SPAWN/JOIN (see :mod:`.parallel`) and non-suspending
ScIf/ScLoop (see :mod:`.control`). ScSelect and non-ALL joins are still deferred and
rejected cleanly.
"""

import dataclasses as dc
from typing import Optional

from zuspec.ir.core import scenario as SC
from zuspec.ir.core import expr as E

from ..model import (
    Op, SolveProblem, INSTR_F_BLOCKING, INSTR_F_HAS_RET, INSTR_F_NODE,
    INSTR_F_INITED,
)
from ..abi.value import solver_var_map
from .context import CoroCtx
from .procedural import emit_import, eval_expr, exec_scope, lower_exec_block
from . import control
from . import parallel
from . import select
from .errors import LoweringError
from .coverage import COV_SAMPLE_KIND, COV_SAMPLE_START_KIND, lower_cov_sample

_VOID = 0xFFFFFFFF


def _const_int(expr) -> Optional[int]:
    if isinstance(expr, E.ExprConstant) and isinstance(expr.value, (int, bool)):
        return int(expr.value)
    return None


def lower_orch_stmt(ctx: CoroCtx, s, is_suspend: bool = False) -> Optional[Op]:
    """Lower one orchestration/exec statement.

    Returns the :class:`Op` that ends a block if this statement suspends, else
    ``None``.
    """
    sr = ctx.lowerer.prov.src_ref(s)
    saved, ctx.cur_src_ref = ctx.cur_src_ref, (sr or ctx.cur_src_ref)
    try:
        return _dispatch(ctx, s, is_suspend, sr)
    finally:
        ctx.cur_src_ref = saved


def _dispatch(ctx: CoroCtx, s, is_suspend, sr) -> Optional[Op]:
    if isinstance(s, SC.ScExecBlock) and s.kind in (COV_SAMPLE_KIND, COV_SAMPLE_START_KIND):
        lower_cov_sample(ctx, s)
        return None

    if isinstance(s, SC.ScExecBlock):
        lower_exec_block(ctx, s)
        if s.kind == "init" and ctx.coro_name not in ctx.lowerer.init_end:
            # A traversal whose initializers ran in the invoking action
            # starts here (INSTR_F_INITED).
            ctx.lowerer.init_end[ctx.coro_name] = len(ctx.code)
        return None

    if isinstance(s, SC.ScWait):
        c = _const_int(s.time)
        if c is not None:
            ctx.emit(Op.WAIT, (), imm=int(c) & ((1 << 64) - 1), src_ref=sr)
        else:
            r = eval_expr(ctx, s.time)
            ctx.emit(Op.WAIT, (r,), src_ref=sr)
        return Op.WAIT

    if isinstance(s, SC.ScJoin):
        ctx.emit(Op.JOIN, (), src_ref=sr)
        return Op.JOIN

    if isinstance(s, SC.ScSpawn):
        target = _coro_index(ctx, s)
        ctx.emit(Op.SPAWN, (target,), src_ref=sr)
        return None

    if isinstance(s, SC.ScInvoke):
        target = _coro_index(ctx, s)
        # Blocking is intrinsic to the callee, not positional: an invoke of a
        # blocking sub-coroutine suspends wherever it appears -- including inside a
        # loop/branch body (where the positional ``is_suspend`` hint is False).
        blocking = s.target in ctx.lowerer.blocking_targets
        flags = INSTR_F_BLOCKING if blocking else 0
        child_base = getattr(s, "child_base", None)
        site = getattr(s, "site", None)
        if child_base is not None and site is not None and getattr(s, "init", None):
            # 11.3.1 b i-ii: the child's initial values and its initializers,
            # on its slots, before it starts -- past its own initial values.
            lower_exec_block(ctx, SC.ScExecBlock(kind="init", stmts=list(s.init)))
            at = ctx.emit(Op.INVOKE, (target, 0, int(site), 0), imm=int(child_base),
                          flags=flags | INSTR_F_NODE | INSTR_F_INITED, src_ref=sr)
            ctx.lowerer.inited_invokes.append((ctx.code[at], s.target))
        elif child_base is not None and site is not None:
            # The child is a node of this activation: it runs on this object,
            # child_base slots past this frame's base (P1-D1).
            ctx.emit(Op.INVOKE, (target, 0, int(site)), imm=int(child_base),
                     flags=flags | INSTR_F_NODE, src_ref=sr)
        else:
            ctx.emit(Op.INVOKE, (target,), flags=flags, src_ref=sr)
        return Op.INVOKE if blocking else None

    if isinstance(s, SC.ScImport):
        return _lower_import(ctx, s, sr)

    if isinstance(s, SC.ScSolveProblem):
        return _lower_solve(ctx, s, sr)

    if isinstance(s, (SC.ScSeq, SC.ScAtomic)):
        # Region wrappers with no suspend of their own: lower the body inline.
        # Inlining `atomic` is exact while nothing is inferred or scheduled
        # around it: it only restricts inference and interleaving (LRM
        # 11.3.7). Atomic exclusion arrives with those (design P4).
        ctx.scope_enter(getattr(s, "scope", None))
        for st in s.body:
            lower_orch_stmt(ctx, st, is_suspend=False)
        return None

    if isinstance(s, SC.ScIf):
        control.lower_if(ctx, s)
        return None

    if isinstance(s, SC.ScLoop):
        control.lower_loop(ctx, s)
        return None

    if isinstance(s, SC.ScMatch):
        control.lower_match(ctx, s)
        return None

    if isinstance(s, SC.ScPar):
        ctx.scope_enter(getattr(s, "scope", None))
        return parallel.lower_par(ctx, s, sr)

    if isinstance(s, SC.ScSelect):
        return select.lower_select(ctx, s, sr)

    raise LoweringError(
        f"unsupported orchestration statement {type(s).__name__}",
        loc=getattr(s, "loc", None),
    )


def _coro_index(ctx: CoroCtx, s) -> int:
    """The coroutine an INVOKE/SPAWN runs. A name nothing lowered is an error:
    defaulting it (it was coroutine 0) runs a different action."""
    idx = ctx.lowerer._coro_index.get(s.target)
    if idx is None:
        raise LoweringError(
            f"traversal target {s.target!r} does not name a lowered action",
            loc=getattr(s, "loc", None))
    return idx


def _lower_import(ctx: CoroCtx, s, sr) -> Optional[Op]:
    # A call split out of an exec body reads its arguments in that body's
    # scope: with none open, a local the body declared was read as 0.
    if s.kind is not None:
        if s.ret_var is not None:
            raise LoweringError(
                f"import {s.fn!r} split out of exec {s.kind} returns into "
                f"{s.ret_var!r}: a blocking import has no result",
                loc=getattr(s, "loc", None))
        with exec_scope(ctx, s.kind):
            arg_regs = [eval_expr(ctx, a) for a in s.args]
    else:
        arg_regs = [eval_expr(ctx, a) for a in s.args]

    flags = INSTR_F_BLOCKING if s.blocking else 0
    ret_reg = 0
    if s.ret_var is not None:
        ret_reg = ctx.new_reg()
        flags |= INSTR_F_HAS_RET

    emit_import(ctx, s.fn, s.fn_id, ret_reg if (flags & INSTR_F_HAS_RET) else _VOID,
                arg_regs, flags, loc=getattr(s, "loc", None), src_ref=sr)

    # Record the import declaration (fn_id -> blocking) for the provider table.
    ctx.lowerer.import_decls.setdefault(s.fn_id, {"fn": s.fn, "blocking": s.blocking})

    if s.ret_var is not None:
        ctx.emit(Op.ST_LOCAL, (ret_reg, ctx.local_slot(s.ret_var)), src_ref=sr)

    return Op.IMPORT if s.blocking else None


@dc.dataclass(kw_only=True)
class ScBodyCheck(SC.ScSolveProblem):
    """The action's constraints checked again after an exec block that
    assigns a field they read (LRM 13.4.13, 16.4.10 b.x): every variable
    pinned to its field, nothing written back. Lowered as a procedural
    SOLVE whose variables are all inputs, which the interpreter reads as
    a check (no new record kind)."""


def _lower_body_check(ctx: CoroCtx, s, sr) -> Optional[Op]:
    from .constraints import build_solve_blob
    problem_bytes, _ = build_solve_blob(s)
    var_names = [""] * (max(v.var_id for v in s.vars) + 1)
    for v in s.vars:
        var_names[v.var_id] = v.name
    problem = SolveProblem(
        var_names=var_names,
        input_slots={(v.slot if v.slot >= 0 else v.var_id): v.var_id for v in s.vars},
        problem_bytes=problem_bytes,
        source=s,
        procedural=True,
        seed_kind="fixed",
    )
    ctx.emit(Op.SOLVE, (ctx.lowerer.add_problem(problem),), src_ref=sr)
    return None


def _lower_solve(ctx: CoroCtx, s, sr) -> Optional[Op]:
    if isinstance(s, ScBodyCheck):
        return _lower_body_check(ctx, s, sr)
    # A model's rand field is randomized over its domain even with no
    # constraint on it, so a lowered PSS model always takes the solver path.
    # The blob-less path below serves hand-built scenarios that pair it with a
    # stub backend (see Lowerer.solve_unconstrained).
    if s.constraints or (ctx.lowerer.solve_unconstrained and s.vars):
        # Real solve: translate the constraint system to a relocatable dv-solve blob
        # so oracle + native engine solve the actual constraints. Here var_id == the
        # object field slot (declaration order), so var_names is indexed by var_id and
        # writeback_slots is {slot: var_id} (see :mod:`.constraints`).
        from .constraints import build_solve_blob
        problem_bytes, writeback_slots = build_solve_blob(s)
        max_vid = max((v.var_id for v in s.vars), default=-1)
        var_names = [""] * (max_vid + 1)
        for v in s.vars:
            var_names[v.var_id] = v.name
        problem = SolveProblem(
            var_names=var_names,
            writeback=dict(s.writeback),
            writeback_slots=writeback_slots,
            input_slots={v.slot: v.var_id for v in s.vars
                         if getattr(v, "input", False)},
            input_arrays={a.slot: a.array_id for a in s.input_arrays},
            array_specs=[(a.width, a.signed) for a in
                         sorted(s.input_arrays, key=lambda a: a.array_id)],
            rand_arrays={a.array_id for a in s.input_arrays if getattr(a, "rand", False)},
            problem_bytes=problem_bytes,
            source=s,
        )
    else:
        # Minimal randomizer (no constraints): var_id is the value ABI's sorted-by-name
        # rule; keep the var names so the interpreter maps get_value(var_id) back.
        names = [v.name for v in s.vars]
        var_map = solver_var_map(names)
        slots = {f.name: f.slot for f in (ctx.src_fields or [])}
        problem = SolveProblem(
            var_names=sorted(names, key=lambda n: var_map[n]),
            writeback=dict(s.writeback),
            writeback_slots={slots[n]: vid for n, vid in s.writeback.items()
                             if n in slots},
        )
    if s.seed is not None:
        c = _const_int(s.seed)
        if c is not None:
            problem.seed_kind = "fixed"
            problem.seed_value = c
    pid = ctx.lowerer.add_problem(problem)
    if ctx.action_type in ctx.lowerer.cone_types:
        # A node of this type may be in a cone: which solve runs is decided
        # at run time, from the frame's node (P1.2); this problem is the
        # solve of a node that is not.
        ctx.emit(Op.SOLVE_NODE, (pid,), src_ref=sr)
    else:
        ctx.emit(Op.SOLVE, (pid,), src_ref=sr)
    return None
