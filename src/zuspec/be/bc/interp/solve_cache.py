"""
solve_cache.py -- compiled solve problems, reused across solves of one run.

Compiling a problem (``dv_solve.ctx.SolveCtx``) costs far more than solving it:
a cone of a dozen nodes compiles in tens of milliseconds and solves, pinned, in
tens of microseconds. A run solves the same problem many times -- every
traversal of one site, every iteration of a loop, every IO of a long scenario
-- so each distinct problem is compiled once and each solve works on it
between a checkpoint and a restore::

    cp = ctx.checkpoint(); ctx.pin(...); ctx.solve(...); ...; ctx.restore(cp)

A restore returns the context to the state it compiled to, so a solve on a
reused context gives exactly the values a fresh compile would. That is a
requirement, not an optimisation's side effect: a run's values must not depend
on what was solved before it (``test_solve_cache.py`` holds runs with and
without the cache to byte-identical logs).

A problem is keyed by its blob, which determines it completely. Entries are
evicted least-recently-used beyond ``capacity``; each holds the solver's working
memory (about 1 MiB), so the default keeps a run's footprint bounded no matter
how many distinct problems it meets. ``capacity=0`` compiles every solve
afresh -- the reference the equivalence tests compare against.

**Budget.** dv-solve's search restarts after ``luby(i) * 100`` conflicts and
gives up (``SOLVE_TIMEOUT``) after ``max_restarts`` restarts: a deterministic
bound on one solve. The default is dv-solve's own, so caching changes no
outcome; what changes is that giving up is a located :class:`SolveBudgetError`
(it used to be reported as unsat). The restart unit is left at dv-solve's
default on purpose: it is not a total budget, and a large one turns restarts
off, which makes heavy-tailed problems slower rather than bounded.

**Learning first.** Each solve first runs a clause-learning search
(``use_lcg``, ``lcg_restarts`` restarts). Its answer is final when it finds
a solution or proves there is none; only when it gives up does the plain
search settle the solve, from the same state under the full budget (see
:meth:`SolveCache.solve`). The two are complementary: on the benchmark IO
problems learning is 2-6x faster overall (nvme-bench plan §5) and refutes
what the plain search cannot, while on a wide all-different (70 locks of a
pool of 100, ``test_bc_resource_arrays.py``) it thrashes and the plain
search answers at once.

A learning search's "no solution" used to be confirmed by the plain search
too, while dv-solve's clause learning could be unsound (nvme-bench plan §5).
dv-solve's soundness campaign has since fixed every known false UNSAT and
checks learnt clauses in CI, and the confirmation cost the plain search's
refutation, which it often cannot make: inference probes chains of writers
too short to reach a state, each one UNSAT, and the run ended in a
:class:`SolveBudgetError` (pssc ``docs/design/inference-scaling-report.md``).
Which engine runs when belongs in dv-solve (dv-solve
``docs/design/growing-problems-design.md``); this is the interim policy, and
rt-eng's ``zbc_solver.c`` follows it step for step.
"""

from __future__ import annotations

import collections
import contextlib
import ctypes
from typing import Iterator, Optional

from .ops_proc import VMError

#: Compiled problems one run keeps.
DEFAULT_CAPACITY = 64
#: Restarts one solve may take before it is reported as out of budget
#: (dv-solve's default).
DEFAULT_MAX_RESTARTS = 10_000
#: Learn clauses from conflicts (dv-solve's lazy clause generation) first.
DEFAULT_USE_LCG = True
#: Restarts the learning search gets before the plain search takes over.
#: Measured (pssc ``bench/infer_power``, 2026-11-30): 5 left a 4-domain
#: power-state chain of 8 to the plain search, 26 s a run; from 20 it is
#: 0.14 s. Past 20 the problems learning cannot do pay for it before the
#: plain search answers: ``test_bc_resource_arrays.py`` takes 23 s at 5,
#: 25 s at 20, 51 s at 100 and 184 s at 1000.
DEFAULT_LCG_RESTARTS = 20


class SolveBudgetError(VMError):
    """A solve exhausted its budget: the problem may or may not have a
    solution, and the run cannot tell which."""


class SolveUnsatError(VMError):
    """No values satisfy an action's own constraints."""


class SolveCache:
    """Compiled dv-solve contexts, keyed by problem blob, least recently used
    evicted first."""

    def __init__(self, capacity: int = DEFAULT_CAPACITY,
                 max_restarts: int = DEFAULT_MAX_RESTARTS,
                 use_lcg: bool = DEFAULT_USE_LCG,
                 lcg_restarts: int = DEFAULT_LCG_RESTARTS,
                 fair_pick: bool = False):
        if capacity < 0:
            raise ValueError("capacity must be >= 0")
        if max_restarts < 1:
            raise ValueError("max_restarts must be >= 1")
        self.capacity = capacity
        self.max_restarts = max_restarts
        self.use_lcg = use_lcg
        self.lcg_restarts = lcg_restarts
        #: dv-solve's fair decision tie-break (D-B7). It changes the values
        #: a seed gives, so it is off unless asked for.
        self.fair_pick = fair_pick
        #: solves the learning search gave up on, settled by the plain search
        self.lcg_retries = 0
        self._ctxs: "collections.OrderedDict[bytes, object]" = collections.OrderedDict()
        #: problems compiled, and solves that reused a compiled problem
        self.compiles = 0
        self.hits = 0
        #: solves made (one session may hold several, or none)
        self.solves = 0
        #: solves not made: a cone's last solution answered them
        #: (``activation.Activation._reuse``)
        self.reused = 0

    def __len__(self) -> int:
        return len(self._ctxs)

    @contextlib.contextmanager
    def session(self, blob: bytes) -> Iterator[object]:
        """The compiled context of *blob*, for one solve: pins and the solve
        made in the ``with`` body are undone when it exits.

        Raises ``dv_solve.ctx.CompileUnsatError`` if the problem is unsat
        before any pin; nothing is cached then.
        """
        ctx = self._ctxs.get(blob)
        if ctx is not None:
            self._ctxs.move_to_end(blob)
            self.hits += 1
        else:
            ctx = self._compile(blob)
            if self.capacity == 0:
                try:
                    yield ctx
                finally:
                    ctx.destroy()
                return
            self._ctxs[blob] = ctx
            while len(self._ctxs) > self.capacity:
                _, old = self._ctxs.popitem(last=False)
                old.destroy()
        cp = ctx.checkpoint()
        try:
            yield ctx
        finally:
            ctx.restore(cp)

    def solve(self, ctx, seed: int) -> int:
        """``ctx.solve`` under this cache's budget.

        With ``use_lcg``, a solve is first a search that learns clauses from
        its conflicts and backjumps (``lcg_restarts`` restarts). A solution
        it finds is kept (every constraint holds on it), and so is its proof
        that there is none. If it gives up, the plain search settles the
        solve from the same state under the full ``max_restarts`` budget.
        Both steps are deterministic in the seed, so a run is still
        reproducible and a reused context still answers as a fresh one.

        A problem with soft constraints takes the plain search only: dv-solve
        relaxes a soft by rewinding to the innermost checkpoint, so the one
        the two steps need, taken after the pins, would keep a pin's
        conflict with a soft and the solve would be unsat (pssc 4f, CS.45).
        """
        self.solves += 1
        fair = self.fair_pick
        if not self.use_lcg or getattr(ctx, "pssc_soft", False):
            return ctx.solve(seed=seed, max_restarts=self.max_restarts, fair_pick=fair)
        from dv_solve.ctx import SOLVE_TIMEOUT
        cp = ctx.checkpoint()
        rc = ctx.solve(seed=seed, max_restarts=self.lcg_restarts, use_lcg=True,
                       fair_pick=fair)
        if rc != SOLVE_TIMEOUT:
            return rc                  # the session's restore pops `cp`
        ctx.restore(cp)
        self.lcg_retries += 1
        return ctx.solve(seed=seed, max_restarts=self.max_restarts, fair_pick=fair)

    def clear(self) -> None:
        """Release every compiled context."""
        while self._ctxs:
            _, ctx = self._ctxs.popitem()
            ctx.destroy()

    def _compile(self, blob):
        """*blob*, or a tuple: a base blob and blobs whose constraints are
        added to it (``activation.ActivationTable.blob``)."""
        from dv_solve.ctx import SolveCtx, CompileUnsatError
        parts = blob if isinstance(blob, tuple) else (blob,)
        raw = (ctypes.c_uint8 * len(parts[0])).from_buffer_copy(parts[0])
        ctx = SolveCtx(raw)
        for b in parts[1:]:
            aux = (ctypes.c_uint8 * len(b)).from_buffer_copy(b)
            rc = ctx.add_constraint(ctypes.addressof(aux))
            if rc != 0:
                ctx.destroy()
                if rc == -2:
                    raise CompileUnsatError("constraints unsat")
                raise RuntimeError("dv-solve add_constraint failed (%d)" % rc)
        # A soft constraint is only ever in a whole blob (its first part)
        from dv_solve.problem import _ProblemHeader
        hdr = _ProblemHeader.from_buffer_copy(parts[0][:ctypes.sizeof(_ProblemHeader)])
        ctx.pssc_soft = hdr.n_softs > 0
        self.compiles += 1
        return ctx

    def budget_message(self) -> str:
        return ("the solver gave up after %d restarts; the constraints may have "
                "no solution, or need more search than the budget allows "
                "(raise it with run_model(max_restarts=...))" % self.max_restarts)


__all__ = ["SolveCache", "SolveBudgetError", "DEFAULT_CAPACITY",
           "DEFAULT_USE_LCG", "DEFAULT_LCG_RESTARTS",
           "DEFAULT_MAX_RESTARTS"]
