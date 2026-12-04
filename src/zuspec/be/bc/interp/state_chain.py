"""State chains on dv-solve's reach constraint (LRM 18.2; dv-solve
``docs/design/growing-problems-design.md`` 4.1-4.4).

A traversal reads a state pool whose current object its constraints do not
accept. Writers must run first, possibly many in a row. This plans the
whole chain in ONE solve of the reader's cone:

* the **space**: the state pools the chain touches -- the reader's, and
  every pool a writer reads or writes (a power writer that reads a clock pool
  brings in the clock pool and its writers) -- as one product state;
* the **graph**: the product states reachable from the current objects,
  explored breadth first, never further than the horizon needs. Each edge is
  a writer's own constraints projected onto its state inputs and outputs (some
  values of its other fields take input ``s`` to output ``s'``), found by
  solving them alone with the inputs pinned and enumerating the outputs;
* the **chain**: H steps, each a writer or a skip (skips last), layer 0 the
  current objects and layer H the reader's inputs, constrained by
  ``SolveCtx.add_reach`` over the graph. With skips, horizon H covers every
  plan of at most H steps, and a horizon too short fails in propagation. H
  doubles from 1 until a plan is found or the graph is complete and holds no
  plan;
* the **run**: the plan's writers run one at a time, through inferred writer
  nodes the reader's tree holds, each solved alone with its outputs pinned
  to the planned state (its tie to its consumer off:
  ``Activation.infer_untied``). If another traversal wrote a pool first, the
  step re-plans from what is there.

The reader's other constraints, and lookahead onto later traversals of its
cone, are in the planning solve, so the target is chosen with them.

:data:`FALLBACK` means it does not apply (a writer whose state the graph
cannot represent, a space past the limits) and the probe search
(``Activation._infer_next``) takes over.
"""
from __future__ import annotations

import collections
import ctypes
from typing import Dict, List, Optional, Tuple

#: Graph limits: past these, the probe search takes over.
MAX_STATES = 20000
MAX_EDGES = 400000

FALLBACK = object()

#: Off: every state read takes the probe search (``_infer_next``). For tests
#: that show what the planner is needed for, as ``lookahead=False`` does.
ENABLED = True

#: Restarts of one edge-enumeration solve. Each is a small problem (one
#: writer, its inputs pinned) whose last solve proves there is no further
#: output -- a refutation, which only the learning search makes reliably.
EDGE_RESTARTS = 1000
#: 4b2: plans tried for one whose end every later reader accepts
LOOKAHEAD_TRIES = 8


class _Writer:
    """An inferred writer node, as the space needs it. *reads* and *writes*
    map a pool's position in the space to the cone indices of the node's
    input (or ``prev``) leaves and output leaves, in pool-leaf order; *fixed*
    pins what its solve would pin besides (component attributes)."""

    def __init__(self, node, reads, writes, enabled, fixed):
        self.node = node
        self.reads = reads
        self.writes = writes
        self.enabled = enabled
        self.fixed = fixed


class _Space:
    """The pools of a chain and their writers; the product states met so far
    and the edges out of those explored."""

    def __init__(self, pools, writers):
        self.pools = pools
        self.writers = writers
        self.off = []
        n = 0
        for p in pools:
            self.off.append(n)
            n += len(p.slots)
        self.width = n
        self.states: List[tuple] = []
        self.index: Dict[tuple, int] = {}
        #: per explored state: [(label, to)]; label k is writers[k - 1]
        self.succ: Dict[int, List[Tuple[int, int]]] = {}
        self.n_edges = 0

    def add(self, s: tuple) -> int:
        i = self.index.get(s)
        if i is None:
            i = self.index[s] = len(self.states)
            self.states.append(s)
        return i

    def part(self, s: tuple, k: int) -> tuple:
        return s[self.off[k]:self.off[k] + len(self.pools[k].slots)]


class _Plan:
    """A reader's plan: *steps* ``[(writer, product state after)]``, the next
    being ``steps[k]``, planned with *args* (what ``next_writer`` was given)."""

    def __init__(self, space, steps, args):
        self.space, self.steps, self.args = space, steps, args
        self.k = 0


class StateChains:
    """The planner of one :class:`~.activation.Activation`."""

    def __init__(self, act):
        self.act = act
        #: (writer nodes) -> space, its graph extended as states are met
        self.spaces: Dict[tuple, _Space] = {}
        #: reader -> its plan
        self.plans: Dict[int, _Plan] = {}
        #: stats
        self.plans_made = 0
        self.replans = 0
        self.edge_solves = 0
        #: reader -> why no plan was made: (space, reached states, cone), or
        #: a sentence when the planner did not apply
        self.fail: Dict[int, object] = {}

    # -- entry ---------------------------------------------------------------

    def next_writer(self, node, site, si, seed, frame, cone, pins, enabled):
        """The writer to run before *node* is solved again, None if no chain
        of writers reaches an object *node* accepts, or FALLBACK."""
        act = self.act
        if not ENABLED:
            return FALLBACK
        if act._in_atomic(node, site):
            return None
        self.fail.pop(node, None)
        space = self._space(node, si, frame, cone)
        if space is None:
            self.fail[node] = ("the writer planner cannot represent these writers' "
                               "state (several instances' pools)")
            return FALLBACK
        cur = self._cur(space, cone)
        plan = self.plans.get(node)
        if plan is not None and plan.space is space and 0 < plan.k < len(plan.steps) \
                and plan.steps[plan.k - 1][1] == cur:
            return self._start(node, plan, cur)
        args = (site, si, seed, frame, cone, pins, enabled)
        steps = self._plan(node, space, cur, args)
        if steps is None:
            self.fail[node] = (space, self._reached, cone, node)
            return steps
        if steps is FALLBACK:
            self.fail[node] = (
                "the writer planner stopped past its limits (%d states, %d edges; "
                "MAX_STATES %d, MAX_EDGES %d)" % (len(space.states), space.n_edges,
                                                 MAX_STATES, MAX_EDGES))
            return steps
        self.plans_made += 1
        plan = self.plans[node] = _Plan(space, steps, args)
        self._hold(node, space)
        return self._start(node, plan, cur)

    def _hold(self, node, space) -> None:
        """The chain holds its pools from its plan until its reader ends, as
        one traversal holds its own (LRM 13.3.1): another branch's writers
        wait (``Activation.state_wait``) rather than undo its steps. Its own
        writers are in its reader's subtree and do not. Not if another
        traversal outside its ancestors holds one of the pools already: its
        writers wait instead."""
        act = self.act
        pids = {pl.id for pl in space.pools}
        anc = act.t.ancestors[node]
        for n, live in act.state_live.items():
            if n != node and n not in anc and any(q in pids for q, _ in live):
                return
        act.state_live.setdefault(node, [(pid, True) for pid in sorted(pids)])

    def pins_for(self, p) -> Optional[list]:
        """The pins of planned writer *p*'s outputs, ``[(cone index, value)]``;
        None if it is not a planned step. Another traversal may have written
        a pool since the plan was made (a parallel branch whose own chain ran
        first): the plan is then made again from the current objects, with *p*
        as its first step, and if there is no such plan *p* runs as a free
        step (its constraints alone) and its reader plans again after it."""
        act = self.act
        ent = act.plan_out.get(p)
        if ent is None:
            return None
        reader, pre, pins = ent
        plan = self.plans.get(reader)
        if plan is None:
            return None
        space, cone = plan.space, plan.args[4]
        cur = self._cur(space, cone)
        if cur == pre:
            return pins
        w = next(w for w in space.writers if w.node == p)
        steps = self._plan(reader, space, cur, plan.args, first=space.writers.index(w) + 1)
        if steps is None or steps is FALLBACK:
            self.plans.pop(reader, None)
            act.plan_out[p] = (reader, cur, [])
            return []
        plan.steps, plan.k = steps, 1
        act.plan_out[p] = (reader, cur, self._out_pins(space, w, steps[0][1]))
        self.replans += 1
        return act.plan_out[p][2]

    def done(self, node) -> None:
        """*node* committed: its plan is over."""
        plan = self.plans.pop(node, None)
        if plan is not None:
            for w in plan.space.writers:
                self.act.infer_untied.discard(w.node)
                self.act.plan_out.pop(w.node, None)

    def why(self, node) -> str:
        """Why no chain of writers reaches what *node* accepts, for its
        unsat message: the values each state field reaches, and per writer
        the reachable states it has no step from and the constraints of
        its own that block it there. "" when the planner was not asked."""
        f = self.fail.pop(node, None)
        if f is None:
            return ""
        if isinstance(f, str):
            return f
        space, reached, cone, node = f
        names, proto = [], []
        for k, pl in enumerate(space.pools):
            for w in space.writers:
                idx = w.reads.get(k) or w.writes.get(k)
                if idx:
                    names += [cone.vars[i].name.rsplit(".", 1)[-1] for i in idx]
                    break
        states = sorted(reached, key=lambda s: (reached[s], s))
        # a state's built-in ``initial`` says nothing the user wrote
        shown = [j for j, n in enumerate(names) if n != "initial"]
        parts = ["%s reaches %s" % (names[j], _values(sorted({space.states[s][j]
                                                              for s in states})))
                 for j in shown]
        for lab, w in enumerate(space.writers, 1):
            blocked = [s for s in states
                       if s in space.succ and all(l != lab for l, _ in space.succ[s])]
            if not blocked:
                continue
            s = blocked[-1]
            at = ", ".join("%s=%s" % (names[j], space.states[s][j]) for j in shown)
            parts.append("%s: no step from %s%s" % (
                self.act.t.nodes[w.node].type_qname, at, self._blocker(w, space, s, cone)))
        who = ", ".join(self.act.t.nodes[w.node].type_qname for w in space.writers)
        return "the inferred writers (%s) reach: %s%s" % (
            who, "; ".join(parts), self._demand(node, cone))

    def _demand(self, node, cone) -> str:
        """``", and it needs <constraints>"``: *node*'s own constraints on
        its state inputs; "" when none is found."""
        act, by_slot = self.act, self._state_pools()
        path = act.t.nodes[node].path
        leaves = {v.name[len(path) + 1:] if path and v.name.startswith(path + ".") else v.name
                  for v in cone.vars if v.node == node and v.live_from in by_slot}
        cons = [act._con_own(cone, i) for i, c in enumerate(cone.constraints)
                if c.owner == node and c.kind.name in ("TYPE", "COMP")]
        need = [c for c in cons if any(x in c for x in leaves) and ".initial" not in c]
        return (", and it needs " + " and ".join(need)) if need else ""

    def _blocker(self, w, space, s, cone) -> str:
        """``": <constraints> (<file:line>)"`` of writer *w*'s own that rule
        out a step from product state *s*; "" when no core is found."""
        from .activation import _domain_value
        from .unsat_core import explain
        self._local(w, cone)
        if w.prob is None:
            return ""
        pins = {w.ix[i]: val for k, ins in w.reads.items()
                for i, val in zip(ins, space.part(space.states[s], k))}
        pins.update((w.ix[i], _domain_value(val, cone.vars[i])) for i, val in w.fixed
                    if i in w.ix)
        core, _ = explain(w.prob, pins)
        at = {id(cone.constraints[i].constraint): i for i in w.enabled}
        out = []
        for c in core:
            i = at.get(id(c))
            where = "%s:%d" % (c.loc.file or "", c.loc.line or 0)
            out.append("%s (%s)" % (self.act._con_own(cone, i), where) if i is not None
                       else where)
        return (": " + " and ".join(out)) if out else ""

    # -- the run ---------------------------------------------------------------

    def _start(self, node, plan, cur) -> int:
        act = self.act
        w, after = plan.steps[plan.k]
        plan.k += 1
        act.infer_on.add(w.node)
        act.infer_untied.add(w.node)
        act.plan_out[w.node] = (node, cur, self._out_pins(plan.space, w, after))
        tried = act.infer_tried.setdefault(node, [])
        if w.node not in tried:
            tried.append(w.node)
        return w.node

    @staticmethod
    def _out_pins(space, w, after) -> list:
        return [(i, v) for k, outs in w.writes.items()
                for i, v in zip(outs, space.part(after, k))]

    # -- the space -------------------------------------------------------------

    def _state_pools(self):
        t = self.act.t
        by_slot = self.__dict__.get("_by_slot")
        if by_slot is None:
            by_slot = self._by_slot = {s: p for p in t.pools if p.kind == "state"
                                       for s in p.slots}
        return by_slot

    def _space(self, node, si, frame, cone) -> Optional[_Space]:
        """The writers a chain for *node* may use, found through the inferred
        tree: the reader's own writers, then, for every other state pool a
        writer reads, the writers of that pool the tree holds under it. One
        node per action type, pools written and instance: the shallowest."""
        act, t = self.act, self.act.t
        by_slot = self._state_pools()
        comp = getattr(frame, "comp", None)
        insts = [nids for k, nids in si if k == comp]
        if not insts:
            insts = [nids for _, nids in si]
            for k, nids in si:
                for p in nids:
                    act.infer_comp[p] = k
        order, seen = [], set()
        q = collections.deque(p for nids in insts for p in nids)
        while q:
            p = q.popleft()
            n = t.tree.nodes[p]
            wrote = tuple(sorted(pid for x in t.state_writes[p] for _, pid in x.pools))
            key = (n.type_qname, wrote, act.infer_comp.get(p), _inst_of(n))
            if key in seen:
                continue
            seen.add(key)
            order.append(p)
            for _, by in getattr(n, "state_infer", ()):
                for _, nids in by:
                    q.extend(nids)
        key = tuple(order)
        space = self.spaces.get(key)
        if space is not None:
            return space
        pools = {}
        for v in cone.vars:
            if v.node == node and v.live_from in by_slot:
                pools.setdefault(by_slot[v.live_from].id, by_slot[v.live_from])
        for p in order:
            for v in cone.vars:
                if v.node == p and v.live_from in by_slot:
                    pools.setdefault(by_slot[v.live_from].id, by_slot[v.live_from])
            for x in t.state_writes[p]:
                for _, pid in x.pools:
                    if t.pools[pid].kind == "state":
                        pools.setdefault(pid, t.pools[pid])
        pools = [pools[k] for k in sorted(pools)]
        writers = [self._writer(p, pools, cone) for p in order]
        if not writers or any(w is None for w in writers):
            return None
        space = self.spaces[key] = _Space(pools, writers)
        return space

    def _writer(self, p, pools, cone) -> Optional[_Writer]:
        act, t = self.act, self.act.t
        pos = {pl.id: k for k, pl in enumerate(pools)}
        reads, by_slot = {}, {}
        for i, v in enumerate(cone.vars):
            if v.node != p:
                continue
            by_slot[v.slot] = i
            for k, pl in enumerate(pools):
                if v.live_from in pl.slots:
                    reads.setdefault(k, [None] * len(pl.slots))[pl.slots.index(v.live_from)] = i
        writes = {}
        for x in t.state_writes[p]:
            ks = {pos[pid] for _, pid in x.pools if pid in pos}
            if len(ks) != 1:
                return None                    # several instances' pools: not yet
            k = ks.pop()
            outs = [by_slot.get(s) for s in x.src]
            if None in outs or len(outs) != len(pools[k].slots):
                return None
            writes[k] = outs
        if not writes or any(None in r for r in reads.values()):
            return None
        mine = {i for r in reads.values() for i in r} | {i for o in writes.values() for i in o}
        fixed = []
        for i, v in enumerate(cone.vars):
            if i in mine or v.node != p or (v.rand and v.comp_read is None):
                continue
            val = act._pin(v, p, None)
            if val is not None:
                fixed.append((i, val))
        enabled = tuple(i for i, c in enumerate(cone.constraints)
                        if c.owner == p and c.kind.name in ("TYPE", "COMP"))
        return _Writer(p, reads, writes, enabled, fixed)

    def _cur(self, space, cone) -> tuple:
        """The current objects of the space's pools, as values of the cone's
        variables."""
        from .activation import _domain_value
        out = []
        for k, pl in enumerate(space.pools):
            proto = None
            for w in space.writers:
                proto = w.reads.get(k) or w.writes.get(k)
                if proto:
                    break
            out += [_domain_value(self.act.obj.get_field(s), cone.vars[i])
                    for s, i in zip(pl.slots, proto)]
        return tuple(out)

    # -- the graph -------------------------------------------------------------

    def _explore(self, space, depth, cone, seed, bfs) -> Optional[bool]:
        """Extend the search *bfs* (``[dist, frontier]``) to every state within
        *depth* steps of its start, exploring their edges as needed. True when
        nothing more is reachable, False when more may be; None past the
        limits."""
        dist, frontier = bfs
        while frontier and dist[frontier[0]] < depth:
            nxt = []
            for s in frontier:
                if s not in space.succ:
                    space.succ[s] = self._successors(space, space.states[s], cone, seed)
                    space.n_edges += len(space.succ[s])
                    if len(space.states) > MAX_STATES or space.n_edges > MAX_EDGES:
                        return None
                for _, to in space.succ[s]:
                    if to not in dist:
                        dist[to] = dist[s] + 1
                        nxt.append(to)
            bfs[1] = frontier = nxt
        return not frontier

    def _local(self, w, cone):
        """The writer's own problem: its variables and constraints alone, so
        that a solve does not label the rest of the cone; and the map from
        cone index to its variables. The cone's problem if that cannot be
        built (a constraint reading another node's variable)."""
        if not hasattr(w, "blob"):
            t = self.act.t
            idx = [i for i, v in enumerate(cone.vars) if v.node == w.node and not v.array]
            try:
                from zuspec.ir.core import scenario as SC
                from ..lower.constraints import build_solve_blob
                vs = [SC.ScSolveVar(name=cone.vars[i].name, var_id=j, slot=cone.vars[i].slot,
                                    width=cone.vars[i].width, signed=cone.vars[i].signed)
                      for j, i in enumerate(idx)]
                prob = SC.ScSolveProblem(vars=vs, input_arrays=[], constraints=[
                    cone.constraints[i].constraint for i in w.enabled])
                w.blob, w.ix = build_solve_blob(prob)[0], {i: j for j, i in enumerate(idx)}
                w.prob = prob
            except Exception:
                w.blob, w.ix = t.blob(cone, w.enabled), {i: i for i in range(len(cone.vars))}
                w.prob = None
        return w.blob, w.ix

    def _successors(self, space, s, cone, seed) -> List[Tuple[int, int]]:
        """Every (label, state) a writer takes product state *s* to."""
        from dv_solve.ctx import SOLVE_OK, SOLVE_TIMEOUT, CompileUnsatError
        from .activation import _domain_value
        act, t = self.act, self.act.t
        out = []
        for lab, w in enumerate(space.writers, 1):
            blob, ix = self._local(w, cone)
            pins = [(ix[i], val) for k, ins in w.reads.items()
                    for i, val in zip(ins, space.part(s, k))]
            pins += [(ix[i], _domain_value(val, cone.vars[i])) for i, val in w.fixed
                     if i in ix]
            outs = sorted(w.writes.items())
            flat = [ix[i] for _, o in outs for i in o]
            try:
                with act.cache.session(blob) as ctx:
                    if not all(ctx.pin(i, val) for i, val in pins):
                        continue
                    rows = None
                    if len(flat) <= 16:
                        self.edge_solves += 1
                        try:
                            rows = ctx.enumerate(flat, max_sols=MAX_EDGES, seed=seed,
                                                 max_restarts=EDGE_RESTARTS)
                        except RuntimeError as e:
                            from .solve_cache import SolveBudgetError
                            raise SolveBudgetError(
                                "enumerating what %s writes: %s" % (
                                    t.nodes[w.node].type_qname, e))
                    for vals in rows or ():
                        to = list(s)
                        at = 0
                        for k, o in outs:
                            to[space.off[k]:space.off[k] + len(o)] = vals[at:at + len(o)]
                            at += len(o)
                        out.append((lab, space.add(tuple(to))))
                    while rows is None:
                        self.edge_solves += 1
                        rc = ctx.solve(seed=seed & ((1 << 64) - 1),
                                       max_restarts=EDGE_RESTARTS, use_lcg=True)
                        if rc == SOLVE_TIMEOUT:
                            from .solve_cache import SolveBudgetError
                            raise SolveBudgetError(
                                "enumerating what %s writes: the solver gave up after "
                                "%d restarts" % (t.nodes[w.node].type_qname, EDGE_RESTARTS))
                        if rc != SOLVE_OK:
                            break
                        vals = [ctx.get_value(i) for i in flat]
                        to = list(s)
                        at = 0
                        for k, o in outs:
                            to[space.off[k]:space.off[k] + len(o)] = vals[at:at + len(o)]
                            at += len(o)
                        out.append((lab, space.add(tuple(to))))
                        if ctx.add_constraint(ctypes.addressof(_block(flat, vals))) != 0:
                            break
            except CompileUnsatError:
                continue
        return out

    # -- the plan --------------------------------------------------------------

    def _plan(self, node, space, cur, args, first=None):
        """The steps ``[(writer, product state after)]`` of a plan from *cur*
        to objects *node*'s cone accepts, the shortest there is; None if
        there is none; FALLBACK past the limits. *first*: the label the first
        step must have."""
        from dv_solve.ctx import SOLVE_OK, SOLVE_TIMEOUT, CompileUnsatError
        from .activation import _domain_value
        from .solve_cache import SolveBudgetError
        act, t = self.act, self.act.t
        site, si, seed, frame, cone, pins, enabled = args
        reader = [None] * space.width
        for i, v in enumerate(cone.vars):
            if v.node == node:
                for k, pl in enumerate(space.pools):
                    if v.live_from in pl.slots:
                        reader[space.off[k] + pl.slots.index(v.live_from)] = i
        own = {i for i in reader if i is not None}
        rest = [x for x in pins if x[0] not in own]
        proto = [None] * space.width
        for k, pl in enumerate(space.pools):
            for w in space.writers:
                idx = w.reads.get(k) or w.writes.get(k)
                if idx:
                    for j, i in enumerate(idx):
                        proto[space.off[k] + j] = cone.vars[i]
                    break
        blob = t.blob(cone, enabled)
        start = space.add(cur)
        bfs = [{start: 0}, [start]]
        self._reached = bfs[0]
        avoid = []

        def at(H):
            """A plan of at most H steps, or None; none ending in a state of
            *avoid*."""
            dist = bfs[0]
            near = sorted(s for s, d in dist.items() if d <= H)
            ix = {s: j for j, s in enumerate(near)}
            states = [space.states[s] for s in near]
            edges = [(j, 0, j) for j in range(len(near))]
            for s in near:
                for lab, to in space.succ.get(s, ()):
                    if to in ix:
                        edges.append((ix[s], lab, ix[to]))
            try:
                with act.cache.session(blob) as ctx:
                    if not all(ctx.pin(i, _domain_value(val, v)) for i, v, val in rest):
                        return None
                    layers, labels, buf = _chain(ctx.n_vars, H, cur, reader, proto)
                    if ctx.add_constraint(ctypes.addressof(buf)) != 0:
                        return None
                    for a in avoid:
                        if ctx.add_constraint(ctypes.addressof(_block(layers[H], a))) != 0:
                            return None
                    if first is not None and not ctx.pin(labels[0], first):
                        return None
                    if ctx.add_reach(layers, labels, states, edges) != 0:
                        return None
                    rc = act.cache.solve(ctx, seed)
                    if rc == SOLVE_TIMEOUT:
                        n = t.nodes[node]
                        raise SolveBudgetError(
                            "planning writers for traversal %r (%s): %s" % (
                                n.path or "<root>", n.type_qname,
                                act.cache.budget_message()))
                    if rc != SOLVE_OK:
                        return None
                    steps = []
                    for k in range(H):
                        lab = ctx.get_value(labels[k])
                        if lab == 0:
                            break
                        after = tuple(ctx.get_value(x) for x in layers[k + 1])
                        steps.append((space.writers[lab - 1], after))
                    return steps or None
            except CompileUnsatError:
                return None

        # Horizons 1, 2, 4, ... until one holds a plan; then the shortest, by
        # bisection below it (a horizon too short fails in propagation).
        lo, H = 0, 1
        while True:
            done = self._explore(space, H, cone, seed, bfs)
            if done is None:
                return FALLBACK
            steps = at(H)
            if steps is not None:
                break
            if done and H >= max(bfs[0].values()):
                return None
            lo, H = H, H * 2
        while H - lo > 1:
            mid = (lo + H) // 2
            shorter = at(mid)
            if shorter is None:
                lo = mid
            else:
                H, steps = len(shorter), shorter
        # 4b2: the object the chain ends in is also read by readers after
        # *node* (no tie puts them in its cone): of the plans this long, one
        # whose end each of them accepts, if there is one (else the first)
        later = self._later_readers(node, space)
        for _ in range(LOOKAHEAD_TRIES if later else 0):
            end = steps[-1][1]
            if all(self._accepts(r, space, end, seed) for r in later):
                break
            avoid.append(end)
            other = at(H)
            if other is None:
                break
            steps = other
        return steps

    def _later_readers(self, node, space) -> list:
        """The nodes besides *node* that read a pool of *space* and are yet
        to choose their values (with the activity's lookahead)."""
        from . import faults
        act, t = self.act, self.act.t
        if not t.tree.lookahead or faults.on("no-lookahead"):
            return []
        slots = {s for pl in space.pools for s in pl.slots}
        by_pool = self.__dict__.setdefault("_readers", {})
        key = tuple(pl.id for pl in space.pools)
        rs = by_pool.get(key)
        if rs is None:
            # pure readers: what follows a writer reads the writer's object
            rs = by_pool[key] = sorted(
                {v.node for c in t.cones for v in c.vars if v.live_from in slots}
                - {n for n in range(len(t.nodes)) if t.state_writes[n]})
        return [r for r in rs if r != node and not act.committed[r]
                and act.node_live(r)]

    def _accepts(self, r, space, end, seed) -> bool:
        """Whether reader *r*'s own constraints accept the pools' objects
        *end*."""
        act, t = self.act, self.act.t
        cone = t.cones[t.cone_of[r]]
        enabled = tuple(i for i, c, _, _, own in t.gates(cone) if own and c.owner == r)
        pins = []
        for i, v in enumerate(cone.vars):
            if v.node != r:
                continue
            for k, pl in enumerate(space.pools):
                if v.live_from in pl.slots:
                    pins.append((i, v, end[space.off[k] + pl.slots.index(v.live_from)]))
        if not pins:
            return True
        return act._attempt(r, cone, t.blob(cone, enabled), pins, seed,
                            write=False) is not None


def _values(vs) -> str:
    """Integers as runs: ``0..5``, ``0, 2..3``."""
    runs = []
    for v in vs:
        if runs and v == runs[-1][1] + 1:
            runs[-1][1] = v
        else:
            runs.append([v, v])
    return ", ".join(str(a) if a == b else "%d..%d" % (a, b) for a, b in runs)


def _inst_of(n):
    """The component instances an inferred node may run in."""
    c = getattr(n, "comp", None)
    return tuple(c) if isinstance(c, (list, tuple)) else c


def _block(outs, vals):
    """A problem forbidding the outputs *vals* (an edge already found)."""
    from dv_solve.builder import SolveProblemBuilder
    from dv_solve.problem import BIN_NEQ, BIN_OR
    b = SolveProblemBuilder()
    e = None
    for i, val in zip(outs, vals):
        ne = b.expr_binary(BIN_NEQ, b.expr_var(i), b.expr_const(val))
        e = ne if e is None else b.expr_binary(BIN_OR, e, ne)
    b.add_constraint(e)
    buf, _ = b.finalize()
    b.destroy()
    return buf


def _chain(base, H, cur, reader, proto):
    """New variables for a chain of H steps from *cur* to the reader's input
    leaves (*reader*: cone indices, None where the reader has none; *proto*:
    a cone variable of the same leaf, for its width): layers 0..H-1 and the
    labels are new, layer H is the reader's. Layer 0 is fixed to *cur*; a
    skip is followed only by skips."""
    from dv_solve.builder import SolveProblemBuilder
    from dv_solve.problem import BIN_EQ, BIN_NEQ, BIN_OR
    b = SolveProblemBuilder()
    F = len(reader)
    width = [min(v.width, 63) if v is not None and v.width else 63 for v in proto]
    signed = [bool(v.signed) if v is not None else False for v in proto]
    vid = base

    def new(w, s):
        nonlocal vid
        lo, hi = (-(1 << (w - 1)), (1 << (w - 1)) - 1) if s else (0, (1 << w) - 1)
        b.add_var(vid, w, s, lo, hi)
        vid += 1
        return vid - 1

    layers = [[new(width[f], signed[f]) for f in range(F)] for _ in range(H)]
    layers.append([reader[f] if reader[f] is not None else new(width[f], signed[f])
                   for f in range(F)])
    labels = [new(16, False) for _ in range(H)]
    for f in range(F):
        b.add_constraint(b.expr_binary(BIN_EQ, b.expr_var(layers[0][f]), b.expr_const(cur[f])))
    for k in range(H - 1):
        b.add_constraint(b.expr_binary(
            BIN_OR, b.expr_binary(BIN_NEQ, b.expr_var(labels[k]), b.expr_const(0)),
            b.expr_binary(BIN_EQ, b.expr_var(labels[k + 1]), b.expr_const(0))))
    buf, _ = b.finalize()
    b.destroy()
    return layers, labels, buf
