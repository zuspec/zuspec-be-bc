"""Buffer inference through shapes (dv-solve ``docs/design/scenario-shapes-design.md``
§5.2, steps G4b-d): the only way a buffer producer or a stream partner is
inferred.

When no completed object fits a consumer's buffer input, the consumer's
cone is solved once more as an ARRANGEMENT (``dv_solve.arrange``): its
input is a demand, each shape that may feed it (ir-core ``shapes.py``) a
template, and growth adds instances until the demand, and each instance's
own inputs, are served -- by an instance, or by an object a pool already
holds. The cone's constraints in force and its pins are in the same solve,
so lookahead holds over the whole chain.

The present instances then run one after another, producers first, each on
the hidden node ir-core laid out for its shape under this consumer
(``tree.shape_nodes``), with its shape's values pinned: only its residual is
free, and the shape's projection guarantees it a solution. The consumer is
solved again after each, as for any inferred producer (``_run_inferred``),
and picks the last one's object.

An arrangement is made once per traversal of the consumer: an object that
does not fit after its producers ran (a value an exec block changed, 5.4)
is an error, not a second arrangement.

An image carries what an arrangement reads (G7): the shapes, each shape
node's template (built where the model is lowered, :func:`shape_template`;
a component attribute in it is fixed when arranging) and its consumers'
read sets (:class:`ImageShapes`, ``model.py``).

Not here yet: early ``pre_solve`` of a type whose non-rand field decides
bind legality (§5.4; such a field is pinned to its constant initial value,
or left free); a consumer whose cone reads a list; sharing an instance
between demands (§9 Q1); an explanation naming the constraints when no
arrangement exists.
"""
from __future__ import annotations

import os
import random
from typing import Dict, List, Optional, Tuple

from zuspec.ir.core import constraint as C, expr as E, scenario as SC
from zuspec.ir.core.xf.pss_lower.shapes import BUFFER, STREAM

#: instances one arrangement may grow
LIMIT = 1024

#: How an arrangement grows (dv_solve.arrange): "levels", the shortest
#: chains first, or "path", one path a round. ``ZSP_SHAPE_GROWTH`` sets it.
GROWTH = os.environ.get("ZSP_SHAPE_GROWTH", "levels")

_MASK64 = (1 << 64) - 1


class ShapeInfer:
    """The arrangements of one :class:`~.activation.Activation`."""

    def __init__(self, act):
        self.act = act
        tree = act.t.tree
        #: hidden node -> its shape's key (inst, action); empty: off
        self.nodes: Dict[int, tuple] = getattr(tree, "shape_nodes", None) or {}
        #: consumer -> the instances still to run for it: (node, {slot:
        #: value}, its partners [(node, {slot: value}, [])])
        self.queue: Dict[int, List[tuple]] = {}
        #: G4c: node -> its streams partnered through shapes
        self.streams: Dict[int, List[str]] = {}
        for (n, f) in getattr(tree, "stream_shapes", None) or {}:
            self.streams.setdefault(n, []).append(f)
        #: G4c: node with such a stream -> (the pins of its stream's leaves,
        #: its partners), once its partners' producers have run
        self.root: Dict[int, tuple] = {}
        #: node about to be solved -> the partners it starts once solved
        self.partner_of: Dict[int, List[int]] = {}
        #: (consumer, input arranged for) in the consumer's current
        #: traversal; the input is None when not named (4k2b2b)
        self.arranged: set = set()
        #: hidden node -> the values its next solve pins, by object slot
        self.pins: Dict[int, Dict[int, int]] = {}
        #: consumer -> why its arrangement failed (the error's text)
        self.failed: Dict[int, str] = {}
        #: (shape node) -> (template buffer, n vars, slots its constraints
        #: read); per table
        self._tmpl = act.t.__dict__.setdefault("_shape_tmpl", {})
        self.arrangements = 0
        self.instances = 0

    def owns(self, infer_nodes) -> bool:
        return bool(self.nodes) and any(p in self.nodes for _, nids in infer_nodes
                                        for p in nids)

    # -- the consumer's side --------------------------------------------------

    def next(self, node, site, seed, frame, cone, pins, pk=None) -> Optional[int]:
        """The next instance to run before *node* is solved again: from its
        queue, or the first of a new arrangement (once per traversal and
        input: *pk*, the pick to feed, else the first with shapes; 4k2b2b).
        None when there is none."""
        q = self.queue.get(node)
        key = (node, pk.ref if pk is not None else None)
        if not q and key not in self.arranged:
            self.arranged.add(key)
            q = self.queue[node] = self._arrange(
                node, site, seed, cone, pins, comp=getattr(frame, "comp", None),
                pk=pk) or []
        if not q:
            return None
        p, vals, partners = q.pop(0)
        self._start(p, vals)
        if partners:
            self.partner_of[p] = [self._start(*x[:2]) for x in partners]
        return p

    def _start(self, p, vals) -> int:
        self.pins[p] = vals
        # its constraints are in force while it runs, as any inferred node's
        self.act.infer_on.add(p)
        self.instances += 1
        return p

    def stream_step(self, node, site, seed, frame, cone, pins):
        """G4c: *node*'s stream that nothing in the activity partners. The
        first call arranges; then, while its partner's producers are still
        to run, the next of them (an int); then ``(pins, partners)``: the
        values of its stream's leaves (by slot) and the partners to start
        once it is solved. None when no arrangement serves it."""
        if (node, None) not in self.arranged:
            self.arranged.add((node, None))
            plan = self._arrange(node, site, seed, cone, pins, field=self.streams[node][0],
                                 comp=getattr(frame, "comp", None))
            if plan is None:
                return None
            self.queue[node] = plan
        if self.queue.get(node):
            return self.next(node, site, seed, frame, cone, pins)
        vals, partners = self.root.pop(node)
        return vals, [self._start(*x[:2]) for x in partners]

    def pending(self, node) -> bool:
        return bool(self.queue.get(node))

    def drop(self, node) -> None:
        self.queue.pop(node, None)

    def done(self, node) -> None:
        """*node* is solved: its next traversal may arrange again."""
        self.queue.pop(node, None)
        self.arranged = {x for x in self.arranged if x[0] != node}
        self.failed.pop(node, None)
        self.root.pop(node, None)
        if node in self.nodes:
            self.act.infer_on.discard(node)

    def why(self, node) -> Optional[str]:
        """Why no arrangement fed *node*, or None when none was tried."""
        return self.failed.get(node)

    def snapshot(self):
        return ({k: list(v) for k, v in self.queue.items()}, set(self.arranged),
                dict(self.pins), dict(self.failed), dict(self.root), dict(self.partner_of))

    def restore(self, snap) -> None:
        (self.queue, self.arranged, self.pins, self.failed, self.root,
         self.partner_of) = snap

    # -- the instance's side --------------------------------------------------

    def pins_for(self, node, cone) -> Optional[list]:
        """The pins of hidden node *node*'s solve, ``[(cone index, value)]``,
        or None when it is not running an instance."""
        vals = self.pins.pop(node, None)
        if vals is None:
            return None
        return [(i, vals[v.slot]) for i, v in enumerate(cone.vars)
                if v.node == node and v.slot in vals]

    # -- the arrangement ------------------------------------------------------

    def _arrange(self, node, site, seed, cone, pins, field=None, comp=None, pk=None):
        """An arrangement for *node*: of its buffer input no completed
        object fits (*field* None), or of its stream *field* that nothing in
        the activity partners (G4c). Returns the plan (see :meth:`_emit`),
        or None, with the reason in ``failed``. Level growth first, the
        shortest chains (scenario-shapes 9, question 8); a chain past its
        levels by path, in a context of its own. A consumer whose instance
        is a choice of its cone is arranged for one candidate instance at a
        time, in an order drawn from *seed*, the choice fixed to it (G4d);
        *comp* is the traversing frame's instance; *pk* the buffer input's
        pick, when named."""
        act, t = self.act, self.act.t
        tree = t.tree
        if field is None:
            if pk is None or not self.owns(pk.infer_nodes):
                pk = next((x for x in t.nodes_picks[node] if self.owns(x.infer_nodes)), None)
            if pk is None:
                return None
            by_inst = [(kk, ns) for kk, ns in pk.infer_nodes
                       if any(p in self.nodes for p in ns)]
        else:
            pk = None
            by_inst = list(tree.stream_shapes[(node, field)])
        choice = self._choice(node, cone)
        if choice is None:
            # the instance is known: the frame's, or else the first
            mine = [x for x in by_inst if x[0] == comp]
            tries = [(x, None) for x in (mine or by_inst[:1])]
        else:
            i, off = choice
            order = list(by_inst)
            random.Random(seed).shuffle(order)
            tries = [(x, (i, x[0] - off)) for x in order]
        why = None
        for (k, nids), fix in tries:
            plan = self._arrange_k(node, site, seed, cone, pins, field, pk, k, nids, fix)
            if plan is not None:
                if fix is not None:
                    # the producers run relative to the instance arranged for
                    for item in plan:
                        for p in [item[0]] + [x[0] for x in item[2]]:
                            act.infer_comp[p] = k
                    for p in [x[0] for x in self.root.get(node, ((), ()))[1]]:
                        act.infer_comp[p] = k
                return plan
            why = why or self.failed.get(node)
        if why is not None:
            self.failed[node] = why
        return None

    def _choice(self, node, cone) -> Optional[Tuple[int, int]]:
        """``(cone index, offset)`` of the variable choosing *node*'s
        component instance (its value plus the offset), or None when its
        instance is no choice of *cone*."""
        t, x, off = self.act.t, node, 0
        while x is not None:
            nd = t.nodes[x]
            if nd.comp_slot is not None:
                i = next((i for i, v in enumerate(cone.vars) if v.slot == nd.comp_slot), None)
                return None if i is None else (i, off)
            off += nd.comp_rel or 0
            x = nd.parent
        return None

    def _arrange_k(self, node, site, seed, cone, pins, field, pk, k, nids, fix):
        """:meth:`_arrange` for the consumer in instance *k*, of whose
        shape nodes *nids*; *fix* ``(cone index, value)`` fixes its
        instance choice."""
        from dv_solve.arrange import SOLVE_DEEPER, SOLVE_LIMIT
        from dv_solve.ctx import SOLVE_UNSAT, CompileUnsatError
        act, t = self.act, self.act.t
        st = t.tree.shapes
        me = st.of(k, t.nodes[node].type_qname)
        if field is None:
            pool = next((p for kk, p in pk.pools if kk == k), None)
            root = me.port(pk.ref) if me is not None and pool is not None else None
        else:
            pool = None
            root = me.port(field) if me is not None else None
        # a producer whose claims cannot be granted now is left out (5.3:
        # pinned against the instances held at the time of the solve)
        by_key = {self.nodes[p]: p for p in nids if self._grantable(p, seed)}
        names = ", ".join("%s (%s)" % (t.nodes[p].path, t.nodes[p].type_qname)
                          for p in by_key.values()) or "none"
        self.failed[node] = ("no arrangement of the actions that may be inferred "
                             "for it makes one (candidates: %s)" % names)
        if root is None:
            return None
        if cone.id in t.array_cones:
            # a cone reading a list is solved through its handle
            # (``_attempt_arrays``), which an arrangement does not take yet
            self.failed[node] += ": not for a consumer whose constraints read a list (G4b)"
            return None
        enabled = act._enabled(cone, node, site)
        rc, plan = None, None
        for growth in (["levels", "path"] if GROWTH == "levels" else [GROWTH]):
            try:
                ctx = act.cache._compile(t.blob(cone, enabled))
            except CompileUnsatError:
                return None
            self.arrangements += 1
            try:
                rc, plan = self._arrange_in(ctx, growth, node, seed, cone, pins, pk, pool,
                                            root, by_key, enabled, fix)
            except CompileUnsatError:
                return None
            finally:
                ctx.destroy()
            if rc != SOLVE_DEEPER:
                break
        if plan is None:
            self.failed[node] += {
                SOLVE_LIMIT: ": not within %d inferred actions" % LIMIT,
                SOLVE_UNSAT: ": none can, at any depth"}.get(
                    rc, "" if rc is None else " (solve: %d)" % rc)
            return None
        self.failed.pop(node, None)
        return plan

    def _arrange_in(self, ctx, growth, node, seed, cone, pins, pk, pool, root, by_key,
                    enabled, fix=None):
        """The arrangement in *ctx*: ``(solve code, plan or None)``.

        A shape takes part in one of two roles. In its CHAIN role it serves
        a buffer input with an output, and each of its inputs, its stream
        included, is a demand. In its PARTNER role it serves a stream with
        its stream port, which is then no demand of its own (Stage A: a
        shape has at most one stream port, so a stream group is a pair).
        Each role is a template."""
        from dv_solve.arrange import Arrangement, Instance, value
        from dv_solve.ctx import SOLVE_OK
        from .activation import _domain_value
        act, t = self.act, self.act.t
        var_of = {v.slot: i for i, v in enumerate(cone.vars) if v.node == node}
        a = Arrangement(ctx, limit=LIMIT, growth=growth)
        for i, v, val in pins:
            if not a.fix(i, _domain_value(val, v)):
                return None, None
        if pk is not None and pk.sel_slot in var_of and not a.fix(var_of[pk.sel_slot], pool):
            return None, None
        if fix is not None and not a.fix(*fix):
            return None, None
        shapes = {key: t.tree.shapes.of(*key) for key in by_key}
        # the output ports a demand may be served by, per role: each a
        # port name for one demanding port ("<field>/<n>") -> template vars
        outs = {"chain": {key: {} for key in by_key}, "partner": {key: {} for key in by_key}}
        ins: Dict[tuple, Dict[str, List[int]]] = {key: {} for key in by_key}

        # LRM 18.2: the inferred action is chosen at random among those
        # that fit. A binding literal is a guard, tried 0 first, so the
        # order a demand's candidates are offered in decides among
        # equals: it is drawn from the seed
        rng = random.Random(seed)

        def serving(port, names, exclude=None):
            role = "partner" if port.kind == STREAM else "chain"
            got = []
            for c in port.cands:
                key = (c.inst, c.action)
                if c.explicit or key not in by_key or key == exclude:
                    continue
                op = shapes[key].port(c.field)
                if op is None or not all(n in op.names for n in names):
                    continue
                pname = "%s/%d" % (c.field, len(outs[role][key]))
                outs[role][key][pname] = [op.index[op.names.index(n)] for n in names]
                got.append((role, key, pname))
            rng.shuffle(got)
            return got

        def rand_names(port):
            return [n for n, r in zip(port.names, port.rand) if r]

        base = t.nodes[node].base
        root_names = [n for n in rand_names(root)
                      if base + root.slots[root.names.index(n)] in var_of]
        root_serving = serving(root, root_names)
        in_serving = {}
        for key, sh in shapes.items():
            for p in sh.ports:
                if p.kind == STREAM or p.kind == BUFFER and not p.output:
                    names = rand_names(p)
                    ins[key][p.field] = [p.index[p.names.index(n)] for n in names]
                    # a stream's partner is another shape: a pair runs
                    # together, and one node runs one instance at a time
                    in_serving[(key, p.field)] = (names, serving(
                        p, names, exclude=key if p.kind == STREAM else None))
        tid = {}
        for key in by_key:
            tmpl = self._template(by_key[key], shapes[key])
            buf = tmpl[0]
            if buf is None:
                continue
            for role in ("chain", "partner"):
                if not outs[role][key]:
                    continue            # nothing it may serve in this role
                tid[(role, key)] = a.template(buf, outputs=outs[role][key], inputs={
                    f: v for f, v in ins[key].items()
                    if role == "chain" or shapes[key].port(f).kind != STREAM},
                    fixed=self._fixed(tmpl))
        for (key, field), (names, srv) in in_serving.items():
            stream = shapes[key].port(field).kind == STREAM
            for role in ("chain", "partner"):
                if (role, key) not in tid or (stream and role == "partner"):
                    continue
                a.candidates(tid[(role, key)], field,
                             [(tid[(r2, k2)], pn) for r2, k2, pn in srv if (r2, k2) in tid])
                offers = [] if stream else self._offers(by_key[key], field, names)
                if offers:
                    a.offer(tid[(role, key)], field, [[value(x) for x in o] for o in offers])
        root_vars = [var_of[base + root.slots[root.names.index(n)]] for n in root_names]
        d = a.demand(root_vars, extends=[(tid[(r2, k2)], pn) for r2, k2, pn in root_serving
                                         if (r2, k2) in tid])
        rc = a.solve(seed=seed & _MASK64, max_restarts=act.cache.max_restarts,
                     fair_pick=True)
        if rc != SOLVE_OK:
            return rc, None
        role_of = {v: rk for rk, v in tid.items()}
        reads = set()
        con_vars = t.con_vars(cone)
        for i in enabled:
            reads.update(con_vars[i])
        plan = []

        def supplier(di, srv):
            sup = a.supplier_of(di)
            if not isinstance(sup, Instance):
                return None, None
            pn = next((pn for r2, k2, pn in srv if tid.get((r2, k2)) == sup.tid), None)
            return sup, pn

        def emit(x, out_pins):
            # Producers first: each instance after those serving its
            # inputs. A pair of matched buffer leaves is pinned on both
            # sides when the consuming side's constraints read it; every
            # other value is the instance's own solve's (the arrangement's
            # shows it has one), so a value bc places at the solve (an
            # address claim's, kept apart by the run's ledger) is not
            # fixed here. A stream's leaves are pinned on both sides: the
            # pair solve apart and exchange one object (13.2). Returns
            # (node, pins) with the instance's partners, appended to the
            # plan unless it is a partner itself (it runs with its owner).
            role, key = role_of[x.tid]
            p, sh = by_key[key], shapes[key]
            read = self._template(p, sh)[2]
            mine, partners = set(out_pins), []
            for field, di in x.inputs.items():
                names, srv = in_serving[(key, field)]
                leaves = ins[key][field]
                sup, pn = supplier(di, srv)
                if sh.port(field).kind == STREAM:
                    mine.update(leaves)
                    if sup is not None:
                        partners.append(emit(sup, outs["partner"][role_of[sup.tid][1]][pn]))
                    continue
                want = [j for j, v in enumerate(leaves) if sh.slots[v] in read]
                mine.update(leaves[j] for j in want)
                if sup is not None:
                    emit(sup, [outs["chain"][role_of[sup.tid][1]][pn][j] for j in want])
            b = t.nodes[p].base
            vals = {b + sh.slots[i]: ctx.get_value(x.var(i)) & _MASK64 for i in sorted(mine)}
            if role == "chain":
                plan.append((p, vals, partners))
            return p, vals, partners

        sup, pn = supplier(d, root_serving)
        if sup is None:
            return rc, None
        if root.kind == STREAM:
            # the node itself pins its stream's leaves, and starts the
            # partner once solved
            part = emit(sup, outs["partner"][role_of[sup.tid][1]][pn])
            self.root[node] = ({base + root.slots[root.names.index(n)]:
                                ctx.get_value(v) & _MASK64
                                for n, v in zip(root_names, root_vars)}, [part])
        else:
            emit(sup, [outs["chain"][role_of[sup.tid][1]][pn][j]
                       for j, v in enumerate(root_vars) if v in reads])
        return rc, plan

    def _offers(self, p, field, names) -> List[List[int]]:
        """The completed objects of the pool hidden node *p* picks input
        *field* from, as values of *names* (the port's rand leaves)."""
        act, t = self.act, self.act.t
        pk = next((x for x in t.nodes_picks[p] if x.ref == field), None)
        if pk is None or len(pk.pools) != 1:
            return []
        pid = pk.pools[0][1]
        leaves = list(t.pools[pid].leaves)
        if not all(n in leaves for n in names):
            return []
        at = [leaves.index(n) for n in names]
        return [[obj[0][j] for j in at]
                for objs in act.outputs.get(pid, {}).values() for obj in objs]

    def _template(self, p, sh):
        """Shape *sh*'s template for hidden node *p* (:func:`shape_template`),
        built once per table, or as an image carries it (G7)."""
        got = self._tmpl.get(p)
        if got is None:
            pre = getattr(self.act.t.tree, "shape_templates", None) or {}
            got = self._tmpl[p] = pre[p] if p in pre else shape_template(self.act.t, p, sh)
        return got

    def _fixed(self, tmpl) -> Dict[int, int]:
        """The values of a template's component attributes (G4d): fixed once
        the component tree is constructed, before any solve."""
        from .activation import _domain_value
        return {i: _domain_value(self.act.cobj.get_field(cs), SC.ScSolveVar(
            name="", var_id=i, slot=cs, width=w, signed=sg)) for i, cs, w, sg in tmpl[3]}

    def _grantable(self, p, seed) -> bool:
        """Whether hidden node *p*'s claims can be granted now: its cone
        solved alone, with the claims held now pinned as at its own solve."""
        act, t = self.act, self.act.t
        if not t.claims[p] or p not in t.cone_of:
            return True
        cone = t.cones[t.cone_of[p]]
        pins = []
        for i, v in t.pinnable(cone, p):
            pin = act._pin(v, p, None, probe=True)
            if pin is not None:
                pins.append((i, v, pin))
        # its cone is its own (no tie to another node): all of it is in force
        enabled = tuple(range(len(cone.constraints)))
        return act._attempt(p, cone, t.blob(cone, enabled), pins, seed,
                            write=False) is not None


class ImageShapes:
    """The shapes an image carries (G7), as much of ir-core's
    ``ShapeTable`` as a run reads: :meth:`of`. Their constraints are not
    carried; each shape node's template is (``tree.shape_templates``)."""

    def __init__(self, table: Dict[tuple, object]):
        self.table = table
        self.problems: Dict[str, object] = {}

    def of(self, inst: int, action: str):
        return self.table.get((inst, action))


def shape_template(t, p, sh):
    """Shape *sh* as a dv-solve template over its variables (var i is object
    slot ``sh.slots[i]``) for hidden node *p* of table *t*: ``(blob, n vars,
    the slots its constraints read, component reads)``. Its constraints but
    soft and dist ones (an instance's own solve honours those), each non-rand
    field it reads at its constant initial value (or free, when it has none:
    see the module). A component attribute (G4d) is a variable the
    arrangement fixes to its value in the shape's instance: component reads
    are ``(var, component slot, width, signed)``. Needs the shape's
    constraints, so it runs where the model is lowered; an image carries
    its result (G7)."""
    from dv_solve.ctx import SolveCtx  # noqa: F401  (the library loads)
    from zuspec.solver.translate import TranslateError, builder_sink, translate
    from zuspec.ir.core.xf.pss_lower.constraints import read_slots
    b = t.nodes[p].base
    cone = t.cones[t.cone_of[p]] if p in t.cone_of else None
    cv = {v.slot - b: v for v in (cone.vars if cone is not None else ()) if v.node == p}
    prob = t.tree.shapes.problems.get(sh.action)
    pv = {v.slot: v for v in (getattr(prob, "vars", None) or ())}
    vs, comp = [], []
    for i, s in enumerate(sh.slots):
        if s in sh.comp_reads:
            cs, w, sg = sh.comp_reads[s]
            comp.append((i, cs, w, bool(sg)))
            vs.append(SC.ScSolveVar(name="$s%d" % i, var_id=i, slot=s, width=w, signed=sg))
            continue
        v = pv.get(s) or cv.get(s)
        vs.append(SC.ScSolveVar(name="$s%d" % i, var_id=i, slot=s,
                                width=getattr(v, "width", 32) or 32,
                                signed=bool(getattr(v, "signed", False))))
    cons = [c for c in sh.constraints
            if not isinstance(c, (C.ConstraintSoft, C.ConstraintDist))]
    for s in sh.inputs:
        init = t.init_values.get(b + s)
        if isinstance(init, int):
            cons.append(C.ConstraintExpr(expr=E.ExprBin(
                lhs=E.ExprRefField(base=E.TypeExprRefSelf(), index=s),
                op=E.BinOp.Eq, rhs=E.ExprConstant(value=init))))
    sink = builder_sink()
    try:
        translate(SC.ScSolveProblem(vars=vs, constraints=cons), sink)
        buf, _ = sink.finalize()
    except TranslateError:
        buf = None
    finally:
        sink.destroy()
    return buf, len(vs), frozenset(read_slots(sh.constraints)), tuple(comp)


__all__ = ["ImageShapes", "LIMIT", "ShapeInfer", "shape_template"]
