"""
activation.py -- one activation of an exported action, and its scope solve (P1.4).

An activation is ONE object (P1-D1): every action its activity can run is a node
of the action tree (``ScActionTree``, ir-core ``xf/pss_lower/action_tree.py``)
with its own slot range, and each frame runs at its node's base. This module holds
the run-time side:

* :class:`ActivationTable` -- the tree, flattened for the interpreter: nodes,
  scopes, traversal sites, cones, and what each block resets. Built once at
  lowering (``ZbcModel.activations``).
* :class:`Activation` -- the state of one run: which nodes hold committed values,
  which sites have run, which branch scopes were entered.

**Which constraints are in force** when node N is solved (P1-D2, LRM 13.4.7-10).
A node is *live* if it holds committed values or a traversal of it is still to
come in a live scope (a branch or loop body is live once entered; any other block
with its parent). A constraint is in force when every node it reads is live --
one through a handle that will never be traversed is vacuously satisfied (13.4.8)
-- and: a type constraint, or a node's choice of component instance (P1-D4),
when its owner is live; an activity ``constraint``, when its scope is (13.1.9
b.3); a ``with``, at its own traversal, before it as lookahead, and after it
while the values it chose stand (13.1.4).

With the tree's ``lookahead`` off (calibration only, P1.6), a constraint is in
force only when every node it reads is N or holds committed values: nothing
still to be traversed constrains N's choice.

**What is pinned.** Committed values, and every non-rand value: the object's
value for a node that has started (its initial values and ``pre_solve`` have
run), else the attribute's constant initial value; a component attribute
(``comp.f``), from the component object. N's own rand values are free;
so are the rand values of live nodes not yet traversed -- that freedom IS the
lookahead (13.4.9).

**Resets (13.4.8).** Entering a node resets its subtree: its handles are
uninitialized on entry to its activity. Entering a block resets the nodes
traversed in it (and their subtrees), which is what makes a loop iteration see
fresh handles (Ex 180).

The solve problem is built per set of constraints in force (cached), from the
cone's IR, with the same translator ``SOLVE`` blobs use, and compiled once per
run (``solve_cache.SolveCache``); each solve pins the committed values between
a checkpoint and a restore. A solve that exhausts its conflict budget is a
:class:`~.solve_cache.SolveBudgetError` naming the traversal. No solution is a :class:`ScopeUnsatError` naming the
traversal and the constraints in force, never a fallback.

**A solution serves the nodes it chose freely.** Each solve of a cone finds
values for all of it, and the cone keeps them as its *witness*. When a later
node of the cone is solved, and every value now pinned equals the witness's,
and the constraints now in force are among those the witness satisfied, the
witness is a solution of this solve's problem too: the node takes its values
from it, without solving. Only values the witness solve chose -- the node's
variables were free in it -- and only once per node, so a loop iteration
never repeats the last one's values (B6e).
"""

from __future__ import annotations

import dataclasses as dc
import os
import types
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

from zuspec.ir.core import constraint as C
from zuspec.ir.core import expr as E
from zuspec.ir.core import scenario as SC
from zuspec.ir.core.expr_phase2 import ExprIfExp as _IfExpP2

from . import faults
from .ops_proc import VMError
from .solve_cache import SolveBudgetError
from .state_chain import FALLBACK as FALLBACK_CHAIN

_MASK64 = (1 << 64) - 1
#: Piece signatures one run keeps memoized before starting over
_MAX_SIGS = 4096
#: The largest slice (constraints met plus variables) ``Activation._slice``
#: remembers per node: a larger one is no O(1) piece, and a memo per node of
#: a chain's tail would hold O(N^2)
MEMO_SLICE = 256


class ScopeUnsatError(VMError):
    """No values satisfy the constraints in force at a traversal."""


@dc.dataclass
class _Node:
    path: str
    type_qname: str
    base: int
    size: int
    parent: Optional[int]
    site_base: int = 0          # its first site in ``sites``
    scope_base: int = 0         # its first scope in ``scopes``
    #: its component instance, as an offset from its parent's (the root's,
    #: from instance 0); None when its solve chooses one (P1-D4)
    comp_rel: Optional[int] = 0
    #: the slot holding that choice
    comp_slot: Optional[int] = None


@dc.dataclass
class _Branch:
    """One branch of a ``parallel``: its key below the parallel in a site's
    scope chain, the nodes in it that lock, and the node whose cone each
    probe of a footprint solves."""
    key: object
    lockers: List[int]
    probes: List[int]


@dc.dataclass
class _Par:
    """A ``parallel`` whose branches lock instances of the same pools."""
    branches: List[_Branch]
    shared: set


@dc.dataclass
class _Witness:
    """The last solution of a cone: the constraints it satisfied, every
    variable's value (a list), or a slice's (a dict by cone index), the
    variables it chose (not pinned), and the nodes that have taken their
    values from it."""
    enabled: frozenset
    values: object
    free: frozenset
    taken: set
    #: ``Activation.epoch`` and ``Activation._env()`` when it was solved:
    #: while both stand, no constraint has come into force since and no
    #: variable has become free again (``Activation._fast``)
    epoch: int = -1
    env: tuple = ()
    #: :attr:`enabled` in order, made on first use (a node's solve reports
    #: it, and sorting it per traversal made a chain O(N^2))
    order: Optional[tuple] = None


@dc.dataclass
class _Cone:
    id: int
    nodes: List[int]
    vars: List[SC.ScScopeVar]
    constraints: List[SC.ScScopeConstraint]


@dc.dataclass
class PlanLog:
    """The realised plan of a run (M8b6): what ran, with what values, and
    which way each choice went, recorded as the run decides it. Opt-in
    (``RunOpts.plan``); a run without one records nothing.

    ``occurrences``: one dict per traversal started, in start order (its
    ``id`` is its index): ``site`` (None: the root), ``path``, ``stim``,
    ``type``, ``comp`` (instance index; set when it ends), ``fields`` (name
    -> value, from its solve; empty for a node in no cone), ``start`` and
    ``end`` (this log's event counter; ``end`` None while it runs) and
    ``completed``. ``control``: one dict per choice, ``{"occ", "kind",
    "select", "value"}`` (``kind`` "select": the branch index, None when
    none was eligible); from scope entries (M8b6b), ``{"occ", "kind",
    "scope", "value"}``: ``kind`` "if" (value True: the then branch, False:
    the else branch) or "repeat" (value: the iterations whose body was
    entered; a loop that ran none has no record). Only a model with a cone
    enters scopes, so a model without one records neither.

    ``flow`` (M8b6b): one dict per flow object, ``{"id", "kind", "pool",
    "producer", "consumers", "fields"}``: ``kind`` "buffer" (an output
    picked from its pool, or a bound pair), "state" (an output, or the
    initial object, producer None) or "stream" (a bound or paired output);
    ``fields`` are the object's leaves. ``resources``: ``{"pool",
    "instance", "claims": [{"occ", "lock"}]}`` per instance claimed.
    :meth:`order` gives the realised order."""
    occurrences: List[dict] = dc.field(default_factory=list)
    control: List[dict] = dc.field(default_factory=list)
    flow: List[dict] = dc.field(default_factory=list)
    resources: List[dict] = dc.field(default_factory=list)
    tick: int = 0
    _res: Dict[tuple, dict] = dc.field(default_factory=dict, repr=False)

    def _next(self) -> int:
        self.tick += 1
        return self.tick

    def start(self, site, path: str, stim: str, type_qname: str) -> int:
        occ = len(self.occurrences)
        self.occurrences.append({
            "id": occ, "site": site, "path": path, "stim": stim,
            "type": type_qname, "comp": None, "fields": {},
            "start": self._next(), "end": None, "completed": None})
        return occ

    def end(self, occ: int, comp, completed: bool) -> None:
        o = self.occurrences[occ]
        o["comp"], o["completed"], o["end"] = comp, completed, self._next()

    def choice(self, occ, kind: str, select: int, value) -> None:
        self.control.append({"occ": occ, "kind": kind, "select": select,
                             "value": value})

    def flow_out(self, kind: str, pool: Optional[str], producer, fields: dict) -> int:
        """A new flow object; its id."""
        fid = len(self.flow)
        self.flow.append({"id": fid, "kind": kind, "pool": pool,
                          "producer": producer, "consumers": [],
                          "fields": fields})
        return fid

    def consume(self, fid: int, occ) -> None:
        if occ not in self.flow[fid]["consumers"]:
            self.flow[fid]["consumers"].append(occ)

    def claim(self, pool: str, instance: int, occ, lock: bool) -> None:
        r = self._res.get((pool, instance))
        if r is None:
            r = self._res[(pool, instance)] = {"pool": pool, "instance": instance,
                                               "claims": []}
            self.resources.append(r)
        r["claims"].append({"occ": occ, "lock": lock})

    def order(self) -> List[List[int]]:
        """The realised order: ``[a, b]`` where occurrence *a* ended before
        *b* started, transitively reduced (no *c* between them). The root
        and occurrences still running are left out."""
        done = sorted((o for o in self.occurrences
                       if o["site"] is not None and o["end"] is not None),
                      key=lambda o: o["start"])
        out = []
        for b in done:
            before = [a for a in done if a["end"] < b["start"]]
            if not before:
                continue
            # a pair is implied when some c started after a ended (and
            # ended before b started)
            last = max(a["start"] for a in before)
            out.extend([a["id"], b["id"]] for a in before if a["end"] > last)
        return sorted(out)

    def to_json(self, seed) -> dict:
        """The plan as ``pss-plan`` 1.0 (``pssc test --plan-out``): the
        records above with the run's ``seed`` and :meth:`order`."""
        return {"format": "pss-plan", "version": "1.0", "seed": seed,
                "occurrences": self.occurrences, "flow": self.flow,
                "resources": self.resources, "order": self.order(),
                "control": self.control}


#: An init value marking a node's built-in ``uid`` slot (PSS 3.1, clause 9).
UID = "uid"


class ActivationTable:
    """The action tree of one exported action, laid out for the interpreter."""

    def __init__(self, tree: SC.ScActionTree, names: List[str],
                 init_values: Dict[int, Optional[int]]):
        """*names*: the object's slot names (the root type's subtree
        layout). *init_values*: slot -> a non-rand attribute's constant
        initial value, or None where it is not a constant."""
        self.tree = tree
        self.size = tree.size
        self.nodes = [_Node(n.path, n.type_qname, n.base, n.size, n.parent,
                            comp_rel=(n.comp[0] if len(n.comp) == 1 else None),
                            comp_slot=n.comp_slot)
                      for n in tree.nodes]
        for st in reversed(tree.sites):
            self.nodes[st.owner].site_base = st.id
        for sc in reversed(tree.scopes):
            self.nodes[sc.node].scope_base = sc.id
        #: scope -> (commits on entry only, parent)
        self.scopes = [(sc.kind in SC.COMMITTING_SCOPES, sc.parent) for sc in tree.scopes]
        self.sites = [(st.owner, st.target, st.scope) for st in tree.sites]
        self.cones = [_Cone(c.id, list(c.nodes), list(c.vars), list(c.constraints))
                      for c in tree.cones]
        #: node -> the cone it is a member of
        self.cone_of: Dict[int, int] = {}
        for c in self.cones:
            for n in c.nodes:
                self.cone_of[n] = c.id
        #: the nodes' built-in ``uid`` slots (init value :data:`UID`): the
        #: VM numbers them when the activation starts
        self.uid_slots = sorted(k for k, v in init_values.items() if v is UID)
        #: node -> its own uid slot (the innermost node holding the slot);
        #: the VM renumbers it when the node is traversed again
        self.node_uid: Dict[int, int] = {}
        for slot in self.uid_slots:
            owners = [i for i, n in enumerate(self.nodes)
                      if n.base <= slot < n.base + n.size]
            if owners:
                self.node_uid[min(owners, key=lambda i: self.nodes[i].size)] = slot
        self.init_values = {k: v for k, v in init_values.items() if v is not UID}
        self.names = list(names)
        #: M9a3: node -> the inferred node whose subtree holds it (nodes
        #: are in pre-order, so a parent is seen before its children)
        self.inferred: Dict[int, int] = {}
        for nd in tree.nodes:
            if getattr(nd, "inferred_for", None) is not None:
                self.inferred[nd.id] = nd.id
            elif nd.parent in self.inferred:
                self.inferred[nd.id] = self.inferred[nd.parent]

        n = len(self.nodes)
        children: List[List[int]] = [[] for _ in range(n)]
        for i, node in enumerate(self.nodes):
            if node.parent is not None:
                children[node.parent].append(i)
        self.subtree: List[List[int]] = [self._closure(i, children) for i in range(n)]
        self.node_sites: List[List[int]] = [[] for _ in range(n)]
        for sid, (_, target, _) in enumerate(self.sites):
            self.node_sites[target].append(sid)
        # A block's own nested blocks (same node), for its reset.
        sub_scopes: List[List[int]] = [[] for _ in self.scopes]
        #: scope -> the blocks of its node it is nested in, itself first
        outer: List[List[int]] = []
        for sid, sc in enumerate(tree.scopes):
            outer.append([sid])
            p = sc.parent
            while p is not None and tree.scopes[p].node == sc.node:
                sub_scopes[p].append(sid)
                outer[sid].append(p)
                p = tree.scopes[p].parent
        # Each list below is filled by one pass over the sites (scopes),
        # each added to its holders': a written-out sequence of N
        # traversals made them N^2 (cut-points.md §8 step 6).
        #: scope -> the sites in it or in its nested blocks
        self.scope_sites: List[List[int]] = [[] for _ in self.scopes]
        for st, (_, _, ssc) in enumerate(self.sites):
            for sc in outer[ssc]:
                self.scope_sites[sc].append(st)
        self.scope_nested = sub_scopes
        #: node -> itself and the nodes above it
        up: List[List[int]] = []
        for i in range(n):
            up.append([])
            x = i
            while x is not None:
                up[i].append(x)
                x = self.nodes[x].parent
        #: node -> the sites and scopes of its subtree's activities
        self.subtree_sites: List[List[int]] = [[] for _ in range(n)]
        self.subtree_scopes: List[List[int]] = [[] for _ in range(n)]
        for st, (owner, _, _) in enumerate(self.sites):
            for a in up[owner]:
                self.subtree_sites[a].append(st)
        for sc in tree.scopes:
            for a in up[sc.node]:
                self.subtree_scopes[a].append(sc.id)
        #: cone id -> (base blob, one blob per constraint); filled on first
        #: use, or from the image (ACT) when the constraints are not kept
        self._blobs: Dict[int, Tuple[bytes, List[bytes], set]] = {}
        #: cone id -> the variables each constraint reads (:meth:`con_vars`)
        self._con_vars: Dict[int, List[Tuple[int, ...]]] = {}
        #: cone id -> its variables as a solve problem declares them (a cone
        #: with no list, whose declarations depend on nothing else)
        self._plain: Dict[int, list] = {}
        self._arrays: Dict[int, list] = {}
        self._by_node: Dict[int, dict] = {}
        #: True solves each traversal's slice of its cone (K1, pssc
        #: cut-points.md §8 step 4). On by default (owner ruling,
        #: 2026-12-01, step 6b): a slice draws other values than the whole
        #: cone on the same seed, and a table read from an image (no
        #: constraint IR) or the C engine solve whole cones, so they match
        #: an in-memory run only with this False, until they slice too
        self.slicing = True
        self._sliceable: Dict[int, bool] = {}
        self._var_cons: Dict[int, tuple] = {}
        self._own_free: Dict[tuple, frozenset] = {}
        #: True lets a traversal take its values from its cone's witness
        #: without the slice walk when nothing since the witness's solve can
        #: have changed what the walk would find (step 6c,
        #: ``Activation._fast``). False is for comparison only.
        self.fast = True
        #: test only: make the slice walk too after each fast reuse and
        #: require that it reuses the witness as well
        self.check_fast = bool(os.environ.get("ZSP_BC_CHECK_FAST"))
        self._fast_ok: Dict[int, bool] = {}
        self._slot_vars: Optional[Dict[int, list]] = None
        self._recheck: Dict[int, list] = {}
        #: (cone id, constraints, variables) -> the slice's blob
        self._slice_blobs: Dict[tuple, bytes] = {}
        self._readn: Dict[int, tuple] = {}
        #: (cone id, constraints in force) -> one blob, when a soft or dist
        #: constraint is in force (see :meth:`blob`)
        self._whole: Dict[tuple, bytes] = {}
        #: (cone id, constraints in force) -> what :meth:`blob` returns: a
        #: run meets few such signatures and solves each many times
        #: (pssc ``docs/design/long-scenario-bench.md`` §3)
        self._sigs: Dict[tuple, Tuple[bytes, ...]] = {}
        #: cone id -> :meth:`gates`, :meth:`attrs`; (cone id, node) ->
        #: :meth:`mine`, :meth:`writes`
        self._gates: Dict[int, List[tuple]] = {}
        self._attrs: Dict[int, List[tuple]] = {}
        self._mine: Dict[tuple, List[tuple]] = {}
        self._writes: Dict[tuple, List[tuple]] = {}
        self._pinnable: Dict[tuple, List[tuple]] = {}
        #: cone id -> constraint text, from the image (see :meth:`con_text`)
        self._texts: Dict[int, List[str]] = {}

        # -- flow objects and resources (B5) --
        self.pools = list(tree.pools)
        self.claims = [list(nd.claims) for nd in tree.nodes]
        #: node -> its address claims, (space, addr, size, permanent slot)
        self.addr_claims = [list(getattr(nd, "addr_claims", None) or ())
                            for nd in tree.nodes]
        #: node -> its contiguous address claims, (index in addr_claims,
        #: alignment slot, ((trait field, slot), ...)) (F7.3e)
        self.addr_contig = [list(getattr(nd, "addr_contig", None) or ())
                            for nd in tree.nodes]
        #: bug 29: node -> the claims its buffer outputs carry, (index in
        #: addr_claims, output ref); the inputs its outputs carry on, (input
        #: ref, output ref); its outputs' bound consumers, (output ref,
        #: input node, input ref)
        self.addr_carry = [list(getattr(nd, "addr_carry", None) or ())
                           for nd in tree.nodes]
        self.flow_carry = [list(getattr(nd, "flow_carry", None) or ())
                           for nd in tree.nodes]
        self.carry_binds = [list(getattr(nd, "carry_binds", None) or ())
                            for nd in tree.nodes]
        #: space -> its allocatable regions, (lo, size, trait), where the run
        #: places contiguous claims (:meth:`set_regions`)
        self.addr_regions: Dict[str, List[tuple]] = {}
        self.state_writes = [list(nd.state_writes) for nd in tree.nodes]
        self.buffer_writes = [list(nd.buffer_writes) for nd in tree.nodes]
        self.nodes_picks = [list(nd.picks) for nd in tree.nodes]
        #: node -> its ancestors (a claim of one does not exclude its own)
        self.ancestors: List[set] = []
        for i, node in enumerate(self.nodes):
            up, p = set(), node.parent
            while p is not None:
                up.add(p)
                p = self.nodes[p].parent
            self.ancestors.append(up)
        #: scope -> runs its members concurrently (parallel, schedule)
        self.concurrent_scope = [sc.kind in (SC.ScopeKind.PARALLEL, SC.ScopeKind.SCHEDULE)
                                 for sc in tree.scopes]
        #: site -> the scopes it is in, innermost first
        self.site_chain: List[List[int]] = []
        for _, _, scope in self.sites:
            chain = []
            while scope is not None:
                chain.append(scope)
                scope = tree.scopes[scope].parent
            self.site_chain.append(chain)
        #: site -> the site whose branch it is in, in a parallel its scope
        #: is: an inferred producer's is its consumer's (it runs before
        #: the consumer, in the consumer's branch), any other site its own
        self.site_home: List[int] = list(range(len(self.sites)))
        for sid, (_, target, scope) in enumerate(self.sites):
            x = target
            while tree.nodes[x].inferred_for is not None:
                x = tree.nodes[x].inferred_for[0]
            if x != target:
                home = next((s for s in self.node_sites[x] if self.sites[s][2] == scope), None)
                if home is not None:
                    self.site_home[sid] = home
        #: M9a7: the atomic blocks: nothing is inferred inside one (11.3.7)
        self.atomic = {i for i, sc in enumerate(tree.scopes)
                       if sc.kind == SC.ScopeKind.ATOMIC}
        self._conc: Dict[Tuple[int, int], Optional[int]] = {}
        self.depth = [0] * n
        for i, node in enumerate(self.nodes):
            self.depth[i] = len(self.ancestors[i])
        #: parallel scope -> its branches' footprints to choose on entry (B5e)
        self.par: Dict[int, _Par] = {}
        #: a node may take its values from its cone's last solution (B6e);
        #: off only to compare against solving every traversal
        self.reuse = True
        #: cone id -> the arrays a bulk read of its values fills
        self._readback: Dict[int, tuple] = {}
        #: (cone id, enabled, pinned) -> its dv-solve handle (``handle``)
        self._handles: Dict[tuple, object] = {}
        #: cone ids whose constraints read a list (F6.10d)
        self.array_cones = {c.id for c in self.cones if any(v.array for v in c.vars)}
        #: F8.6e: (pool id, instance) -> the slots of its rand attributes
        self.attr_slots: Dict[tuple, List[int]] = {}
        for c in self.cones:
            for v in c.vars:
                if v.attr_pool is not None:
                    sl = self.attr_slots.setdefault((v.attr_pool, v.attr_inst), [])
                    if v.slot not in sl:
                        sl.append(v.slot)
        kids: Dict[Optional[int], List[int]] = {}
        for sc in tree.scopes:
            kids.setdefault(sc.parent, []).append(sc.id)
        for par in tree.scopes:
            if par.kind != SC.ScopeKind.PARALLEL:
                continue
            branches = []
            keys = [c for c in kids.get(par.id, ()) if tree.scopes[c].node == par.node]
            keys += [("site", st.id) for st in tree.sites
                     if st.scope == par.id and self.site_home[st.id] == st.id]
            for key in keys:
                if isinstance(key, tuple):
                    sites = [s for s in range(len(self.sites)) if self.site_home[s] == key[1]]
                else:
                    inside, todo = set(), [key]
                    while todo:
                        x = todo.pop()
                        inside.add(x)
                        todo.extend(kids.get(x, ()))
                    sites = [st.id for st in tree.sites if st.scope in inside]
                nodes = set()
                for st in sites:
                    nodes.update(self.subtree[self.sites[st][1]])
                lockers = sorted(x for x in nodes if any(c.lock for c in self.claims[x]))
                probes = {}
                for x in sorted(nodes, key=lambda x: self.depth[x]):
                    cid = self.cone_of.get(x)
                    if cid is not None and cid not in probes and any(
                            self.cone_of.get(y) == cid for y in lockers):
                        probes[cid] = x
                branches.append(_Branch(key, lockers, list(probes.values())))
            used: Dict[int, int] = {}
            for br in branches:
                for pid in {pid for x in br.lockers for c in self.claims[x]
                            if c.lock for _, pid in c.pools}:
                    used[pid] = used.get(pid, 0) + 1
            shared = {pid for pid, k in used.items() if k > 1}
            if shared:
                self.par[par.id] = _Par(branches, shared)

    def concurrent(self, a: int, b: int) -> Optional[int]:
        """The parallel (or schedule) scope in which sites *a* and *b* are
        in different branches, so every action reached through one is
        concurrent with every action reached through the other (LRM 11.3.4);
        None if there is none."""
        key = (a, b) if a <= b else (b, a)
        if key not in self._conc:
            ca, cb = self.site_chain[a], self.site_chain[b]
            sb = set(cb)
            out = None
            for i, sc in enumerate(ca):
                if sc in sb:
                    j = cb.index(sc)
                    below_a = ca[i - 1] if i else ("site", self.site_home[a])
                    below_b = cb[j - 1] if j else ("site", self.site_home[b])
                    if self.concurrent_scope[sc] and below_a != below_b:
                        out = sc
                    break
            self._conc[key] = out
        return self._conc[key]

    @staticmethod
    def _closure(i, children) -> List[int]:
        out, todo = [], [i]
        while todo:
            x = todo.pop()
            out.append(x)
            todo.extend(children[x])
        return sorted(out)

    def own_fields(self, node: int) -> List[Tuple[int, str]]:
        """*node*'s own named slots, not its children's, as (slot, name
        without the node's path): what a plan records as its values."""
        cache = self.__dict__.setdefault("_own", {})     # a table from an image too
        own = cache.get(node)
        if own is None:
            n = self.nodes[node]
            kids = [(c.base, c.base + c.size) for c in self.nodes if c.parent == node]
            pre = n.path + "." if n.path else ""
            own = [(s, self.names[s][len(pre):] if self.names[s].startswith(pre)
                    else self.names[s])
                   for s in range(n.base, min(n.base + n.size, len(self.names)))
                   if self.names[s] and not any(lo <= s < hi for lo, hi in kids)]
            cache[node] = own
        return own

    def site(self, node: int, local: int) -> int:
        return self.nodes[node].site_base + local

    def values(self, ctx, cone: _Cone) -> list:
        """Every variable of *cone* in the last solution of *ctx*, in one
        read."""
        arrs = self._readback.get(cone.id)
        if arrs is None:
            import ctypes
            n = len(cone.vars)
            ids = (ctypes.c_uint32 * n)(*range(n))
            arrs = self._readback[cone.id] = (ids, (ctypes.c_int64 * n)(), n)
        ids, out, n = arrs
        ctx.get_values(ids, out, n)
        return list(out)

    def slice_values(self, ctx, n: int) -> list:
        """Variables 0..*n*-1 of *ctx*'s last solution, in one read."""
        arrs = self._readn.get(n)
        if arrs is None:
            import ctypes
            arrs = self._readn[n] = ((ctypes.c_uint32 * n)(*range(n)),
                                     (ctypes.c_int64 * n)())
        ids, out = arrs
        ctx.get_values(ids, out, n)
        return list(out)

    # -- the problem of one set of constraints in force ----------------------

    def blob(self, cone: _Cone, enabled: Tuple[int, ...]) -> Tuple[bytes, ...]:
        """The problem of *cone* with the constraints *enabled* in force:
        the cone's base blob (its variables) and the blob of each enabled
        constraint, which ``SolveCache`` adds to the base (dv-solve
        ``add_constraint``). One base and one blob per constraint per cone,
        so the image can carry them and any engine compose the subset.

        Except a soft or dist constraint: dv-solve ``add_constraint`` keeps
        only the hard constraints of an added blob, so a set in force with
        one of them is one blob of the whole problem (F3.2b; not from an
        image, which keeps no constraints)."""
        key = (cone.id, enabled)
        got = self._sigs.get(key)
        if got is None:
            if len(self._sigs) >= _MAX_SIGS:
                self._sigs.clear()          # a run with unbounded signatures
            got = self._sigs[key] = self._blob(cone, enabled)
        return got

    def _blob(self, cone: _Cone, enabled: Tuple[int, ...]) -> Tuple[bytes, ...]:
        parts = self._blobs.get(cone.id)
        if parts is None:
            from ..lower.constraints import build_solve_blob, solve_blob_vars
            # A constraint's blob declares only the variables it reads (an
            # added blob may leave the base's others undeclared), so the
            # blobs of a cone cost its constraints' size, not constraints
            # times variables (cut-points.md §8 step 4). A cone with a list
            # declares every variable, as its handle numbers them.
            own = (None if any(v.array for v in cone.vars) else self.con_vars(cone))
            # A constraint with selectors (an `||` over `&&`s, as an
            # executor claim's match) declares them past the base's
            # variables, so two such would number theirs alike (-4). The
            # base declares a spare 1-bit variable per selector of every
            # constraint, and each constraint's blob the spares of those
            # before it: its selectors land on spares of its own, which
            # any engine adds in any order (F8.6c2). Such a blob declares
            # every variable, so its selectors number past them.
            n = solve_blob_vars(self._problem(cone, ()))
            k = []
            for i in range(len(cone.constraints)):
                only = None if own is None else own[i]
                k.append(solve_blob_vars(self._problem(cone, (i,), only=only))
                         - (n if only is None else len(only)))
            base, _ = build_solve_blob(self._problem(cone, (), spare=sum(k)))
            before = [0]                     # sum(k[:i]), not O(C) per constraint
            for x in k:
                before.append(before[-1] + x)
            parts = self._blobs[cone.id] = (base, [
                build_solve_blob(self._problem(
                    cone, (i,), spare=before[i],
                    only=None if own is None or k[i] else own[i]))[0]
                for i in range(len(cone.constraints))], {
                i for i in range(len(cone.constraints)) if k[i]})
        if cone.constraints and any(
                isinstance(cone.constraints[i].constraint,
                           (C.ConstraintSoft, C.ConstraintDist))
                for i in enabled):
            whole = self._whole.get((cone.id, enabled))
            if whole is None:
                from ..lower.constraints import build_solve_blob
                whole = self._whole[cone.id, enabled] = build_solve_blob(
                    self._problem(cone, enabled))[0]
            return (whole,)
        base, cons, _ = parts
        return (base,) + tuple(cons[i] for i in enabled)

    def gates(self, cone: _Cone) -> List[tuple]:
        """Per constraint of *cone*, what its being in force depends on
        that the run does not change: ``(index, constraint, is an INFER
        constraint, the inferred subtrees it reads, is a TYPE or COMP
        constraint over its owner alone)``. ``_in_force`` asked this of
        every constraint on every solve."""
        g = self._gates.get(cone.id)
        if g is None:
            inf = self.inferred
            K = SC.ScopeConstraintKind
            g = self._gates[cone.id] = [
                (i, c, c.kind == K.INFER,
                 frozenset(inf[n] for n in (c.owner, *c.nodes) if n in inf),
                 c.kind in (K.TYPE, K.COMP) and set(c.nodes) <= {c.owner})
                for i, c in enumerate(cone.constraints)]
        return g

    def mine(self, cone: _Cone, node: int) -> List[tuple]:
        """The variables of *cone* that are *node*'s, ``(index, var)``."""
        key = (cone.id, node)
        m = self._mine.get(key)
        if m is None:
            by = self._by_node.get(cone.id)
            if by is None:
                # one pass per cone, not one per node: a cone of N nodes
                by = self._by_node[cone.id] = {}
                for i, v in enumerate(cone.vars):
                    by.setdefault(v.node, []).append((i, v))
            m = self._mine[key] = by.get(node, [])
        return m

    @staticmethod
    def _never_pinned(v, node: int) -> bool:
        # a solve of *node* never pins *v*: its own rand variable that
        # nothing else fixes
        return (v.node == node and v.rand and v.live_from is None
                and v.busy_pool is None and v.attr_pool is None
                and v.comp_read is None and v.loop_local is None)

    def pinnable(self, cone: _Cone, node: int) -> List[tuple]:
        """``(index, var)`` of each variable of *cone* that
        ``Activation._pin`` may pin when *node* is solved: all but *node*'s
        own rand variables that nothing else fixes, which it never pins."""
        key = (cone.id, node)
        p = self._pinnable.get(key)
        if p is None:
            p = self._pinnable[key] = [
                (i, v) for i, v in enumerate(cone.vars)
                if not self._never_pinned(v, node)]
        return p

    def writes(self, cone: _Cone, node: int) -> List[tuple]:
        """What a solve of *node* writes back: ``(index, slot, name)`` of
        each of its scalar variables chosen (rand) or read (a state input),
        name None for a state input. Not a resource's busy word or
        attribute, which ``_keep_attrs`` and the claim write."""
        key = (cone.id, node)
        w = self._writes.get(key)
        if w is None:
            w = self._writes[key] = [
                (i, v.slot, v.name if v.rand else None) for i, v in self.mine(cone, node)
                if not v.array and (v.rand or v.live_from is not None)
                and v.busy_pool is None and v.attr_pool is None]
        return w

    def attrs(self, cone: _Cone) -> List[tuple]:
        """``(index, slot)`` of each resource attribute of *cone*."""
        a = self._attrs.get(cone.id)
        if a is None:
            a = self._attrs[cone.id] = [(i, v.slot) for i, v in enumerate(cone.vars)
                                        if v.attr_pool is not None]
        return a

    def bound_blob(self, cone: _Cone, bounds: Dict[str, tuple]) -> Optional[bytes]:
        """A blob that keeps each rand variable of *cone* named in *bounds*
        within its ``(lo, hi)`` (either None: unbounded), or None if *bounds*
        names none of them. (A property test's shrink: P5.5.)"""
        cons = []
        for v in cone.vars:
            b = (bounds.get(v.name, bounds.get(v.slot))  # name, or slot
                 if v.rand else None)
            if b is None:
                continue
            ref = E.ExprRefField(base=E.TypeExprRefSelf(), index=v.slot)
            for op, k in ((E.BinOp.GtE, b[0]), (E.BinOp.LtE, b[1])):
                if k is not None:
                    cons.append(C.ConstraintExpr(expr=E.ExprBin(
                        lhs=ref, op=op, rhs=E.ExprConstant(value=k))))
        if not cons:
            return None
        from ..lower.constraints import build_solve_blob
        p = self._problem(cone, ())
        return build_solve_blob(dc.replace(p, constraints=cons))[0]

    def set_regions(self, memmap: dict) -> None:
        """Take the allocatable regions of each space from *memmap* (pssc
        ``_memmap``): a transparent region from its ``addr``, a contiguous
        one from its opaque ``base`` (F7.3e)."""
        spaces = memmap.get("spaces") or []
        self.addr_regions = {}
        for r in memmap.get("regions") or ():
            lo = r.get("addr") if r.get("addr") is not None else r.get("base")
            if not r.get("allocatable") or lo is None:
                continue
            self.addr_regions.setdefault(spaces[r["space"]]["path"], []).append(
                (lo, r["size"], dict(r.get("trait") or {})))

    def apart_blob(self, cone: _Cone, apart) -> bytes:
        """A blob that keeps each address claim in *apart*, ``(addr slot,
        size slot, lo, hi)``, out of the live interval ``[lo, hi)``: ``addr
        >= hi || lo >= addr + size``. (No ``&&`` inside the ``||``: that
        needs selector variables, which an added blob cannot declare.)"""
        def ref(slot):
            return E.ExprRefField(base=E.TypeExprRefSelf(), index=slot)
        cons = []
        for a, sz, lo, hi in apart:
            cons.append(C.ConstraintExpr(expr=E.ExprBin(
                lhs=E.ExprBin(lhs=ref(a), op=E.BinOp.GtE,
                              rhs=E.ExprConstant(value=hi)),
                op=E.BinOp.Or,
                rhs=E.ExprBin(lhs=E.ExprConstant(value=lo), op=E.BinOp.GtE,
                              rhs=E.ExprBin(lhs=ref(a), op=E.BinOp.Add,
                                            rhs=ref(sz))))))
        from ..lower.constraints import build_solve_blob
        p = self._problem(cone, ())
        return build_solve_blob(dc.replace(p, constraints=cons))[0]

    def cone_image(self, cone_id: int) -> Tuple[bytes, List[bytes], List[str]]:
        """Cone *cone_id*'s base blob, blob per constraint and constraint
        text, as the image (ACT) stores them."""
        cone = next(c for c in self.cones if c.id == cone_id)
        self.blob(cone, ())
        base, cons, _ = self._blobs[cone_id]
        return base, list(cons), [self.con_text(cone, i) for i in range(len(cone.constraints))]

    def load_cone(self, cone_id: int, base: bytes, cons: List[bytes], texts: List[str]) -> None:
        """Set a cone's blobs and constraint text read from the image."""
        # (no selector sets: an image keeps no constraints to rebuild one blob)
        self._blobs[cone_id] = (base, list(cons), set())
        self._sigs.clear()
        self._texts[cone_id] = list(texts)

    def con_text(self, cone: _Cone, i: int) -> str:
        """Constraint *i* of *cone* as written, for an unsat message."""
        texts = self._texts.get(cone.id)
        if texts is not None:
            return texts[i]
        return describe(cone.constraints[i].constraint, self.names)

    def handle(self, cone: _Cone, enabled, pinned: frozenset):
        """dv-solve's handle of *cone*'s problem with the constraints
        *enabled* in force and the variables *pinned* (cone.vars indices)
        given as state: a cone that reads a list (F6.10d), whose elements
        are passed per solve. Its var ids skip the list variables."""
        key = (cone.id, enabled, pinned)
        h = self._handles.get(key)
        if h is None:
            if any(c.constraint is None for c in cone.constraints):
                # Read from an image, which keeps per-constraint blobs only;
                # the handle needs the whole problem (F6.10f4b).
                raise VMError("an activity constraint reads or solves a list: "
                              "the .zbc image cannot carry that yet; run the "
                              "model in memory (the Python engine)")
            from dv_solve.handle import SolveHandle
            from ..lower.constraints import build_solve_blob
            buf, _ = build_solve_blob(self._problem(cone, enabled, pinned))
            h = self._handles[key] = SolveHandle(
                buf, [(v.width, v.signed) for v in cone.vars if not v.array],
                [(v.width, v.signed) for v in cone.vars if v.array])
        return h

    def con_vars(self, cone: _Cone) -> List[Tuple[int, ...]]:
        """Per constraint of *cone*, the indices of the cone variables it
        reads, ascending."""
        got = self._con_vars.get(cone.id)
        if got is None:
            at = {v.slot: k for k, v in enumerate(cone.vars)}
            got = self._con_vars[cone.id] = [
                tuple(sorted({at[s] for s in _slots_read(c.constraint, []) if s in at}))
                for c in cone.constraints]
        return got

    # -- commit slicing (K1, cut-points.md §8 step 4) --------------------------

    def sliceable(self, cone: _Cone) -> bool:
        """Whether a solve in *cone* may solve a slice of it: the cone's
        constraints are at hand (not an image's) and it reads no list."""
        ok = self._sliceable.get(cone.id)
        if ok is None:
            ok = self._sliceable[cone.id] = not any(
                c.constraint is None for c in cone.constraints) and not any(
                v.array for v in cone.vars)
        return ok and self.slicing

    def fast_ok(self, cone: _Cone) -> bool:
        """Whether ``Activation._fast`` may serve *cone*: no variable is
        a resource's busy word or attribute, whose pins follow the pools
        rather than the object, and none is a list."""
        ok = self._fast_ok.get(cone.id)
        if ok is None:
            ok = self._fast_ok[cone.id] = not any(
                v.busy_pool is not None or v.attr_pool is not None or v.array
                for v in cone.vars)
        return ok

    def slot_vars(self) -> Dict[int, list]:
        """Object slot -> ``(cone id, index, var)`` of each cone variable
        held there."""
        sv = self._slot_vars
        if sv is None:
            sv = self._slot_vars = {}
            for cone in self.cones:
                for i, v in enumerate(cone.vars):
                    sv.setdefault(v.slot, []).append((cone.id, i, v))
        return sv

    def recheck(self, cone: _Cone) -> List[tuple]:
        """``(index, var)`` of each variable of *cone* pinned to a value
        outside the action object (a component attribute), which a write
        to the object does not show."""
        r = self._recheck.get(cone.id)
        if r is None:
            r = self._recheck[cone.id] = [(i, v) for i, v in enumerate(cone.vars)
                                          if v.comp_read is not None]
        return r

    def var_cons(self, cone: _Cone) -> Tuple[List[List[int]], List[int]]:
        """Per variable of *cone*, the constraints that read it; and the
        constraints that read none."""
        got = self._var_cons.get(cone.id)
        if got is None:
            by = [[] for _ in cone.vars]
            none = []
            for i, ks in enumerate(self.con_vars(cone)):
                for k in ks:
                    by[k].append(i)
                if not ks:
                    none.append(i)
            got = self._var_cons[cone.id] = (by, none)
        return got

    def own_free(self, cone: _Cone, node: int) -> frozenset:
        """The variables of *cone* a solve of *node* never pins: those of
        its own the ``pinnable`` list leaves out."""
        key = (cone.id, node)
        got = self._own_free.get(key)
        if got is None:
            got = self._own_free[key] = frozenset(
                i for i, v in self.mine(cone, node) if self._never_pinned(v, node))
        return got

    def slice_blob(self, cone: _Cone, cons: Tuple[int, ...], vs: Tuple[int, ...]) -> bytes:
        """The problem of a slice of *cone*: variables *vs* (cone indices,
        ascending), numbered 0.. in that order, and constraints *cons*."""
        key = (cone.id, cons, vs)
        got = self._slice_blobs.get(key)
        if got is None:
            from ..lower.constraints import build_solve_blob
            if len(self._slice_blobs) >= _MAX_SIGS:
                self._slice_blobs.clear()
            cv = cone.vars
            got = self._slice_blobs[key] = build_solve_blob(SC.ScSolveProblem(
                vars=[SC.ScSolveVar(name=cv[k].name, var_id=j, slot=cv[k].slot,
                                    width=cv[k].width, signed=cv[k].signed)
                      for j, k in enumerate(vs)],
                constraints=[cone.constraints[i].constraint for i in cons]))[0]
        return got

    def _problem(self, cone: _Cone, enabled, pinned=frozenset(),
                 spare: int = 0, only=None) -> SC.ScSolveProblem:
        # A list a constraint reads is an input array (F6.10d), so the
        # cone's scalars are solved by dv-solve's handle, the inputs (and
        # the variables *pinned*) as state. *spare*: 1-bit variables past
        # the cone's, as a selector is declared (see ``blob``); their slots
        # are no field's. *only*: the cone variables to declare (a cone with
        # no list), each under its own id; None declares every one.
        arrays = self._arrays.get(cone.id)
        if arrays is None:                   # once per cone: asked per constraint
            arrays = self._arrays[cone.id] = [v for v in cone.vars if v.array]
        vs = None if arrays else self._plain.get(cone.id)
        if vs is None:
            vs = [SC.ScSolveVar(name=v.name, var_id=i, slot=v.slot,
                                width=v.width, signed=v.signed,
                                input=bool(arrays) and (not v.rand or k in pinned))
                  for i, (k, v) in enumerate((k, v) for k, v in enumerate(cone.vars)
                                             if not v.array)]
            if not arrays:
                self._plain[cone.id] = vs     # the same for every problem
        n = len(vs)
        vs = list(vs) if only is None else [vs[k] for k in only]
        vs += [SC.ScSolveVar(name=f"$sel{j}", var_id=n + j, slot=(1 << 30) + j,
                             width=1, signed=False) for j in range(spare)]
        return SC.ScSolveProblem(
            vars=vs,
            input_arrays=[SC.ScSolveArray(name=v.name, array_id=i, slot=v.slot,
                                          width=v.width, signed=v.signed, rand=v.rand)
                          for i, v in enumerate(arrays)],
            constraints=[cone.constraints[i].constraint for i in enabled])

    def check(self) -> None:
        """Build each cone with every constraint enabled, so a constraint the
        solver cannot take is a lowering error, not a run-time one."""
        for c in self.cones:
            self.blob(c, tuple(range(len(c.constraints))))


class Activation:
    """The state of one run of an :class:`ActivationTable`."""

    def __init__(self, table: ActivationTable, obj, cache=None, cobj=None,
                 bounds: Optional[Dict[str, tuple]] = None, heap=None,
                 plan: Optional[PlanLog] = None):
        """*cache*: the run's :class:`~.solve_cache.SolveCache` (a private
        one when None). *cobj*: the component object, which a constraint
        reading a component attribute is pinned from. *bounds*: rand
        variable name (as the cone names it), or object slot, -> ``(lo, hi)``, held as extra
        constraints in every solve (a property test's shrink). *plan*: the
        :class:`PlanLog` the run's traversals and values are recorded in."""
        self.t = table
        self.plan = plan
        #: node -> its current traversal's occurrence in :attr:`plan`
        self.occ: List[Optional[int]] = [None] * len(table.nodes)
        #: state pool -> its current object's flow id in :attr:`plan`
        self.state_cur: Dict[int, int] = {}
        #: state pool -> the node that output its current object (for the
        #: inexact-cut hint of an unsat state read)
        self.state_by: Dict[int, int] = {}
        #: flow bind index -> the flow id one side of it opened, until the
        #: other side commits
        self.bind_open: Dict[int, int] = {}
        #: loop scope -> its open repeat record in :attr:`plan`
        self.loop_rec: Dict[int, dict] = {}
        self.obj = obj
        self.cobj = cobj
        self.bounds = bounds or {}
        #: the run's heap, which a list a constraint reads is in (F6.10d)
        self.heap = heap
        self._bound_blobs: Dict[int, Optional[bytes]] = {}
        self._leaf_memo: Dict[tuple, bool] = {}   # _leaf_ok
        #: rand variable name -> the value its node's solve chose
        self.solved: Dict[str, int] = {}
        if cache is None:
            from .solve_cache import SolveCache
            cache = SolveCache()
        self.cache = cache
        n = len(table.nodes)
        self.committed = [False] * n
        #: M9a3: the inferred nodes bc runs now; the others' constraints
        #: are off
        self.infer_on: set = set()
        #: consumer -> the inferred nodes run for its pending solve, in order
        self.infer_tried: Dict[int, List[int]] = {}
        #: state chains (state_chain.py): writers run for a planned step,
        #: their tie to the reader off and their outputs pinned
        self.infer_untied: set = set()
        #: readers whose flow ties are dropped, until they are solved or
        #: reset: a solve with them in force had no solution (``_untie``)
        self.flow_untied: set = set()
        #: 3d2: per if branch scope, whether it is blocked (``_if_blocked``),
        #: asked once per solve; and whether a probe of one is running
        self.if_memo: Dict[int, bool] = {}
        self.if_probe = False
        self.solve_comp = None
        self.plan_out: Dict[int, list] = {}
        from .state_chain import StateChains
        self.chains = StateChains(self)
        #: G4b: buffer inference through shapes (shape_infer.py)
        from .shape_infer import ShapeInfer
        self.shape_inf = ShapeInfer(self)
        #: M9b1c: inferred node -> the component instance it runs in, when
        #: the consumer's solve chooses one among several
        self.infer_comp: Dict[int, int] = {}
        #: M9a6b: producer -> the inferred stream partners its solve picked,
        #: started with it once it commits
        self.partners: Dict[int, List[int]] = {}
        #: M9a9d: node -> the (pool, writes) state references of its
        #: traversal in progress; frames waiting for one to end (13.3.1)
        self.state_live: Dict[int, List[tuple]] = {}
        self.state_waiters: List = []
        #: waiters an ended traversal releases; the VM readies them
        self.waking: List = []
        self.started = [False] * n
        #: F2.6: node -> how many traversals of it have started (never
        #: reset; a stimulus id's ``#n``)
        self.visits = [0] * n
        #: the root's stimulus id, which its nodes' ids start with
        self.stim = ""
        self.by_site: List[Optional[int]] = [None] * n
        #: the site each started node was entered through (``enter_node``)
        self.entered_by: List[Optional[int]] = [None] * n
        #: 1e: node -> the object its buffer input picked (``id``), while
        #: it holds its values; a node tied to it by ``==`` picks only that
        self.pick_obj: List[Optional[int]] = [None] * n
        self.fired = [False] * len(table.sites)
        self.entered = [False] * len(table.scopes)
        # -- the claim table (B5, D-B12) --
        #: an event counter: when a scope was entered, when a claim was made
        self.clock = 0
        self.entered_at = [0] * len(table.scopes)
        #: pool id -> the claims held now: [node, site, instance_id, lock, at]
        self.holds: Dict[int, List[list]] = {}
        #: node -> its held claims, as (pool id, claim)
        self.held_by: Dict[int, List[tuple]] = {}
        #: node -> its live address claims, as (space, ledger entry)
        self.addr_held_by: Dict[int, List[tuple]] = {}
        #: pool id -> released claims, (node, site, instance_id, lock) -> the
        #: latest made. A released claim matters only to a claim concurrent
        #: with it, and only if made since their parallel was entered, so the
        #: latest of each is all that is kept: the table stays the size of
        #: the tree, however long the run.
        self.released: Dict[int, Dict[tuple, int]] = {}
        #: F7.3d: space -> the address claims live now: [node, site, addr,
        #: size, permanent, at]. Released when the node completes (LRM
        #: Table 29), unless permanent (the end of the test, 24.8.5)
        self.addr_live: Dict[str, List[list]] = {}
        #: space -> released address claims, (node, site, addr, size) -> the
        #: latest made (as :attr:`released`)
        self.addr_released: Dict[str, Dict[tuple, int]] = {}
        #: F7.7a: the latest released address claims, newest last, as
        #: (space, addr, size, stim, type): who owned a region a late write
        #: hits. Bounded: only for attribution (:meth:`owners`)
        self.addr_history: Deque[tuple] = deque(maxlen=64)
        #: bug 29: an allocation a buffer object carries past its claimer
        #: (LRM 24.8.5, Table 29): id(ledger entry) -> [space, entry, holders]
        #: (each object carrying it, and each bound consumer waiting for
        #: it); released when the last lets go
        self.addr_refs: Dict[int, list] = {}
        #: id(buffer object) -> the allocations it carries, (space, entry)
        self.obj_allocs: Dict[int, List[tuple]] = {}
        #: id(buffer object) -> [consumers running, consumers completed]
        self.obj_users: Dict[int, List[int]] = {}
        #: node -> the carrying objects it picked: (input ref, pool, object)
        self.node_objs: Dict[int, List[tuple]] = {}
        #: P1.6b: state pool id -> the allocations its current object and
        #: its `prev` carry, [prev's, current's] (a third write releases
        #: the oldest)
        self.state_allocs: Dict[int, List[List[tuple]]] = {}
        #: input node -> (input ref, space, entry) a bound producer passed it
        self.bound_allocs: Dict[int, List[tuple]] = {}
        #: buffer pool id -> times picked -> the objects completed actions
        #: output to it that were picked that many times: [values, times
        #: picked, index in its list]
        self.outputs: Dict[int, Dict[int, List[list]]] = {}
        #: parallel scope -> (entered at, per branch: pool id -> footprint)
        self.footprint: Dict[int, Tuple[int, List[Dict[int, int]]]] = {}
        #: P5.7: a conditional branch of a parallel whose locks the others
        #: leave no room for (branch scope -> the error): raised only if
        #: the branch is taken
        self.unlockable: Dict[int, str] = {}
        #: G5: inferred node -> the parallel it runs before (``par_infer``);
        #: no footprint of that parallel, or of a block in it, applies to it
        self.hoisted: Dict[int, int] = {}
        #: G5: the parallel an arrangement is being made before, if any
        self._hoisting: Optional[int] = None
        #: M9a8c: select branch scope -> its parallel's footprint epoch when chosen
        self.chosen: Dict[int, int] = {}
        #: cone id -> its last solution (B6e)
        self.witness: Dict[int, _Witness] = {}
        #: object slots written since the last solve (ST_FIELD and the
        #: other writers): a witness whose value there differs is dropped
        #: (``_flush``)
        self.dirty: List[int] = []
        #: bumped by whatever may bring a constraint into force or make a
        #: variable free again: entering a block, resetting a node that held
        #: something, untying (``_fast``)
        self.epoch = 0
        #: node -> its last slice and what the walk met (``_slice``)
        self.slices: Dict[int, tuple] = {}
        #: the constraints in force at the last solve (``explain``)
        self.last_enabled: Tuple[int, ...] = ()
        #: F8.6e: the slots of resource attributes that have a value: every
        #: solve of a cone reading one writes and holds it; entering a
        #: committing scope (a branch chosen) frees those no claim has fixed
        #: (``attr_claimed``), so a branch's own constraints may choose them
        self.attr_held: set = set()
        self.attr_claimed: set = set()

    # -- events --------------------------------------------------------------

    def _reset_node(self, node: int) -> None:
        """*node*'s handles become uninitialized: it and its subtree hold no
        values, none of their traversals has run, no branch was entered."""
        t = self.t
        for d in t.subtree[node]:
            self.committed[d] = False
            self.started[d] = False
            self.by_site[d] = None
            self.entered_by[d] = None
            self.pick_obj[d] = None
        for st in t.subtree_sites[node]:
            self.fired[st] = False
        for sc in t.subtree_scopes[node]:
            self.entered[sc] = False
        if self.flow_untied:
            self.flow_untied.difference_update(t.subtree[node])

    def enter_node(self, node: int, site: Optional[int]) -> None:
        """A traversal of *node* starts (through *site*; None: the root)."""
        if self.witness:
            # resetting what held values may free a variable (``_fast``)
            t = self.t
            if any(self.committed[d] or self.started[d] for d in t.subtree[node]) or \
                    any(self.fired[st] for st in t.subtree_sites[node]):
                self.epoch += 1
        self._reset_node(node)
        if node == 0:
            self.attr_held.clear()
            self.attr_claimed.clear()
        self.started[node] = True
        # A `with` on this traversal holds over the subtree from here on
        # (``_in_force``), also for a compound action never solved itself.
        self.entered_by[node] = site
        if site is not None:
            self.fired[site] = True
        if self.witness:
            # a non-rand value is pinned to its initial value until the node
            # starts, and to the object's after
            cid = self.t.cone_of.get(node)
            if cid is not None:
                self.dirty.extend(v.slot for _, v in self.t.mine(self.t.cones[cid], node)
                                  if not v.rand and v.live_from is None)
        if self.plan is not None:
            n = self.t.nodes[node]
            stim = (f"{self.stim}.{n.path}#{self.visits[node]}"
                    if node else self.stim)
            self.occ[node] = self.plan.start(site, n.path, stim, n.type_qname)

    def enter_scope(self, scope: int, seed=None) -> None:
        """Entry to an activity block: its traversed handles are reset. A
        ``parallel`` whose branches lock the same pools chooses each
        branch's footprint (B5e); *seed* is drawn for it only then (a
        callable returning one)."""
        t = self.t
        self.epoch += 1
        for st in t.scope_sites[scope]:
            self.fired[st] = False
            self._reset_node(t.sites[st][1])
        for sc in t.scope_nested[scope]:
            self.entered[sc] = False
        self.entered[scope] = True
        if scope in self.unlockable:
            raise ScopeUnsatError(self.unlockable[scope])
        if self.plan is not None:
            self._plan_scope(scope)
        self.clock += 1
        self.entered_at[scope] = self.clock
        if t.scopes[scope][0] and self.attr_held:
            self.attr_held &= self.attr_claimed
        if scope in t.par:
            self._footprints(scope, seed() if seed is not None else 0)

    def _plan_scope(self, scope: int) -> None:
        """An if branch taken, or one more iteration of a loop (M8b6b)."""
        t = self.t
        for sc in t.scope_nested[scope]:
            self.loop_rec.pop(sc, None)
        sc = t.tree.scopes[scope]
        occ = self.occ[sc.node]
        K = SC.ScopeKind
        if sc.kind in (K.IF_THEN, K.IF_ELSE):
            self.plan.control.append({"occ": occ, "kind": "if", "scope": scope,
                                      "value": sc.kind == K.IF_THEN})
        elif sc.kind in (K.LOOP_BODY, K.LOOP_BODY_CERTAIN):
            r = self.loop_rec.get(scope)
            if r is None or r["occ"] != occ:
                r = self.loop_rec[scope] = {"occ": occ, "kind": "repeat",
                                            "scope": scope, "value": 0}
                self.plan.control.append(r)
            r["value"] += 1

    # -- footprints (B5e) ------------------------------------------------------

    def _footprints(self, scope: int, seed: int) -> None:
        """Choose each branch's footprint: per pool the branches share, the
        instances its locks may take, disjoint from every other branch's
        (LRM 11.3.4 a: every lock in one branch is concurrent with every lock
        in another).

        Each branch's footprint holds what one traversal of it needs: a
        probe solves the cone of its first locking node as if it were being
        traversed, with the instances earlier branches reserved excluded --
        one iteration's projection, which is every iteration's, since a site
        in a loop is one node. The instances no probe took are then dealt
        out among the branches that use their pool, one first to each
        branch holding none of it, the rest at random (M9a7b: also
        to one whose only locker of it is an inferred producer, which is not
        probed: it runs only if picked, and a lock its branch cannot get
        keeps it from being picked). A branch whose probe finds nothing is
        probed first next time (bug 27: an earlier branch may have drawn the
        instance its constraints need); one that finds nothing when probed
        first locks more than is left: an error, not a wait
        (LRM 11.3.4, the resource rules for concurrent actions)."""
        import random
        t = self.t
        par = t.par[scope]
        rng = random.Random(seed)
        branch_of = {x: bi for bi, br in enumerate(par.branches) for x in br.lockers}
        # Bug 27: a branch probed early may take the instance a later one is
        # constrained to. Probe again with the branch that found nothing
        # first, the others in their order; the first order is the branches'
        # own, so a seed that succeeded there keeps its result.
        order = list(range(len(par.branches)))
        for br in par.branches:
            self.unlockable.pop(br.key, None)
        K = SC.ScopeKind
        tries = 2 * len(order) + 1
        attempt = -1
        while True:
            attempt += 1
            got = self._probe_branches(scope, order, branch_of,
                                       seed + attempt * len(order))
            if not isinstance(got[0], int):
                break
            bi, member = got
            if attempt + 1 == tries or order[0] == bi:
                n = t.nodes[member]
                pools = ", ".join(sorted("%s@%d" % (t.pools[p].name, t.pools[p].inst)
                                         for p in par.shared))
                msg = ("branch %d of a parallel cannot lock: %r (%s) has no "
                       "instance of %s left that the other branches do not lock "
                       "(LRM 11.3.4: concurrent claims are not serialized)"
                       % (bi, n.path or "<root>", n.type_qname, pools))
                key = par.branches[bi].key
                if (isinstance(key, int) and len(order) > 1 and t.tree.scopes[key].kind
                        in (K.IF_THEN, K.IF_ELSE)):
                    # P5.7: a branch under an `if` (a guarded copy of a
                    # replicate, say) may not run: probe the others without
                    # it, and fail only if it is taken
                    self.unlockable[key] = msg
                    order.remove(bi)
                    attempt -= 1
                    continue
                raise ScopeUnsatError(msg)
            order.remove(bi)
            order.insert(0, bi)
        fps, reserved = got
        for pid in sorted(par.shared):
            users = [i for i, br in enumerate(par.branches)
                     if pid in fps[i] or any(c.lock and pid in {q for _, q in c.pools}
                                             for x in br.lockers
                                             if self._optional_locker(x, scope)
                                             for c in t.claims[x])]
            if not users:
                continue
            free = ((1 << t.pools[pid].size) - 1) & ~reserved.get(pid, 0)
            # A user holding none of the pool gets one first: dealt to a
            # branch with one already, the instance its optional lockers
            # need would leave them none (an inferred producer the consumer
            # cannot do without, say)
            starved = [u for u in users if not fps[u].get(pid)]
            rng.shuffle(starved)
            for i in range(t.pools[pid].size):
                if free >> i & 1:
                    u = starved.pop() if starved else rng.choice(users)
                    fps[u][pid] = fps[u].get(pid, 0) | 1 << i
        self.footprint[scope] = (self.entered_at[scope], fps, reserved)

    def _probe_branches(self, scope: int, order: List[int], branch_of, seed: int):
        """Probe parallel *scope*'s branches in *order*: each branch's
        footprint and the instances reserved, or (branch, member) for the
        first probe that finds nothing."""
        t = self.t
        par = t.par[scope]
        reserved: Dict[int, int] = {}
        fps: List[Dict[int, int]] = [{} for _ in par.branches]
        done = set()
        for bi in order:
            br = par.branches[bi]
            mine = fps[bi]
            for member in br.probes:
                cid = t.cone_of[member]
                if all(self._optional_locker(x, scope) for x in br.lockers
                       if t.cone_of.get(x) == cid):
                    # M9a7b/M9a8c: run only if picked; reserves nothing. A
                    # consumer whose only lockers are its inferred producers
                    # is not probed either: inference is off in a probe, so
                    # its solve could fail where its traversal would not
                    continue
                vals = self._probe(member, bi, branch_of, fps, reserved, par.shared,
                                   seed + bi, done)
                if vals is None:
                    return bi, member
                cone = t.cones[t.cone_of[member]]
                for x in br.lockers:
                    if t.cone_of.get(x) != cone.id or self._optional_locker(x, scope):
                        # An optional locker's constraints are off in the
                        # probe, so its values say nothing: it locks from
                        # the instances dealt out
                        continue
                    inst = self._instance_of(x, vals)
                    for c in t.claims[x]:
                        pid = _pool_for(c.pools, inst)
                        if c.lock and pid in par.shared and c.iid_slot in vals:
                            bit = 1 << vals[c.iid_slot]
                            mine[pid] = mine.get(pid, 0) | bit
                            reserved[pid] = reserved.get(pid, 0) | bit
            done.add(bi)
        return fps, reserved

    def _optional_locker(self, x: int, scope: int) -> bool:
        """*x* may not run in a traversal of parallel *scope*: an inferred
        producer (M9a7b), or a node under a select inside the parallel
        (M9a8c: its branch may never be chosen). Not probed; it locks from
        the instances dealt out at random."""
        t = self.t
        if t.tree.nodes[x].inferred_for is not None:
            return True
        for st in t.node_sites[x]:
            for sc in t.site_chain[st]:
                if sc == scope:
                    break
                if t.tree.scopes[sc].kind == SC.ScopeKind.SELECT_BRANCH:
                    return True
        return False

    def _probe(self, member: int, bi: int, branch_of, fps, reserved, shared,
               seed, done=None) -> Optional[Dict[int, int]]:
        """Solve *member*'s cone as branch *bi*'s traversal of it would,
        committing nothing, and return the values by slot (None if there are
        none). A lock of a branch probed already (*fps*) takes an instance it
        reserved; any other lock, none that the probed branches reserved
        (*reserved*)."""
        t = self.t
        cone = t.cones[t.cone_of[member]]
        # The traversal the branch will make: the blocks on its way there
        # (a loop body, entered only when the loop runs) are as if entered.
        site = t.node_sites[member][0]
        saved = [(sc, self.entered[sc]) for sc in t.site_chain[site]]
        for sc, _ in saved:
            self.entered[sc] = True
        try:
            enabled = self._enabled(cone, member, site)
        finally:
            for sc, was in saved:
                self.entered[sc] = was
        pins = []
        for i, v in enumerate(cone.vars):
            if v.busy_pool is not None:
                if not self.committed[v.node]:
                    pid, j = v.busy_pool, branch_of.get(v.node)
                    if pid not in shared:
                        mask = 0
                    elif j is not None and j != bi and (j in done if done is not None else j < bi):
                        mask = ((1 << t.pools[pid].size) - 1) & ~fps[j].get(pid, 0)
                    else:
                        mask = reserved.get(pid, 0)
                    pins.append((i, v, _busy_word(v, mask | self._busy(pid, v.node, v.busy_lock))))
                continue
            pin = self._pin(v, member, None, probe=True)
            if pin is not None:
                pins.append((i, v, pin))
        # More locks of one pool than it has instances left: no solution, and
        # a pigeonhole the solver may take its whole budget to refute
        need: Dict[int, int] = {}
        for c in t.claims[member]:
            pids = {pid for _, pid in c.pools}
            if c.lock and len(pids) == 1 and pids <= set(shared):
                pid = next(iter(pids))
                need[pid] = need.get(pid, 0) + 1
        for pid, n in need.items():
            if n > t.pools[pid].size - bin(reserved.get(pid, 0)).count("1"):
                return None
        blob = t.blob(cone, enabled)
        vals = self._attempt(member, cone, blob, pins, seed & _MASK64, write=False)
        if vals is None and getattr(t.tree.nodes[member], "state_infer", None):
            # Inference is off in a probe, so a state input pinned to the
            # current object may fail where the traversal, which plans a
            # chain to a state that satisfies it, would not. The probe only
            # chooses locks: try again with the state input free.
            free = [p for p in pins if not (p[1].node == member and p[1].live_from is not None)]
            if len(free) < len(pins):
                vals = self._attempt(member, cone, blob, free, seed & _MASK64, write=False)
        return vals

    def _instance_of(self, node: int, vals: Dict[int, int]) -> int:
        """The component instance *node* runs in, given solved *vals* for
        the slots that choose one."""
        off, x = 0, node
        while x is not None:
            nd = self.t.nodes[x]
            if nd.comp_slot is not None:
                v = vals.get(nd.comp_slot)
                return (v if v is not None else self.obj.get_field(nd.comp_slot)) + off
            off += nd.comp_rel or 0
            x = nd.parent
        return off

    def _fp_mask(self, pid: int, node: int, site: Optional[int],
                 lock: bool = True) -> int:
        """The instances of pool *pid* outside the footprint of the branch
        *node* (reached through *site*) is in, for each parallel it is in.
        A share (*lock* False) is kept only from the instances other
        branches' probes reserved (M9a8c): one dealt out at random may never
        be locked (its locker optional), and a locker that finds it shared
        is not chosen (``select_blocked``)."""
        t = self.t
        if site is None:
            return 0
        mask = 0
        chain = t.site_chain[site]
        before = self.hoisted.get(node, self._hoisting)
        start = chain.index(before) + 1 if before in chain else 0
        for i, sc in enumerate(chain):
            if i < start:
                # G5: *node* runs before parallel *before*: no footprint
                # of it or of a block inside it holds yet
                continue
            fp = self.footprint.get(sc)
            if fp is None or fp[0] != self.entered_at[sc] or pid not in t.par[sc].shared:
                continue
            below = chain[i - 1] if i else ("site", t.site_home[site])
            bi = next((j for j, br in enumerate(t.par[sc].branches) if br.key == below), None)
            if bi is not None:
                full = (1 << t.pools[pid].size) - 1
                if not lock:
                    full &= fp[2].get(pid, 0) | self._chosen_fp(sc, bi, pid, fp[1])
                mask |= full & ~fp[1][bi].get(pid, 0)
        return mask

    def _on_its_way(self, x: int, sc: int) -> bool:
        """Locker *x* under a select in parallel *sc* is not yet solved and
        every select branch on its way down from *sc* is entered (chosen)."""
        t = self.t
        if self.committed[x] or t.tree.nodes[x].inferred_for is not None:
            return False
        for st in t.node_sites[x]:
            sel = []
            for s2 in t.site_chain[st]:
                if s2 == sc:
                    break
                if t.tree.scopes[s2].kind == SC.ScopeKind.SELECT_BRANCH:
                    sel.append(s2)
            if sel and all(self._chosen(s2, sc) for s2 in sel):
                return True
        return False

    def _chosen_fp(self, sc: int, bi: int, pid: int, fps) -> int:
        """M9a8c: the instances of pool *pid* dealt to the other branches of
        parallel *sc* whose optional locker of it is now on its way (its
        select branch chosen, its traversal not yet made)."""
        t = self.t
        mask = 0
        for j, br in enumerate(t.par[sc].branches):
            if j == bi or not fps[j].get(pid):
                continue
            if any(c.lock and pid in {q for _, q in c.pools}
                   and self._on_its_way(x, sc)
                   for x in br.lockers for c in t.claims[x]):
                mask |= fps[j][pid]
        return mask

    def exit_node(self, node: int, comp: Optional[int], completed: bool = True) -> None:
        """A traversal of *node* ends (*completed*: it ran to its end, rather
        than being cancelled). Its claims are released; a completed node's
        state outputs become their pools' current objects (12.5)."""
        t = self.t
        if self.plan is not None and self.occ[node] is not None:
            self.plan.end(self.occ[node], comp, completed)
        for pid, h in self.held_by.pop(node, ()):
            self.holds[pid].remove(h)
            key = (h[0], h[1], h[2], h[3])
            rel = self.released.setdefault(pid, {})
            if rel.get(key, -1) < h[4]:
                rel[key] = h[4]
        if completed and not faults.on("skip-buffer-wait"):
            # first: an object it outputs may carry its allocations on
            self.publish_buffers(node, comp)
        if completed and not faults.on("short-claim"):
            self._carry_bound(node)
            self._carry_states(node, comp)
        for sp, h in self.addr_held_by.pop(node, ()):
            if h[4]:
                continue                     # permanent: never released
            if id(h) in self.addr_refs:
                continue                     # carried on (bug 29)
            # (a claim an output carries that no object or bind took has no
            # consumer: it ends with its claimer, LRM Table 29)
            self._addr_release(sp, h, node)
        for _, pid, obj in self.node_objs.pop(node, ()):
            self._obj_done(pid, obj, node, completed)
        for _, sp, h in self.bound_allocs.pop(node, ()):
            self._addr_drop(sp, h, node)
        if self.state_live.pop(node, None) is not None and self.state_waiters:
            self.waking += self.state_waiters
            self.state_waiters = []
        if not completed:
            return
        if not faults.on("race-state"):
            self.publish_states(node, comp)

    # -- allocations carried by buffer objects (bug 29) ----------------------

    def _addr_release(self, sp: str, h: list, node: int) -> None:
        """Ledger entry *h* of space *sp* is released, its last holder
        *node* ending: later claims concurrent with *node* or its claimer
        still keep out of it (as :meth:`_apart`)."""
        self.addr_live[sp].remove(h)
        self.addr_history.append((sp, h[2], h[3], h[6], h[7]))
        rel = self.addr_released.setdefault(sp, {})
        key = (h[0], h[1], h[2], h[3])
        if rel.get(key, -1) < h[5]:
            rel[key] = h[5]
        if node != h[0]:
            key = (node, self.by_site[node], h[2], h[3])
            if rel.get(key, -1) < self.clock:
                rel[key] = self.clock

    def _addr_hold(self, sp: str, h: list) -> None:
        r = self.addr_refs.get(id(h))
        if r is None:
            self.addr_refs[id(h)] = [sp, h, 1]
        else:
            r[2] += 1

    def _addr_drop(self, sp: str, h: list, node: int) -> None:
        r = self.addr_refs[id(h)]
        r[2] -= 1
        if r[2] == 0:
            del self.addr_refs[id(h)]
            if any(x is h for x in self.addr_live.get(sp, ())) and not any(
                    x is h for _, x in self.addr_held_by.get(h[0], ())):
                self._addr_release(sp, h, node)

    def _input_allocs(self, node: int, ref: str) -> List[tuple]:
        """The allocations *node*'s buffer input *ref* carries to it."""
        out = [a for r, pid, obj in self.node_objs.get(node, ()) if r == ref
               for a in self.obj_allocs.get(id(obj), ())]
        out += [(sp, h) for r, sp, h in self.bound_allocs.get(node, ()) if r == ref]
        return out

    def _output_allocs(self, node: int, ref: str) -> List[tuple]:
        """The allocations *node*'s buffer output *ref* carries: its claims
        in it or whose handle is stored in it, and those of the inputs whose
        handles are (LRM 24.8.5)."""
        mine = {i for i, r in self.t.addr_carry[node] if r == ref}
        out = [(sp, h) for sp, h in self.addr_held_by.get(node, ())
               if h[8] in mine and not h[4]]
        for i, o in self.t.flow_carry[node]:
            if o == ref:
                out += [a for a in self._input_allocs(node, i) if a not in out]
        return out

    def _carry_bound(self, node: int) -> None:
        """*node* ends: each consumer ``bind`` ties to an output carrying
        allocations holds them until it ends."""
        for oref, inode, iref in self.t.carry_binds[node]:
            for sp, h in self._output_allocs(node, oref):
                self._addr_hold(sp, h)
                self.bound_allocs.setdefault(inode, []).append((iref, sp, h))

    def _carry_states(self, node: int, comp: Optional[int]) -> None:
        """*node* ends: each state object it outputs holds the allocations
        it carries while it is its pool's current object or `prev` of it;
        the write lets go of those of the object two writes back (P1.6b)."""
        for w in self.t.state_writes[node]:
            pid = _pool_for(w.pools, comp)
            allocs = self._output_allocs(node, w.ref)
            for sp, h in allocs:
                self._addr_hold(sp, h)
            kept = self.state_allocs.setdefault(pid, [])
            kept.append(allocs)
            if len(kept) > 2:
                for sp, h in kept.pop(0):
                    self._addr_drop(sp, h, node)

    def _obj_done(self, pid: int, obj: list, node: int, completed: bool) -> None:
        """A consumer (*node*) of carrying buffer object *obj* ends. Once
        one has completed and none is running, the object is retired: no
        later input picks it (its memory may be reused), and the allocations
        it carries are let go."""
        u = self.obj_users[id(obj)]
        u[0] -= 1
        if completed:
            u[1] += 1
        if u[0] or not u[1]:
            return
        by = self.outputs.get(pid, {})
        objs = by.get(obj[1], [])
        if obj[2] < len(objs) and objs[obj[2]] is obj:
            last = objs.pop()
            if last is not obj:
                objs[obj[2]] = last
                last[2] = obj[2]
            if not objs:
                del by[obj[1]]
        del self.obj_users[id(obj)]
        for sp, h in self.obj_allocs.pop(id(obj), ()):
            self._addr_drop(sp, h, node)

    def _state_refs(self, node: int, comp) -> List[tuple]:
        """*node*'s state references as ``(pool, writes)``: its state
        outputs (each pool a candidate when *comp* is not yet known) and
        the state pools its cone reads."""
        t = self.t
        refs = []
        for w in t.state_writes[node]:
            pids = [_pool_for(w.pools, comp)] if comp is not None or len(w.pools) == 1 \
                else [pid for _, pid in w.pools]
            refs += [(pid, True) for pid in pids]
        ci = t.cone_of.get(node)
        if ci is not None:
            state = self.__dict__.get("_state_slot")
            if state is None:
                state = self._state_slot = {s: p.id for p in t.pools
                                            if p.kind == "state" for s in p.slots}
            written = {pid for pid, _ in refs}
            for _, v in t.mine(t.cones[ci], node):
                pid = state.get(v.live_from)
                if pid is not None and pid not in written:
                    written.add(pid)
                    refs.append((pid, False))
        return refs

    def state_wait(self, node: int, comp, frame) -> bool:
        """M9a9d: *node* may not start yet: a traversal in progress outside
        its ancestors writes a state pool it references, or references a
        pool it writes (LRM 13.3.1). *frame* then waits for one to end."""
        if faults.on("race-state") or faults.on("skip-state-wait") or not self.state_live:
            return False
        refs = self._state_refs(node, comp)
        if not refs:
            return False
        anc = self.t.ancestors[node]
        for n, live in self.state_live.items():
            if n == node or n in anc:
                continue
            for pid, w in refs:
                if any(q == pid and (w or lw) for q, lw in live):
                    self.state_waiters.append(frame)
                    return True
        return False

    def state_enter(self, node: int, comp) -> None:
        """*node*'s traversal, just solved, holds its state pools until it
        ends."""
        refs = self._state_refs(node, comp)
        if refs:
            self.state_live[node] = refs

    def publish_states(self, node: int, comp: Optional[int]) -> None:
        """*node*'s state outputs become their pools' current objects (at
        its end; at its solve under fault ``race-state``)."""
        t = self.t
        plan = self.plan if self.occ[node] is not None else None
        for w in t.state_writes[node]:
            pid = _pool_for(w.pools, comp)
            dst = t.pools[pid].slots
            vals = [self.obj.get_field(src) for src in w.src]
            rec = plan.flow_out("state", self._pool_name(pid), self.occ[node],
                                self._ref_fields(node, w.ref)) if plan is not None else None
            if faults.on("stale-prev"):
                # one write behind: this write lands when the next one does
                held = self.__dict__.setdefault("_stale", {})
                prior = held.get(pid)
                held[pid] = (vals, rec)
                if prior is None:
                    continue
                vals, rec = prior
            for v, d in zip(vals, dst):
                self.obj.set_field(d, v)
                self.dirty.append(d)
            self.state_by[pid] = node
            if rec is not None:
                self.state_cur[pid] = rec

    def publish_buffers(self, node: int, comp: Optional[int]) -> None:
        """*node*'s buffer outputs join their pools' completed objects (at
        its end; at its solve under fault ``skip-buffer-wait``)."""
        t = self.t
        plan = self.plan if self.occ[node] is not None else None
        for w in t.buffer_writes[node]:
            pid = _pool_for(w.pools, comp)
            fresh = self.outputs.setdefault(pid, {}).setdefault(0, [])
            fresh.append([tuple(self.obj.get_field(s) for s in w.src), 0, len(fresh)])
            allocs = self._output_allocs(node, w.ref) if not faults.on("short-claim") else ()
            if allocs:
                # bug 29: the object carries them until its consumers end
                self.obj_allocs[id(fresh[-1])] = allocs
                self.obj_users[id(fresh[-1])] = [0, 0]
                for sp, h in allocs:
                    self._addr_hold(sp, h)
            if plan is not None:
                fresh[-1].append(plan.flow_out(
                    "buffer", self._pool_name(pid), self.occ[node],
                    self._ref_fields(node, w.ref)))

    def _pool_name(self, pid: int) -> str:
        return "%s@%d" % (self.t.pools[pid].name, self.t.pools[pid].inst)

    def _ref_fields(self, node: int, ref: str) -> dict:
        """The current values of *node*'s flow-object reference *ref*'s
        leaves, by leaf name (for the plan)."""
        pre = ref + "."
        return {name[len(pre):]: self.obj.get_field(s)
                for s, name in self.t.own_fields(node) if name.startswith(pre)}

    def _plan_flow_in(self, node: int) -> None:
        """Record *node*'s flow inputs in the plan as its solve commits: the
        state objects it reads and the bound buffer/stream objects it shares
        (picked buffers are recorded where they are picked)."""
        t, plan, occ = self.t, self.plan, self.occ[node]
        ci = t.cone_of.get(node)
        if ci is not None:
            state = self.__dict__.get("_state_slot")
            if state is None:
                state = self._state_slot = {s: p.id for p in t.pools
                                            if p.kind == "state" for s in p.slots}
            seen = set()
            for _, v in t.mine(t.cones[ci], node):
                pid = state.get(v.live_from)
                if pid is None or pid in seen:
                    continue
                seen.add(pid)
                if pid not in self.state_cur:
                    p = t.pools[pid]
                    self.state_cur[pid] = plan.flow_out(
                        "state", self._pool_name(pid), None,
                        {leaf: self.obj.get_field(s) for leaf, s in zip(p.leaves, p.slots)})
                plan.consume(self.state_cur[pid], occ)
        for i, (onode, oref, inode, iref, kind) in enumerate(
                getattr(t.tree, "flow_binds", ())):
            if node not in (onode, inode):
                continue
            fid = self.bind_open.get(i)
            out = node == onode
            if fid is None or (plan.flow[fid]["producer"] is not None) == out:
                fid = plan.flow_out(kind, None, None,
                                    self._ref_fields(node, oref if out else iref))
                self.bind_open[i] = fid
            else:
                del self.bind_open[i]
            if out:
                plan.flow[fid]["producer"] = occ
            else:
                plan.consume(fid, occ)

    def _busy(self, pid: int, node: int, lock: bool) -> int:
        """The instances of pool *pid* a claim of *node* may not take: those a
        conflicting claim holds now (other than its own ancestors'), and those
        a conflicting claim concurrent with it took (LRM 9.4, 11.3.4)."""
        if faults.on("ignore-lock"):
            return 0
        t = self.t
        site = self.by_site[node]
        mask = 0
        for hnode, hsite, iid, hlock, at in self.holds.get(pid, ()):
            if not (lock or hlock) or hnode == node:
                continue
            if hnode not in t.ancestors[node]:
                mask |= 1 << iid
            elif self._concurrent_since(site, hsite, at):
                mask |= 1 << iid
        for (hnode, hsite, iid, hlock), at in self.released.get(pid, {}).items():
            if (lock or hlock) and hnode != node and self._concurrent_since(site, hsite, at):
                mask |= 1 << iid
        if t.par:
            mask |= self._fp_mask(pid, node, site if site is not None
                                  else self._pending_site(node), lock)
        return mask

    def _concurrent_since(self, site, hsite, at: int) -> bool:
        """A claim made at *at* through *hsite* is concurrent with one
        through *site*: they are in different branches of a parallel entered
        no later than the claim was made."""
        if site is None or hsite is None:
            return False
        sc = self.t.concurrent(site, hsite)
        return sc is not None and at >= self.entered_at[sc]

    def _claim(self, node: int, comp: Optional[int]) -> None:
        """Record *node*'s claims, now that its solve chose them."""
        self.clock += 1
        for c in self.t.claims[node]:
            pid = _pool_for(c.pools, comp)
            iid = self.obj.get_field(c.iid_slot)
            h = [node, self.by_site[node], iid, c.lock, self.clock]
            self.holds.setdefault(pid, []).append(h)
            if self.plan is not None and self.occ[node] is not None:
                self.plan.claim(self._pool_name(pid), iid, self.occ[node], c.lock)
            self.held_by.setdefault(node, []).append((pid, h))
            # The instance's attributes, as this claim's solve chose them,
            # are fixed from now on
            self.attr_claimed.update(self.t.attr_slots.get((pid, iid), ()))

    def _addr_claim(self, node: int, stim: str = "") -> None:
        """Record *node*'s address claims in the ledger, now that its solve
        placed them (F7.3d), with *stim*, the stimulus id of the action
        that owns them (F7.7a)."""
        self.clock += 1
        g = self.obj.get_field
        claims = self.t.addr_claims[node]
        # transparent claims first: the solve placed them; then contiguous
        # ones, first-fit around everything live (F7.3e)
        order = [i for i, c in enumerate(claims) if c[1] is not None]
        contig = {i: (al, tr, ad) for i, al, tr, ad in self.t.addr_contig[node]}
        for i in order + [i for i, c in enumerate(claims) if c[1] is None]:
            sp, a, sz, perm = claims[i]
            if a is None:
                al, tr, ad = contig.get(i, (None, (), None))
                addr = self._addr_place(node, sp, g(sz),
                                        g(al) if al is not None else 1,
                                        {k: g(s) for k, s in tr})
                if ad is not None:
                    # where make_handle_from_claim finds it (F7.4b)
                    self.obj.set_field(ad, addr)
                    self.dirty.append(ad)
            else:
                addr = g(a)
            h = [node, self.by_site[node], addr, g(sz),
                 bool(g(perm)) if perm is not None else False, self.clock,
                 stim, self.t.nodes[node].type_qname, i]
            self.addr_live.setdefault(sp, []).append(h)
            self.addr_held_by.setdefault(node, []).append((sp, h))

    def owners(self, addr: int, size: int = 1) -> List[dict]:
        """F7.7a: the address claims whose region overlaps ``[addr,
        addr+size)``: those live now (``live``), then released ones, newest
        first. Each ``{stim, type, space, addr, size, live}``."""
        out = []
        for sp, hs in self.addr_live.items():
            for h in hs:
                if h[2] < addr + size and addr < h[2] + h[3]:
                    out.append({"stim": h[6], "type": h[7], "space": sp,
                                "addr": h[2], "size": h[3], "live": True})
        for sp, a, sz, stim, ty in reversed(self.addr_history):
            if a < addr + size and addr < a + sz:
                out.append({"stim": stim, "type": ty, "space": sp,
                            "addr": a, "size": sz, "live": False})
        return out

    def _addr_busy(self, node: int, sp: str) -> List[tuple]:
        """The intervals ``[lo, hi)`` of space *sp* a claim of *node* must
        avoid (as :meth:`_apart`)."""
        site = self.by_site[node]
        out = [(h[2], h[2] + h[3]) for h in self.addr_live.get(sp, ())]
        for (hnode, hsite, addr, size), at in self.addr_released.get(sp, {}).items():
            if hnode != node and self._concurrent_since(site, hsite, at):
                out.append((addr, addr + size))
        return sorted(out)

    def _addr_place(self, node: int, sp: str, size: int, align: int,
                    trait: dict) -> int:
        """First fit of a contiguous claim of *size* bytes, aligned to
        *align*, in an allocatable region of space *sp* whose trait it
        matches, around the ledger's intervals (F7.3e; design
        address-space-bc-design.md section 7). A run error if none fits."""
        align = max(int(align), 1)
        busy = self._addr_busy(node, sp)

        def up(x):
            return -(-x // align) * align
        for lo, rsize, rtrait in self.t.addr_regions.get(sp, ()):
            if any(trait.get(k) != v for k, v in rtrait.items()):
                continue
            cand = up(lo)
            for b0, b1 in busy:
                if b0 < cand + size and cand < b1:
                    cand = up(b1)
            if cand + size <= lo + rsize:
                return cand
        n = self.t.nodes[node]
        raise VMError(
            "contiguous address claim of %d bytes (alignment %d) in traversal "
            "%r (%s): no room in address space %r; live claims there: %s"
            % (size, align, n.path or "<root>", n.type_qname, sp,
               ", ".join("[0x%x, 0x%x)" % b for b in busy) or "none"))

    def _apart(self, node: int) -> list:
        """For each address claim of *node*, the ledger's intervals it must
        avoid, as ``(addr slot, size slot, lo, hi)``: those live now (a
        permanent one, an ancestor's, another branch's), and released ones
        made through a branch concurrent with *node*'s (as :meth:`_busy`)."""
        out = []
        site = self.by_site[node]
        for sp, a, sz, _ in self.t.addr_claims[node]:
            if a is None:
                continue                     # contiguous: placed after
            for h in self.addr_live.get(sp, ()):
                out.append((a, sz, h[2], h[2] + h[3]))
            for (hnode, hsite, addr, size), at in self.addr_released.get(sp, {}).items():
                if hnode != node and self._concurrent_since(site, hsite, at):
                    out.append((a, sz, addr, addr + size))
        return out

    def commit(self, node: int, site: Optional[int]) -> None:
        if self.witness:
            cid = self.t.cone_of.get(node)
            w = self.witness.get(cid)
            if w is not None and node not in w.taken:
                del self.witness[cid]          # its values are not the witness's
        self.committed[node] = True
        self.flow_untied.discard(node)
        self.by_site[node] = site
        if self.plan is not None and self.occ[node] is not None:
            self.plan.occurrences[self.occ[node]]["fields"] = {
                name: self.obj.get_field(s) for s, name in self.t.own_fields(node)}
            self._plan_flow_in(node)

    # -- liveness ------------------------------------------------------------

    def scope_live(self, scope: Optional[int]) -> bool:
        while scope is not None:
            commits_on_entry, parent = self.t.scopes[scope]
            if commits_on_entry and not self.entered[scope]:
                return False
            scope = parent
        return True

    def _pending_site(self, node: int) -> Optional[int]:
        for st in self.t.node_sites[node]:
            if not self.fired[st] and self.scope_live(self.t.sites[st][2]):
                return st
        return None

    def node_live(self, node: int) -> bool:
        return (node == 0 or self.committed[node] or self.started[node]
                or self._pending_site(node) is not None)

    def _enabled(self, cone: _Cone, cur: int, cur_site) -> Tuple[int, ...]:
        """The constraints of *cone* in force when *cur* is solved at
        *cur_site*: ``_in_force`` of each, asking each node's liveness once."""
        live: Dict[int, bool] = {}
        on, untied = self.infer_on, self.infer_untied
        lookahead = self.t.tree.lookahead and not faults.on("no-lookahead")
        out = []
        # ``_gate_on``, inline: this runs per constraint per solve
        for i, c, is_infer, infs, own in self.t.gates(cone):
            if is_infer and c.owner in untied:
                continue
            if infs and not infs <= on:
                continue
            if own and lookahead:
                x = live.get(c.owner)
                if x is None:
                    x = live[c.owner] = self.node_live(c.owner)
                if x:
                    out.append(i)
            elif self._in_force(c, cur, cur_site, live):
                out.append(i)
        return tuple(out)

    def _gate_on(self, g, cur: int, cur_site, live: Dict[int, bool],
                 lookahead: bool) -> bool:
        """Whether the constraint of gate *g* (``ActivationTable.gates``) is
        in force when *cur* is solved at *cur_site*. *live*: node liveness
        already asked during this solve."""
        _, c, is_infer, infs, own = g
        if is_infer and c.owner in self.infer_untied:
            return False                       # a planned step (state_chain.py)
        if infs and not infs <= self.infer_on:
            return False                       # an inferred node not run (M9a3)
        if own and lookahead:
            # a constraint of one node's type: in force while it is live
            x = live.get(c.owner)
            if x is None:
                x = live[c.owner] = self.node_live(c.owner)
            return x
        return self._in_force(c, cur, cur_site, live)

    def _in_force(self, c: SC.ScScopeConstraint, cur: int, cur_site,
                  live: Dict[int, bool]) -> bool:
        """The rest of ``_enabled``'s test of *c*, past inference. *live*:
        node liveness already asked during this solve."""
        for n in c.nodes:
            x = live.get(n)
            if x is None:
                x = live[n] = self.node_live(n)
            if not x:
                return False                   # vacuously satisfied (13.4.8)
        if (not self.t.tree.lookahead or faults.on("no-lookahead")) and not all(
                n == cur or self.committed[n] for n in c.nodes):
            return False                       # calibration: no lookahead
        K = SC.ScopeConstraintKind
        if c.kind in (K.TYPE, K.COMP):
            x = live.get(c.owner)
            if x is None:
                x = live[c.owner] = self.node_live(c.owner)
            return x
        if c.kind == K.ACTIVITY:
            return self.scope_live(c.scope)
        if c.kind == K.INFER:
            return True                        # its node runs (checked above)
        if c.kind == K.IF_BLOCKED:
            return self._if_blocked(c)
        if c.kind == K.FLOW:
            # a flow tie: until its reader is solved, which reads the object
            # itself (and may infer a producer of its own)
            r = c.owner
            return r != cur and not self.committed[r] and r not in self.flow_untied
        # WITH: at its traversal, before it (lookahead), and after it while
        # the values it chose stand.
        _, target, scope = self.t.sites[c.site]
        if not self.scope_live(scope):
            return False
        if c.site == cur_site:
            return True
        if self.committed[target] or self.started[target]:
            via = self.by_site[target]
            if via is None:
                via = self.entered_by[target]
            return via == c.site and target != cur
        return self._pending_site(target) == c.site

    # -- the solve -------------------------------------------------------------

    def refuse_problems(self) -> None:
        """Raise if no schedule of this entry can run (lowering's
        FlowChecks, M8a6; a stream reference of the root, 4p)."""
        probs = getattr(self.t.tree, "flow_problems", None)
        if probs:
            from zuspec.ir.core.xf.validate import UnsupportedConstructError
            raise ScopeUnsatError(str(UnsupportedConstructError(
                probs[0].message, loc=probs[0].loc)))

    def solve(self, node: int, site: Optional[int], seed: int, frame=None) -> Optional[int]:
        """Choose *node*'s values in its cone, with lookahead, and commit them.
        *frame* is the node's: a loop index a ``with`` reads is read from the
        frame running the loop, above it. Returns an inferred node to run
        before *node* is solved again (M9a3), nothing committed; else None."""
        t = self.t
        self.refuse_problems()
        cone = t.cones[t.cone_of[node]]
        self.by_site[node] = site
        self.if_memo.clear()
        self.solve_comp = getattr(frame, "comp", None)
        planned = self.chains.pins_for(node) if self.plan_out else None
        chained = planned
        shaped = (self.shape_inf.pins_for(node, cone)
                  if node in self.shape_inf.pins else None)
        if shaped is not None:
            planned = (planned or []) + shaped
        if node in self.shape_inf.partner_of:
            # G4c: its stream partners start with it, once it is solved
            self.partners[node] = self.shape_inf.partner_of.pop(node)
        picks = t.nodes_picks[node]
        if self.dirty:
            self._flush()
        if (shaped is None and not picks and not self.bounds and not t.addr_claims[node]
                and t.sliceable(cone)
                and node not in self.shape_inf.streams
                and ((not planned and self._fast(node, site, cone, frame))
                     or self._solve_slice(node, site, cone, seed, frame, planned))):
            self._solved(node, site, frame)
            return None
        # The whole cone: a node the slice does not serve, or whose slice has
        # no solution (nor has the cone, then: the error and inference below
        # work on it)
        enabled = self._enabled(cone, node, site)
        self.last_enabled = enabled
        pins = []
        for i, v in t.pinnable(cone, node):
            pin = self._pin(v, node, frame)
            if pin is not None:
                pins.append((i, v, pin))
        if planned:
            fixed = {i for i, _ in planned}
            pins = [x for x in pins if x[0] not in fixed]
            pins += [(i, cone.vars[i], val) for i, val in planned]
        # Address claims still live elsewhere (F7.3d): kept apart by an added
        # blob, which also rules out reusing the last solution
        apart = self._apart(node) if t.addr_claims[node] else ()
        blob = t.blob(cone, enabled)
        if apart:
            blob = blob + (t.apart_blob(cone, apart),)
        if node in self.shape_inf.streams:
            # G4c: a stream nothing in the activity partners, partnered
            # through shapes: the partner's producers run first, then this
            # node solves with its stream's leaves pinned and starts it
            field = self.shape_inf.streams[node][0]
            if self._in_atomic(node, site):
                raise ScopeUnsatError(
                    "stream of traversal %r (%s) has no partner in its atomic "
                    "block, and none is inferred inside one (11.3.7)" % (
                        t.nodes[node].path or "<root>", t.nodes[node].type_qname))
            got = self.shape_inf.stream_step(node, site, seed, frame, cone, pins)
            if isinstance(got, int):
                return got
            if got is None:
                raise ScopeUnsatError(
                    "stream %r of traversal %r (%s) has no partner in the activity, "
                    "and %s" % (field, t.nodes[node].path or "<root>",
                                t.nodes[node].type_qname, self.shape_inf.why(node)))
            vals, self.partners[node] = got
            pins = [x for x in pins if x[1].slot not in vals or x[1].node != node]
            pins += [(i, v, vals[v.slot]) for i, v in enumerate(cone.vars)
                     if v.node == node and v.slot in vals]
        if not picks and not apart and t.reuse and \
                self._reuse(node, cone, enabled, pins):
            pass
        elif not picks:
            if not self._attempt(node, cone, blob, pins, seed, enabled=enabled):
                if self._untie(cone, enabled):
                    return self.solve(node, site, seed, frame)
                si = [x for _, by in getattr(t.tree.nodes[node], "state_infer", ()) for x in by]
                p = None
                if si and planned is None:
                    p = self.chains.next_writer(node, site, si, seed, frame, cone, pins,
                                                enabled)
                    if p is FALLBACK_CHAIN:
                        p = self._infer_next(node, site, si, seed, frame, cone, pins)
                if p is not None:
                    return p                 # a state writer first (M9a5)
                self._unsat(node, cone, enabled, pins)
        else:
            # A buffer input no bind connects: one of its pool's completed
            # objects, tried in a seeded order (D-B5); the first the cone
            # accepts is picked.
            pk = picks[0]
            if self.shape_inf.pending(node):
                # G4b: the rest of its arrangement runs first
                if not self._in_atomic(node, site):
                    return self.shape_inf.next(node, site, seed, frame, cone, pins)
                self.shape_inf.drop(node)
            var_of = {v.slot: i for i, v in enumerate(cone.vars) if v.node == node}
            tried = 0
            same = {self.pick_obj[x] for x in self._same_obj(node)} - {None}
            for combo in self._combos(picks, seed, same):
                tried += 1
                if not all(self._leaf_ok(cone, blob, var_of[s], val)
                           for q, _, obj in combo
                           for s, val in zip(q.slots, obj[0]) if s in var_of):
                    continue
                extra = []
                for q, pid, obj in combo:
                    extra.append((var_of[q.sel_slot], cone.vars[var_of[q.sel_slot]], pid))
                    extra += [(var_of[s], cone.vars[var_of[s]], val)
                              for s, val in zip(q.slots, obj[0]) if s in var_of]
                # 4c2: the cone's last solution, if it chose this object's
                # values (a compound's child its chain fed), else a solve
                if (not apart and t.reuse
                        and self._reuse(node, cone, enabled, pins + extra)) \
                        or self._attempt(node, cone, blob, pins + extra, seed,
                                         enabled=enabled):
                    consumed = set()
                    for q, pid, obj in combo:
                        # every leaf is the object's, also those no constraint
                        # reads (a handle its producer's exec set; bug 29)
                        for s, val in zip(q.slots, obj[0]):
                            self.obj.set_field(s, val)
                            self.dirty.append(s)
                        self._picked(pid, obj)
                        if id(obj) in self.obj_users:
                            # bug 29: it holds the object's allocations while it runs
                            self.obj_users[id(obj)][0] += 1
                            self.node_objs.setdefault(node, []).append((q.ref, pid, obj))
                        if len(obj) > 3 and self.occ[node] is not None \
                                and id(obj) not in consumed:
                            self.plan.consume(obj[3], self.occ[node])
                        consumed.add(id(obj))
                    self.pick_obj[node] = id(combo[0][2])
                    break
            else:
                if self._untie(cone, enabled):
                    return self.solve(node, site, seed, frame)
                # 3a: a state guard on the same action is met first, by an
                # inferred state writer, as when it has no buffer input (M9a5);
                # also for a node an arrangement placed (its pins are kept)
                si = [x for _, by in getattr(t.tree.nodes[node], "state_infer", ()) for x in by]
                if si and chained is None and not self._in_atomic(node, site):
                    p = self.chains.next_writer(node, site, si, seed, frame, cone, pins,
                                                enabled)
                    if p is FALLBACK_CHAIN:
                        p = self._infer_next(node, site, si, seed, frame, cone, pins)
                    if p is not None:
                        return p
                # 4k2b2a: of several inputs, the first with nothing to pick
                # (else the first an action can be inferred for) is blamed
                pk = next((q for q in picks
                           if next(self._candidates(q, seed), None) is None), None)
                if pk is None:
                    # 4k2b2b: fewer objects than inputs: the first input
                    # without one of its own is fed next
                    objs = {id(o) for q in picks for _, o in self._candidates(q, seed)}
                    pk = picks[min(len(objs), len(picks) - 1)]
                    if not pk.infer_nodes:
                        pk = next((q for q in picks if q.infer_nodes), pk)
                p = None if same else self._infer_next(node, site, pk.infer_nodes, seed,
                                                       frame, cone, pins, pk=pk)
                if p is not None:
                    return p
                n = t.nodes[node]
                pools = ", ".join(sorted({"%s@%d" % (t.pools[p].name, t.pools[p].inst)
                                          for _, p in pk.pools}))
                shaped = self.shape_inf.why(node)
                msg = (
                    "no object output to %s so far satisfies buffer input %r of "
                    "traversal %r (%s) (%d tried), and %s" % (
                        pools, pk.ref, n.path or "<root>", n.type_qname, tried,
                        "no action is inferred inside an atomic block (11.3.7)"
                        if self._in_atomic(node, site)
                        else shaped if shaped is not None
                        else "no action can be inferred to produce one"))
                if tried:
                    msg += self._pick_cut_hint(node, pk)
                # 7: its state guard, which no chain of writers met (3a above)
                why = self.chains.why(node) if si else ""
                if why:
                    msg += "; nor is its state input met: " + why
                e = ScopeUnsatError(msg)
                e.core = []
                raise e
        self._solved(node, site, frame)

    def _untie(self, cone, enabled) -> bool:
        """A solve with flow ties in force had no solution: drop them until
        their readers are solved, and say whether there were any. The
        solve is then made again as it was before the ties (pssc
        cut-points step 6): the producer chooses without lookahead to that
        reader, which may then infer a producer of its own."""
        K = SC.ScopeConstraintKind
        readers = {cone.constraints[i].owner for i in enabled
                   if cone.constraints[i].kind == K.FLOW}
        if not readers:
            return False
        self.flow_untied |= readers
        self.epoch += 1
        return True

    def _solved(self, node: int, site: Optional[int], frame) -> None:
        """What follows *node*'s values being chosen: it is committed, and
        what its solve chose takes effect (initial states, claims)."""
        t = self.t
        for q in self.infer_tried.pop(node, ()):
            self.infer_on.discard(q)
        self.chains.done(node)
        self.shape_inf.done(node)
        self.commit(node, site)
        if node == 0:
            # The root's solve chose each state pool's initial object.
            for p in t.pools:
                for src, dst in zip(p.init_slots, p.slots):
                    self.obj.set_field(dst, self.obj.get_field(src))
                    self.dirty.append(dst)
        if t.claims[node]:
            comp = (self.obj.get_field(t.nodes[node].comp_slot)
                    if t.nodes[node].comp_slot is not None
                    else (frame.comp if frame is not None else 0))
            self._claim(node, comp)
        if t.addr_claims[node]:
            self._addr_claim(node, getattr(frame, "stim", "") or "")

    def explain(self, node: int, seed: int) -> dict:
        """The ``solve`` debug event's detail for *node*'s last solve
        (F3.10): its rand values, and the softs in force the solution
        breaks (dropped), by source line."""
        from .unsat_core import dropped_softs, soft_detail
        t = self.t
        n = t.nodes[node]
        cone = t.cones[t.cone_of[node]]
        enabled = self.last_enabled
        w = self.witness.get(cone.id)
        softs = [i for i in enabled
                 if isinstance(cone.constraints[i].constraint, C.ConstraintSoft)]
        dropped = []
        if softs and w is not None:
            part = type(w.values) is dict
            vals = {i: _domain_value(w.values[i], v) for i, v in enumerate(cone.vars)
                    if not part or i in w.values}
            src = t._problem(cone, tuple(softs))
            gone = {id(c) for c in dropped_softs(src, vals)}
            dropped = [soft_detail(c, t.con_text(cone, i))
                       for i, c in zip(softs, src.constraints) if id(c) in gone]
        return {"site": n.path or "<root>", "node": node, "type": n.type_qname,
                "seed": seed & _MASK64,
                "values": {v.name: _domain_value(self.obj.get_field(v.slot), v)
                           for v in cone.vars if v.node == node and v.rand},
                "softs": len(softs), "dropped": dropped}

    def _pin(self, v, node: int, frame, probe: bool = False) -> Optional[int]:
        """The value cone variable *v* is pinned to when *node* is solved,
        or None if it is free. (*probe*: a footprint probe of *node*, which
        has no frame yet and commits nothing.)"""
        t = self.t
        if v.node == node and v.live_from is not None:
            # A state input: its pool's current object (12.5).
            return self.obj.get_field(v.live_from)
        if v.busy_pool is not None:
            if v.node == node:
                return _busy_word(v, self._busy(v.busy_pool, node, v.busy_lock))
            if not self.committed[v.node] and t.par:
                # Not solved yet: what a footprint keeps from it already
                # holds (B5e), so the lookahead sees it.
                return _busy_word(v, self._fp_mask(
                    v.busy_pool, v.node, self.by_site[v.node] or self._pending_site(v.node),
                    v.busy_lock))
            return None                      # free before; nothing after
        if v.live_from is not None and not self.committed[v.node]:
            return None                      # not read yet: free (lookahead)
        if v.attr_pool is not None:
            # Held from the last solve that chose it, until a branch frees
            # it; fixed once a claim takes the instance (F8.6e)
            return self.obj.get_field(v.slot) if v.slot in self.attr_held else None
        if v.comp_read is not None:
            # A component attribute: fixed once the tree is constructed.
            return self.cobj.get_field(v.comp_read)
        if v.loop_local is not None and v.node == node:
            # A loop's index, at the traversal it constrains: the counter's
            # value in this iteration. (Before, it is free; after, committed
            # with the node's values.)
            return None if probe else _loop_counter(frame, v)
        if v.node == node and v.rand:
            return None
        if self.started[v.node] or self.committed[v.node]:
            if v.rand and not self.committed[v.node]:
                return None                  # started, not yet solved: free
            return self.obj.get_field(v.slot)
        if not v.rand:
            if v.slot in getattr(t, "uid_slots", ()):
                return self.obj.get_field(v.slot)    # fixed at activation
            return t.init_values.get(v.slot, 0)
        return None

    def _slice(self, node: int, site, cone, frame, planned):
        """The slice of *cone* a solve of *node* needs (K1): *node*'s
        variables, then every constraint in force that reads a variable in
        the slice, and its variables, through FREE variables only. A pinned
        variable (a committed value, a non-rand one, the current state) is
        an input there and no path past it: what lies beyond it cannot
        change what *node* may take. A node the slice reaches brings its
        other variables too, so that the solution (the witness) can serve
        its own solve later (``_reuse``); their pinned ones lead no
        further. Returns ``(constraints, variables,
        pins, free)``: cone indices, ascending, and the pins as ``solve``
        makes them. Each pin and each constraint's being in force is asked
        only for what the slice reaches, so a solve costs its slice, not
        its cone."""
        t = self.t
        gates = t.gates(cone)
        never = t.own_free(cone, node)
        fixed = dict(planned) if planned else {}
        cv = cone.vars
        live: Dict[int, bool] = {}
        lookahead = t.tree.lookahead and not faults.on("no-lookahead")
        on = self._gate_on
        # The walk depends only on whether each constraint it met was in
        # force and each variable it met was pinned. If they still are, it
        # is the node's last slice, with the pins' values read again.
        memo = self.slices.get(node)
        if memo is not None and memo[0] == (site, cone.id):
            _, met_c, met_v, out = memo
            for i, was in met_c:
                if on(gates[i], node, site, live, lookahead) != was:
                    break
            else:
                pins = []
                for k, was in met_v:
                    if k in fixed:
                        val = fixed[k]
                    elif k in never:
                        val = None
                    else:
                        val = self._pin(cv[k], node, frame)
                    if (val is not None) != was:
                        break
                    if val is not None:
                        pins.append((k, cv[k], val))
                else:
                    return out[0], out[1], pins, out[2]
            live.clear()
        by_var, no_var = t.var_cons(cone)
        con_vars = t.con_vars(cone)
        pinned: Dict[int, int] = {}
        free = set()
        seen = set()
        cons = []

        def reach(k) -> bool:
            # classify variable k on first sight; True if it is free
            if k in fixed:
                pinned[k] = fixed[k]
                return False
            if k not in never:
                val = self._pin(cv[k], node, frame)
                if val is not None:
                    pinned[k] = val
                    return False
            free.add(k)
            return True

        todo = []
        for k, _ in t.mine(cone, node):
            reach(k)
            todo.append(k)             # its own: past a pin of its own too
        took = {node}
        for i in no_var:
            if on(gates[i], node, site, live, lookahead):
                cons.append(i)
            seen.add(i)
        while todo:
            k = todo.pop()
            for i in by_var[k]:
                if i in seen:
                    continue
                seen.add(i)
                if not on(gates[i], node, site, live, lookahead):
                    continue
                cons.append(i)
                for k2 in con_vars[i]:
                    if k2 not in free and k2 not in pinned and reach(k2):
                        todo.append(k2)
                        m = cv[k2].node
                        if m not in took:
                            took.add(m)
                            for k3, _ in t.mine(cone, m):
                                if k3 not in free and k3 not in pinned and reach(k3):
                                    todo.append(k3)
        cons.sort()
        vs = tuple(sorted(free.union(pinned)))
        cons = tuple(cons)
        free = frozenset(free)
        if len(seen) + len(vs) <= MEMO_SLICE:
            in_cons = set(cons)
            self.slices[node] = ((site, cone.id), [(i, i in in_cons) for i in seen],
                                 [(k, k in pinned) for k in vs], (cons, vs, free))
        else:
            self.slices.pop(node, None)
        return cons, vs, [(k, cv[k], pinned[k]) for k in vs if k in pinned], free

    def _solve_slice(self, node: int, site, cone, seed: int, frame, planned) -> bool:
        """Choose *node*'s values in its slice (``_slice``), from the cone's
        witness if that serves, else by a solve of the slice alone. False
        if the slice has no solution: the cone has none either."""
        from dv_solve.ctx import SOLVE_OK, SOLVE_TIMEOUT, CompileUnsatError
        t = self.t
        cons, vs, pins, free = self._slice(node, site, cone, frame, planned)
        self.last_enabled = cons
        if t.reuse and self._reuse(node, cone, cons, pins):
            return True
        blob = t.slice_blob(cone, cons, vs)
        at = {k: j for j, k in enumerate(vs)}
        try:
            with self.cache.session((blob,)) as ctx:
                for k, v, val in pins:
                    if not ctx.pin(at[k], _domain_value(val, v)):
                        return False
                rc = self.cache.solve(ctx, seed & _MASK64)
                if rc == SOLVE_TIMEOUT:
                    n = t.nodes[node]
                    raise SolveBudgetError(
                        "choosing values for traversal %r (%s): %s"
                        % (n.path or "<root>", n.type_qname,
                           self.cache.budget_message()))
                if rc != SOLVE_OK:
                    return False
                vals = dict(zip(vs, t.slice_values(ctx, len(vs))))
        except CompileUnsatError:
            return False
        self._keep_attrs(cone, vals)
        self._write_back(cone, node, vals)
        self.witness[cone.id] = _Witness(frozenset(cons), vals, frozenset(free), {node},
                                         self.epoch, self._env())
        return True

    def _env(self) -> tuple:
        """What else decides which constraints are in force: the inferred
        nodes running, the planned steps, the untied flow ties."""
        return (frozenset(self.infer_on), frozenset(self.infer_untied),
                frozenset(self.flow_untied))

    def _flush(self) -> None:
        """Drop each witness that holds, at a slot written since the last
        solve, another value than the object now does."""
        if self.witness:
            sv, get, wit = self.t.slot_vars(), self.obj.get_field, self.witness
            committed, started = self.committed, self.started
            for s in set(self.dirty):
                for cid, i, v in sv.get(s, ()):
                    w = wit.get(cid)
                    if w is None:
                        continue
                    # only where ``_pin`` reads the slot: a committed value,
                    # or a started node's non-rand one (not a state input
                    # before its node commits, which reads its pool)
                    if not (committed[v.node] or (started[v.node] and not v.rand
                                                  and v.live_from is None)):
                        continue
                    x = w.values.get(i) if type(w.values) is dict else w.values[i]
                    if x is not None and (x - _domain_value(get(s), v)) & _MASK64:
                        del wit[cid]
        self.dirty.clear()

    def _fast(self, node: int, site, cone, frame) -> bool:
        """Take *node*'s values from its cone's witness without the slice
        walk (step 6c), when ``_solve_slice`` would surely take them too.

        It would when, since the witness's solve, no constraint has come
        into force and no variable has become free again (the epoch and
        ``_env`` stand), and every value it pinned or chose that is pinned
        now still holds (``_flush``; a node committed otherwise dropped
        it). The in-force constraints and free variables are then subsets
        of the witness's, so *node*'s slice is a part of the witness's,
        pinned to the witness's values. What is left to ask is *node*'s own
        variables -- its state input, a loop index -- and what is pinned
        outside the object."""
        t = self.t
        w = self.witness.get(cone.id)
        if (w is None or w.epoch != self.epoch or node in w.taken or not t.fast
                or not t.fast_ok(cone) or not t.reuse
                or not t.tree.lookahead or faults.on("no-lookahead")
                or w.env != self._env()):
            return False
        vals = w.values
        part = type(vals) is dict
        never = t.own_free(cone, node)
        for i, v in t.mine(cone, node):
            val = None if i in never else self._pin(v, node, frame)
            if val is None:
                if i not in w.free:
                    return False             # pinned there: not chosen for it
            else:
                x = vals.get(i) if part else vals[i]
                if x is None or (x - _domain_value(val, v)) & _MASK64:
                    return False
        for i, v in t.recheck(cone):
            x = vals.get(i) if part else vals[i]
            if x is None or v.node == node:
                continue
            val = self._pin(v, node, frame)
            if val is not None and (x - _domain_value(val, v)) & _MASK64:
                return False
        if t.check_fast:
            self._check_fast(node, site, cone, frame, w)
        self._write_back(cone, node, vals)
        w.taken.add(node)
        self.cache.reused += 1
        if w.order is None:
            w.order = tuple(sorted(w.enabled))
        self.last_enabled = w.order
        return True

    def _check_fast(self, node, site, cone, frame, w) -> None:
        """Test only (``check_fast``): the slice walk agrees that *w*
        serves *node*."""
        cons, vs, pins, free = self._slice(node, site, cone, frame, None)
        vals = w.values
        part = type(vals) is dict
        bad = None
        if not w.enabled.issuperset(cons):
            bad = "constraints %s not in the witness's" % sorted(set(cons) - w.enabled)
        for i, v, val in pins:
            x = vals.get(i) if part else vals[i]
            if x is None or (x - _domain_value(val, v)) & _MASK64:
                bad = bad or "variable %s pinned to %d, witness %r" % (v.name, val, x)
        for i, _ in self.t.mine(cone, node):
            if i not in {k for k, _, _ in pins} and i not in w.free:
                bad = bad or "own variable %d not chosen by the witness" % i
        if bad:
            raise AssertionError("fast reuse of traversal %r: %s"
                                 % (self.t.nodes[node].path, bad))

    def _keep_attrs(self, cone, vals) -> None:
        """Write and hold the values a solve chose for the resource
        attributes of *cone* that no value holds yet (F8.6e). *vals*: every
        variable's, or a slice's by cone index."""
        part = type(vals) is dict
        for i, slot in self.t.attrs(cone):
            if part and i not in vals:
                continue                     # not in the slice: not chosen
            if slot not in self.attr_held:
                self.obj.set_field(slot, vals[i] & _MASK64)
                self.attr_held.add(slot)

    def _write_back(self, cone, node, vals) -> None:
        """Write *node*'s values from the solution *vals* of *cone*."""
        set_field, solved = self.obj.set_field, self.solved
        for i, slot, name in self.t.writes(cone, node):
            x = vals[i] & _MASK64
            set_field(slot, x)
            if name is not None:
                solved[name] = x

    def _reuse(self, node, cone, enabled, pins) -> bool:
        """Take *node*'s values from its cone's last solution, if that is a
        solution of this solve and chose them (see the module doc).
        *enabled*: the constraints of this solve, the cone's in force or a
        slice's. A witness of a slice holds the values of its variables
        only, which are all those its constraints read."""
        w = self.witness.get(cone.id)
        if w is None or node in w.taken or not w.enabled.issuperset(enabled):
            return False
        vals = w.values
        part = type(vals) is dict
        pinned = set()
        for i, v, val in pins:
            x = vals.get(i) if part else vals[i]
            if x is None or (x - _domain_value(val, v)) & _MASK64:
                return False
            pinned.add(i)
        if any(i not in w.free for i, _ in self.t.mine(cone, node) if i not in pinned):
            return False
        # What a solve would write: a state input's pinned value too.
        self._keep_attrs(cone, vals)
        self._write_back(cone, node, vals)
        w.taken.add(node)
        self.cache.reused += 1
        return True

    def _leaf_ok(self, cone, blob, i, val) -> bool:
        """Cone variable *i* may hold *val* under *blob* alone, so an object
        with that leaf value is worth a solve (5b2): pinning one leaf of
        no other pins, kept per value, rejects most of a full pool's stale
        objects without a solve each. (More pins only remove values.)"""
        from dv_solve.ctx import CompileUnsatError
        if cone.id in self.t.array_cones:
            return True
        key = (cone.id, blob, i, val)
        got = self._leaf_memo.get(key)
        if got is None:
            if len(self._leaf_memo) > 65536:
                self._leaf_memo.clear()
            try:
                with self.cache.session(blob) as ctx:
                    got = bool(ctx.pin(i, _domain_value(val, cone.vars[i])))
            except CompileUnsatError:
                got = True                   # the solve reports it
            self._leaf_memo[key] = got
        return got

    def _attempt(self, node, cone, blob, pins, seed, write: bool = True,
                 enabled=None):
        """Solve *cone* with *pins*; on success write *node*'s values (not
        *write*: return every variable's value by slot). False, or None
        when not *write*, if there is no solution. With *enabled* (the
        constraints in force), the solution becomes the cone's witness."""
        from dv_solve.ctx import SOLVE_OK, SOLVE_TIMEOUT, CompileUnsatError
        if cone.id in self.t.array_cones:
            return self._attempt_arrays(node, cone, pins, seed, write, enabled)
        if self.bounds:
            if cone.id not in self._bound_blobs:
                self._bound_blobs[cone.id] = self.t.bound_blob(cone, self.bounds)
            bb = self._bound_blobs[cone.id]
            if bb is not None:
                blob = (blob if isinstance(blob, tuple) else (blob,)) + (bb,)
        try:
            with self.cache.session(blob) as ctx:
                for i, v, val in pins:
                    if not ctx.pin(i, _domain_value(val, v)):
                        return False if write else None
                rc = self.cache.solve(ctx, seed & _MASK64)
                if rc == SOLVE_TIMEOUT:
                    n = self.t.nodes[node]
                    raise SolveBudgetError(
                        "choosing values for traversal %r (%s): %s"
                        % (n.path or "<root>", n.type_qname,
                           self.cache.budget_message()))
                if rc != SOLVE_OK:
                    return False if write else None
                if not write:
                    return {v.slot: ctx.get_value(i) & _MASK64
                            for i, v in enumerate(cone.vars)}
                vals = self.t.values(ctx, cone)
                self._keep_attrs(cone, vals)
                self._write_back(cone, node, vals)
                if enabled is not None:
                    self.witness[cone.id] = _Witness(
                        frozenset(enabled), vals,
                        frozenset(range(len(vals))).difference(i for i, _, _ in pins),
                        {node}, self.epoch, self._env())
        except CompileUnsatError:
            return False if write else None
        return True

    def _attempt_arrays(self, node, cone, pins, seed, write, enabled):
        """``_attempt`` of a cone that reads a list (F6.10d): solved by
        dv-solve's handle, each list's current elements passed as an array
        and the pinned variables as state. (A property test's bounds are
        not applied to such a cone.)"""
        from dv_solve.handle import RANDOMIZE_OK
        if self.heap is None:
            raise VMError("a constraint reads a list, but this run has no heap")
        arrays, state, pinned = [], {}, set()
        vid = {}
        for i, v in enumerate(cone.vars):
            if not v.array:
                vid[i] = len(vid)
        given = {i: val for i, _, val in pins}
        for i, v in enumerate(cone.vars):
            if v.array:
                # the list's handle: the pin (comp attribute, committed
                # field or initial value), else the field as it is now
                h = given.get(i)
                if h is None:
                    h = self.obj.get_field(v.slot)
                arrays.append([x & _MASK64 for x in self.heap.items(h)])
        for i, v, val in pins:
            if not v.array:
                pinned.add(i)
                state[vid[i]] = _domain_value(val, v)
        h = self.t.handle(cone, tuple(enabled or ()), frozenset(pinned))
        rc, got, elems = h.randomize(seed & _MASK64, state, arrays)
        if rc != RANDOMIZE_OK:
            return False if write else None
        vals = [got.get(vid[i], 0) if i in vid else 0 for i in range(len(cone.vars))]
        if not write:
            return {v.slot: vals[i] & _MASK64 for i, v in enumerate(cone.vars)
                    if not v.array}
        aid = 0
        for i, v in enumerate(cone.vars):
            if not v.array:
                continue
            if v.node == node and v.rand:
                # A rand list's elements (F6.10e), in place: it keeps the
                # length it had when solved.
                lh = given.get(i) or self.obj.get_field(v.slot)
                if lh:
                    self.heap.obj(lh).data[:] = [x & _MASK64 for x in elems[aid]]
            aid += 1
        self._keep_attrs(cone, vals)
        self._write_back(cone, node, vals)
        # No witness: a list's elements may change while its handle, the
        # pin a reuse compares, does not.
        return True

    #: 4k2b2a: object combinations a node with several buffer inputs tries
    PICK_COMBOS = 256

    def _combos(self, picks, seed, same=()):
        """The object for each of *picks* (a node's buffer inputs), as tuples
        of ``(pick, pool, object)`` in the order they are tried: one input's
        candidates (``_candidates``) as they are; for several (4k2b2a), each
        input a different object first, then those that share one (a buffer
        object may be read many times), at most ``PICK_COMBOS`` in all.
        *same* (1e ties) holds the first input to those objects."""
        if len(picks) == 1:
            for pid, obj in self._candidates(picks[0], seed):
                if not same or id(obj) in same:
                    yield ((picks[0], pid, obj),)
            return

        def rec(i, used, distinct):
            if i == len(picks):
                yield ()
                return
            for pid, obj in self._candidates(picks[i], seed + i):
                if i == 0 and same and id(obj) not in same:
                    continue
                if distinct and id(obj) in used:
                    continue
                for rest in rec(i + 1, used | {id(obj)}, distinct):
                    yield ((picks[i], pid, obj),) + rest

        n = 0
        for distinct in (True, False):
            for combo in rec(0, frozenset(), distinct):
                if not distinct and len({id(o) for _, _, o in combo}) == len(combo):
                    continue                 # tried in the first pass
                if n >= self.PICK_COMBOS:
                    return
                n += 1
                yield combo

    def _candidates(self, pk, seed):
        """The objects buffer input *pk* may pick: ``(pool, [values,
        consumers, _])`` for each object output to one of its pools by a
        completed action -- those consumed least first, in an order drawn
        from *seed* among equals. (Any is legal: a buffer object may have
        many consumers. Preferring a fresh one is what a test that reads
        back what it wrote expects.) The order is drawn as it is consumed,
        so a pick costs what it tries, not what the pools hold."""
        import random
        rng = random.Random(seed)
        pools = [(pid, self.outputs.get(pid, {}))
                 for pid in sorted({p for _, p in pk.pools})]
        for times in sorted({k for _, by in pools for k, objs in by.items() if objs}):
            groups = [(pid, by.get(times, ())) for pid, by in pools]
            n = sum(len(objs) for _, objs in groups)
            swap: Dict[int, int] = {}
            for k in range(n):
                # a Fisher-Yates shuffle of 0..n-1, one position at a time
                r = rng.randrange(k, n)
                x = swap.get(r, r)
                swap[r] = swap.get(k, k)
                for pid, objs in groups:
                    if x < len(objs):
                        yield pid, objs[x]
                        break
                    x -= len(objs)

    def _in_atomic(self, node, site) -> bool:
        """*node*, traversed through *site*, is in an atomic block, and not
        itself inferred (an inferred action and its own chain run before
        the block)."""
        t = self.t
        if faults.on("atomic-infer"):
            return False
        return bool(t.atomic) and site is not None \
            and t.tree.nodes[node].inferred_for is None \
            and any(sc in t.atomic for sc in t.site_chain[site])

    def atomic_infer(self, scope: int, seed: int, comp) -> Optional[int]:
        """M9a7: entry to *scope*. When it is an atomic block (11.3.7), an
        action inferred for one of its traversals runs now, before the
        block, never inside it: the first traversal of the block whose
        buffer input no completed object fits (or whose state input the
        current object does not satisfy) gets its next inferred node, as
        its own solve would (``_infer_next``), and that node is returned to
        run before the block is entered again. A traversal an explicit
        action earlier in the block may feed is left to its own solve.
        (*comp*: the entering frame's component instance.)"""
        t = self.t
        if scope not in t.atomic or faults.on("atomic-infer"):
            return None
        for need in self._unfed(scope, seed, comp):
            p = self._infer_next(*need, pre=True)
            if p is not None:
                return p
        return None

    def par_infer(self, scope: int, seed: int, comp) -> Optional[int]:
        """G5: entry to parallel *scope*. An action inferred for a
        traversal in one of its branches may run anywhere before that
        traversal (LRM 3.1 p. 57, Figure 1), so before the parallel too:
        the producers of a traversal whose arrangement cannot be made in
        its branch (each of its candidates locks an instance the branch's
        footprint leaves it none of, say) are arranged with the parallel's
        footprints set aside, and run now, one by one, the block entered
        again after each (as ``atomic_infer`` does). A traversal whose
        arrangement can be made in its branch keeps it there, as before.
        Only a traversal whose inferred candidates lock a pool the
        branches share is asked. (*comp*: the entering frame's component
        instance.)"""
        t = self.t
        par = t.par.get(scope)
        if faults.on("par-hoist"):
            return None
        for x in [x for x, sc in self.hoisted.items() if sc == scope]:
            del self.hoisted[x]
        tied = self._same_obj_cands(scope)
        only = (self._hoist_cands(scope) if par is not None else frozenset()) | tied
        if not only:
            return None
        si = self.shape_inf
        for need in self._unfed(scope, seed, comp, par=only):
            c, st, infer_nodes, _, at, cone, pins = need
            if c in tied:
                # 1e: inputs tied by `==` are one object: its producers run
                # before the parallel, so every branch finds it (Ex 191)
                p = self._infer_next(*need, pre=True)
            elif not si.pending(c):
                snap, comps = si.snapshot(), dict(self.infer_comp)
                if si._arrange(c, st, seed, cone, pins, comp=at.comp) is not None:
                    si.restore(snap)
                    self.infer_comp.clear()
                    self.infer_comp.update(comps)
                    continue                 # it can be made in its branch
                si.restore(snap)
                self.infer_comp.clear()
                self.infer_comp.update(comps)
                self._hoisting = scope
                try:
                    p = self._infer_next(*need, pre=True)
                finally:
                    self._hoisting = None
                if p is None:
                    # nothing before the parallel either: its own solve
                    # arranges (and says why it cannot) as before
                    si.restore(snap)
                    self.infer_comp.clear()
                    self.infer_comp.update(comps)
                    continue
            else:
                p = self._infer_next(*need, pre=True)
            if p is not None:
                self.hoisted[p] = scope
                return p
        return None

    def _same_obj(self, node: int) -> List[int]:
        """1e: the nodes whose buffer input an ``==`` makes the same
        object as *node*'s (ir-core ``tree.same_objects``); per table."""
        t = self.t
        by = t.__dict__.get("_same_obj")
        if by is None:
            by = t.__dict__["_same_obj"] = {}
            for a, b in getattr(t.tree, "same_objects", None) or ():
                by.setdefault(a, []).append(b)
                by.setdefault(b, []).append(a)
        return by.get(node, ())

    def _same_obj_cands(self, scope: int) -> frozenset:
        """1e: the traversals in parallel *scope*'s branches tied by
        ``==`` to one in another branch, whose producers ``par_infer`` runs
        before the parallel; per table."""
        t = self.t
        if not getattr(t.tree, "same_objects", None):
            return frozenset()
        memo = t.__dict__.setdefault("_same_obj_cands", {})
        got = memo.get(scope)
        if got is None:
            sites = {t.sites[st][1]: st for st in t.scope_sites[scope]}
            got = memo[scope] = frozenset(
                c for c, st in sites.items()
                if any(o in sites and t.concurrent(st, sites[o]) is not None
                       for o in self._same_obj(c)))
        return got

    def _hoist_cands(self, scope: int) -> frozenset:
        """The traversals in parallel *scope*'s branches that may have an
        action inferred through shapes which locks a pool its branches
        share (``par_infer``); per table."""
        t = self.t
        memo = t.__dict__.setdefault("_hoist_cands", {})
        got = memo.get(scope)
        if got is None:
            shared = t.par[scope].shared
            nodes = self.shape_inf.nodes
            got = set()
            for st in t.scope_sites[scope]:
                c = t.sites[st][1]
                for pk in t.nodes_picks[c]:
                    nids = {p for _, ns in pk.infer_nodes for p in ns}
                    if any(p in nodes and cl.lock and pid in shared
                           for p in nids for cl in t.claims[p] for _, pid in cl.pools):
                        got.add(c)
            got = memo[scope] = frozenset(got)
        return got

    def _unfed(self, scope: int, seed: int, comp, all_picks: bool = False,
               par: Optional[frozenset] = None):
        """The traversals of *scope* (in site order) whose buffer input no
        completed object fits (or whose state input the current object does
        not satisfy), each as the arguments ``_infer_next`` takes for it.
        A traversal an explicit action earlier in the block may feed is
        left out. Only inputs with inferred candidates count, unless
        *all_picks* (then ``infer_nodes`` may be empty). (*comp*: the
        entering frame's component instance.) *par* (G5, ``par_infer``):
        only these traversals, and an action earlier in the block feeds one
        only if it is not concurrent with it."""
        t = self.t
        sites = [st for st in t.scope_sites[scope]
                 if t.tree.nodes[t.sites[st][1]].inferred_for is None]
        for k, st in enumerate(sites):
            c = t.sites[st][1]
            if c not in t.cone_of or par is not None and c not in par:
                continue
            pk = next((x for x in t.nodes_picks[c] if all_picks or x.infer_nodes), None)
            si = [x for _, by in getattr(t.tree.nodes[c], "state_infer", ()) for x in by]
            if pk is None and not si:
                continue
            if pk is not None:
                mine = {p for _, p in pk.pools}
                if any(mine & {p for w in t.buffer_writes[t.sites[o][1]] for _, p in w.pools}
                       for o in sites[:k] if par is None or t.concurrent(o, st) is None):
                    continue
            cone = t.cones[t.cone_of[c]]
            enabled = self._enabled(cone, c, st)
            pins = []
            for i, v in enumerate(cone.vars):
                pin = self._pin(v, c, None, probe=True)
                if pin is not None:
                    pins.append((i, v, pin))
            blob = t.blob(cone, enabled)
            if pk is not None:
                var_of = {v.slot: i for i, v in enumerate(cone.vars) if v.node == c}
                fits = False
                for pid, obj in self._candidates(pk, seed):
                    extra = [(var_of[pk.sel_slot], cone.vars[var_of[pk.sel_slot]], pid)]
                    extra += [(var_of[s], cone.vars[var_of[s]], val)
                              for s, val in zip(pk.slots, obj[0]) if s in var_of]
                    if self._attempt(c, cone, blob, pins + extra, seed, write=False,
                                     enabled=enabled) is not None:
                        fits = True
                        break
                infer_nodes = pk.infer_nodes
            else:
                fits = self._attempt(c, cone, blob, pins, seed, write=False,
                                     enabled=enabled) is not None
                infer_nodes = si
            if fits:
                continue
            rel = t.nodes[c].comp_rel
            at = types.SimpleNamespace(
                comp=None if rel is None or comp is None else comp + rel)
            yield c, st, infer_nodes, seed, at, cone, pins

    def _fed_by(self, c, st, p, cone, pins, seed) -> bool:
        """Whether what inferred node *p* outputs (as a probe solve with it
        on picks) can be the object *c*'s buffer input takes. *p* runs and
        then *c* picks, so its values are not chosen to fit *c*'s. Without
        a buffer input (a state writer) or with *p*'s output fields free,
        what the probe in ``_infer_next`` found stands."""
        t = self.t
        pk = next((x for x in t.nodes_picks[c]), None)
        if pk is None or p in self.shape_inf.nodes:
            # G4b: the arrangement that chose *p* served *c* already
            return True
        enabled = self._enabled(cone, c, st)
        blob = t.blob(cone, enabled)
        vals = self._attempt(c, cone, blob, self._infer_pins(c, p, cone, pins), seed,
                             write=False, enabled=enabled)
        mine = {q for _, q in pk.pools}
        var_of = {v.slot: i for i, v in enumerate(cone.vars) if v.node == c}
        for w in t.buffer_writes[p]:
            pid = next((q for _, q in w.pools if q in mine), None)
            if pid is None or vals is None:
                continue
            extra = [(var_of[pk.sel_slot], cone.vars[var_of[pk.sel_slot]], pid)]
            extra += [(var_of[s], cone.vars[var_of[s]], vals[src])
                      for s, src in zip(pk.slots, w.src) if s in var_of and src in vals]
            return self._attempt(c, cone, blob, pins + extra, seed, write=False,
                                 enabled=enabled) is not None
        return True

    def select_blocked(self, scope: int, seed: int, comp) -> Optional[str]:
        """M9a7c (M8b5b): a select branch whose block is *scope* cannot run
        now: a traversal in it has a flow input no completed object fits
        and for which no action can be inferred (none is a candidate, or
        none can hold with it; 11.3.7: none inside an enclosing atomic
        block). The reason, or None when the branch may be chosen. Nothing
        is turned on: the branch's own solves infer as usual. Bug 19: also
        one whose constraints cannot hold (``_unsat_blocked``); bug 26: also
        one whose choice leaves a select in a concurrent branch of an
        enclosing parallel no branch it can take (``_starves``)."""
        t = self.t
        if t.tree.scopes[scope].kind != SC.ScopeKind.SELECT_BRANCH \
                or faults.on("select-no-prune"):
            return None
        return self._branch_blocked(scope, seed, comp) or self._starves(scope, seed, comp)

    def _branch_blocked(self, scope: int, seed: int, comp) -> Optional[str]:
        """``select_blocked`` without the lookahead over sibling selects
        (bug 26), probed as if the block were entered (its constraints in
        force)."""
        entered = [(sc, self.entered[sc]) for sc in [scope] + self.t.scope_nested[scope]]
        fired = [(st, self.fired[st]) for st in self.t.scope_sites[scope]]
        for st, _ in fired:
            self.fired[st] = False
        for sc, _ in entered[1:]:
            self.entered[sc] = False
        self.entered[scope] = True
        try:
            return self._blocked(scope, seed, comp) or self._unsat_blocked(scope, seed)
        finally:
            for sc, v in entered:
                self.entered[sc] = v
            for st, v in fired:
                self.fired[st] = v

    def _if_blocked(self, c: SC.ScScopeConstraint) -> bool:
        """3d2: whether IF_BLOCKED constraint *c* (the negated condition of
        the if branch ``c.scope``) is in force: while its owner, whose
        values decide the condition, is not yet solved, and the branch,
        not yet entered, is blocked as a select branch would be
        (``_branch_blocked``: a traversal in it nothing can feed, or its
        constraints cannot hold). Then the branch is not taken."""
        sc = c.scope
        if self.committed[c.owner] or self.if_probe or self.entered[sc] \
                or faults.on("select-no-prune"):
            return False
        x = self.if_memo.get(sc)
        if x is None:
            if not self.scope_live(self.t.tree.scopes[sc].parent):
                return False
            self.if_probe = True
            try:
                x = self._branch_blocked(sc, 0, self.solve_comp) is not None
            finally:
                self.if_probe = False
            self.if_memo[sc] = x
        return x

    # -- select lookahead in a parallel (bug 26) -------------------------------

    _SURE = (SC.ScopeKind.ACTIVITY, SC.ScopeKind.SEQUENCE, SC.ScopeKind.PARALLEL,
             SC.ScopeKind.SCHEDULE, SC.ScopeKind.ATOMIC,
             SC.ScopeKind.LOOP_BODY_CERTAIN, SC.ScopeKind.REPLICATE_ITER)

    def _par_branch(self, key):
        """The concurrent branch a footprint branch *key* belongs to: the
        alternatives of one select directly below a parallel are each a
        footprint branch, but together one branch of it."""
        if isinstance(key, int):
            sc = self.t.tree.scopes[key]
            if sc.kind == SC.ScopeKind.SELECT_BRANCH and sc.select is not None:
                return ("select", sc.select)
        return key

    def _below(self, scope: int, par: int):
        """The scopes from *scope* (exclusive) up to parallel *par*
        (exclusive), and the key of *par*'s branch *scope* is in; None if
        *scope* is not inside *par*."""
        t, path = self.t, []
        prev, sc = scope, t.tree.scopes[scope].parent
        while sc is not None:
            if sc == par:
                return path, prev
            path.append(sc)
            prev, sc = sc, t.tree.scopes[sc].parent
        return None

    def _pending_selects(self, scope: int, par: int, epoch: int) -> List[List[int]]:
        """The selects in the branches of parallel *par* concurrent with
        select branch *scope*'s that will run in this traversal of *par* and
        have not chosen yet: each as its branch scopes. Only selects of the
        same activity (one component instance) are looked at."""
        t = self.t
        me = self._below(scope, par)
        mine = self._par_branch(me[1])
        node = t.tree.scopes[scope].node
        groups: Dict[int, List[int]] = {}
        for sc in t.tree.scopes:
            if sc.kind != SC.ScopeKind.SELECT_BRANCH or sc.select is None \
                    or sc.node != node or sc.select == t.tree.scopes[scope].select:
                continue
            groups.setdefault(sc.select, []).append(sc.id)
        out = []
        for g in sorted(groups):
            brs = groups[g]
            if any(self.chosen.get(b) == epoch for b in brs):
                continue                    # chosen already
            where = self._below(brs[0], par)
            if where is None or self._par_branch(where[1]) == mine:
                continue
            sure = True
            for sc in where[0]:
                k = t.tree.scopes[sc].kind
                if k == SC.ScopeKind.SELECT_BRANCH:
                    sure = self.chosen.get(sc) == epoch
                elif k not in self._SURE:
                    sure = self.entered[sc]
                if not sure:
                    break
            if sure:
                out.append(brs)
        return out

    def _starves(self, scope: int, seed: int, comp) -> Optional[str]:
        """Bug 26: choosing select branch *scope* inside a ``parallel``
        whose branches share pools must leave every select still to choose
        in the other branches a branch it can take (LRM 11.4.4.1 f: only a
        branch valid under the resource requirements is a candidate; 11.3.4:
        the branches' claims are concurrent). A search over those selects'
        branches, each tried as chosen (``select_chosen``) in declaration
        order; nothing drawn, and every footprint and choice restored. The
        reason, or None."""
        t = self.t
        if not t.par or t.tree.scopes[scope].kind != SC.ScopeKind.SELECT_BRANCH:
            return None
        todo: List[List[int]] = []
        seen = set()
        for par in t.par:
            fp = self.footprint.get(par)
            if fp is None or fp[0] != self.entered_at[par] \
                    or self._below(scope, par) is None:
                continue
            for brs in self._pending_selects(scope, par, fp[0]):
                if brs[0] not in seen:
                    seen.add(brs[0])
                    todo.append(brs)
        if not todo:
            return None
        def snap():
            return (dict(self.chosen),
                    {sc: [dict(d) for d in fp[1]] for sc, fp in self.footprint.items()})

        def load(mark):
            self.chosen.clear()
            self.chosen.update(mark[0])
            for sc, fps in mark[1].items():
                for d, was in zip(self.footprint[sc][1], fps):
                    d.clear()
                    d.update(was)

        def fits(k: int) -> Optional[int]:
            # None, or the first select of todo[k:] that can take no branch
            # whichever branches the ones before it take
            if k == len(todo):
                return None
            for b in todo[k]:
                mark = snap()
                if self._branch_blocked(b, seed, comp) is None:
                    self.select_chosen(b, comp)
                    if fits(k + 1) is None:
                        load(mark)
                        return None
                load(mark)
            return k

        start = snap()
        try:
            self.select_chosen(scope, comp)
            bad = fits(0)
        finally:
            load(start)
        if bad is None:
            return None
        return "choosing it leaves the select with branch block %d of a concurrent " \
               "branch of the parallel no branch it can take (LRM 11.4.4.1 f)" % todo[bad][0]

    def _unsat_blocked(self, scope: int, seed: int) -> Optional[str]:
        """Bug 19: a traversal of select branch *scope* (live once it is
        entered) whose cone has no solution with the constraints that would
        then be in force: the branch is not valid "according to the active
        constraint ... requirements" (11.4.4.1 f), so it is not a candidate.
        Probed as if the block were entered: its handles reset (13.4.8),
        lookahead as in :meth:`solve`, values committed before the select
        pinned. Nothing is written. A traversal that would infer an action,
        pick a buffer object or a stream partner is left to its own solve
        (and to :meth:`_blocked`). The reason, or None."""
        t = self.t
        targets = sorted({d for st in t.scope_sites[scope]
                          for d in t.subtree[t.sites[st][1]]})
        saved = [(d, self.committed[d], self.started[d], self.by_site[d])
                 for d in targets]
        for d in targets:
            self.committed[d] = self.started[d] = False
            self.by_site[d] = None
        held = self.attr_held
        if t.scopes[scope][0]:
            # entering the branch (a committing scope) frees the resource
            # attributes no claim fixed, as enter_scope does (F8.6e)
            self.attr_held = held & self.attr_claimed
        try:
            probed = set()
            # 4h: a branch's own activity constraints (`select { d1; d2; }`,
            # Ex 157) also bind traversals still to come after the select
            inner = {scope, *t.scope_nested[scope]}
            K = SC.ScopeConstraintKind
            later = []
            for cone in t.cones:
                for c in cone.constraints:
                    if c.kind != K.ACTIVITY or c.scope not in inner:
                        continue
                    for n in c.nodes:
                        if n in targets or self.committed[n]:
                            continue
                        st = self._pending_site(n)
                        if st is not None:
                            later.append(st)
            for st in list(t.scope_sites[scope]) + later:
                node = t.sites[st][1]
                if not self.scope_live(t.sites[st][2]) or node in probed:
                    continue
                probed.add(node)
                tn = t.tree.nodes[node]
                if (t.nodes_picks[node] or node in self.shape_inf.streams
                        or getattr(tn, "state_infer", None)
                        or t.addr_claims[node] or node in t.inferred
                        or node not in t.cone_of):
                    continue            # (no cone: its own problem, unconditional)
                cone = t.cones[t.cone_of[node]]
                enabled = self._enabled(cone, node, st)
                if not enabled:
                    continue
                pins = []
                for i, v in enumerate(cone.vars):
                    pin = self._pin(v, node, None, probe=True)
                    if pin is not None:
                        pins.append((i, v, pin))
                if self._attempt(node, cone, t.blob(cone, enabled), pins, seed,
                                 write=False) is None:
                    n = t.nodes[node]
                    return "no values for traversal %r (%s) satisfy the " \
                           "constraints in force" % (n.path or "<root>", n.type_qname)
            return None
        finally:
            self.attr_held = held
            for d, c, s_, b in saved:
                self.committed[d], self.started[d], self.by_site[d] = c, s_, b

    def _blocked(self, scope: int, seed: int, comp) -> Optional[str]:
        t = self.t
        for need in self._unfed(scope, seed, comp, all_picks=True):
            c, st = need[0], need[1]
            chain = t.site_chain[st]
            outer = chain[chain.index(scope) + 1:] if scope in chain else chain
            on, tried = set(self.infer_on), self.infer_tried.get(c)
            saved = None if tried is None else list(tried)
            shaped = self.shape_inf.snapshot()
            self.infer_tried[c] = []
            try:
                pre = not any(sc in t.atomic for sc in outer)
                while True:
                    p = self._infer_next(*need, pre=pre)
                    if p is None or self._fed_by(c, st, p, need[5], need[6], seed):
                        break
            finally:
                self.shape_inf.restore(shaped)
                self.infer_on.clear()
                self.infer_on.update(on)
                if saved is None:
                    self.infer_tried.pop(c, None)
                else:
                    self.infer_tried[c] = saved
            if p is None:
                n = t.nodes[c]
                return "traversal %r (%s) has no input object and none can be inferred" % (
                    n.path or "<root>", n.type_qname)
        return self._lock_blocked(scope, comp)

    def _lock_blocked(self, scope: int, comp) -> Optional[str]:
        """M9a8c: a lock in select branch *scope*, of a pool the branches of
        an enclosing parallel share, has no instance left in its branch's
        footprint that no concurrent claim holds (its footprint reserved
        nothing for it: ``_optional_locker``)."""
        t = self.t
        if not t.par:
            return None
        for st in t.scope_sites[scope]:
            shared = set()
            for sc in t.site_chain[st]:
                if sc in t.par:
                    shared |= t.par[sc].shared
            if not shared:
                continue
            for x in t.subtree[t.sites[st][1]]:
                for c in t.claims[x]:
                    pid = _pool_for(c.pools, comp)
                    if pid not in shared:
                        continue
                    full = (1 << t.pools[pid].size) - 1
                    free = full & ~self._busy(pid, x, c.lock)
                    free &= ~self._fp_mask(pid, x, st, c.lock)
                    if free and c.lock and self._sharer_waiting(pid, st, comp):
                        # keep one instance for a concurrent share on its way
                        avail = full & ~self._busy(pid, x, False)
                        avail &= ~self._fp_mask(pid, x, st, False)
                        free &= ~(avail if avail & (avail - 1) == 0 else 0)
                    if not free:
                        n = t.nodes[x]
                        return "traversal %r (%s) cannot %s: no instance of %s@%d left" % (
                            n.path or "<root>", n.type_qname,
                            "lock" if c.lock else "share", t.pools[pid].name,
                            t.pools[pid].inst)
        return None

    def _chosen(self, branch: int, par: int) -> bool:
        """Select branch scope *branch* was chosen in this traversal of
        parallel *par*."""
        fp = self.footprint.get(par)
        return fp is not None and self.chosen.get(branch) == fp[0]

    def select_chosen(self, scope: int, comp) -> None:
        """M9a8c: select branch *scope* is chosen. Each enclosing parallel's
        footprint for it narrows to the instances its locks take (one per
        lock, the lowest free), so a concurrent share is kept only from
        those (``_chosen_fp``)."""
        t = self.t
        if not t.par or t.tree.scopes[scope].kind != SC.ScopeKind.SELECT_BRANCH:
            return
        for st in t.scope_sites[scope]:
            chain = t.site_chain[st]
            for i, sc in enumerate(chain):
                fp = self.footprint.get(sc)
                if fp is None or fp[0] != self.entered_at[sc]:
                    continue
                if scope in chain[:i]:
                    self.chosen[scope] = fp[0]
                below = chain[i - 1] if i else ("site", t.site_home[st])
                bi = next((j for j, br in enumerate(t.par[sc].branches) if br.key == below), None)
                if bi is None:
                    continue
                need: Dict[int, List[int]] = {}
                for x in t.subtree[t.sites[st][1]]:
                    for c in t.claims[x]:
                        pid = _pool_for(c.pools, comp)
                        if c.lock and pid in t.par[sc].shared:
                            need.setdefault(pid, []).append(x)
                for pid, xs in need.items():
                    free = fp[1][bi].get(pid, 0) & ~self._busy(pid, xs[0], True)
                    keep = 0
                    for k in range(t.pools[pid].size):
                        if free >> k & 1 and bin(keep).count("1") < len(xs):
                            keep |= 1 << k
                    fp[1][bi][pid] = keep

    def _sharer_waiting(self, pid: int, site: int, comp) -> bool:
        """A share of pool *pid* in another branch of a parallel *site* is
        in is not yet solved and will be (unconditional, or its select
        branches chosen)."""
        t = self.t
        mine = t.site_chain[site]
        for y, claims in enumerate(t.claims):
            if self.committed[y] or t.tree.nodes[y].inferred_for is not None:
                continue
            if not any(not c.lock and _pool_for(c.pools, comp) == pid for c in claims):
                continue
            for sty in t.node_sites[y]:
                chain = t.site_chain[sty]
                for k, sc in enumerate(chain):
                    if sc not in t.par or sc not in mine:
                        continue
                    ky = chain[k - 1] if k else ("site", t.site_home[sty])
                    i = mine.index(sc)
                    kx = mine[i - 1] if i else ("site", t.site_home[site])
                    if ky != kx and all(self._chosen(s2, sc) for s2 in chain[:k]
                                        if t.tree.scopes[s2].kind == SC.ScopeKind.SELECT_BRANCH):
                        return True
                    break
        return False

    def _infer_next(self, node, site, infer_nodes, seed, frame, cone, pins,
                    pre: bool = False, pk=None) -> Optional[int]:
        """M9a3: no completed object fits a buffer input of *node* (M9a5: or
        its state input's current object does not): the next of
        *infer_nodes* (``(instance, [node, ...])``) to run first -- None
        when none is left. A buffer input's are shape nodes, and the next
        is its arrangement's (G4d, ``shape_infer``). A state input's are
        writers: the next has its constraints turned on, in an order drawn
        from *seed* among those not tried yet for this solve whose
        constraints and *node*'s can hold together (a probe solve); a
        writer whose object did not fit is turned off again (chronological
        retry). Inside an atomic block none is, unless *pre*: the block's
        entry choosing them for it (M9a7). *pk*: the buffer input's pick
        to arrange for (4k2b2b)."""
        import random
        if not infer_nodes or (not pre and self._in_atomic(node, site)):
            return None
        if self.shape_inf.owns(infer_nodes):
            return self.shape_inf.next(node, site, seed, frame, cone, pins, pk=pk)
        comp = getattr(frame, "comp", None)
        insts = [nids for k, nids in infer_nodes if k == comp]
        if not insts:
            # M9b1c: the solve chooses *node*'s instance; each instance's
            # producers' INFER constraints pin it to theirs
            insts = [nids for _, nids in infer_nodes]
            for k, nids in infer_nodes:
                for p in nids:
                    self.infer_comp[p] = k
        tried = self.infer_tried.setdefault(node, [])
        left = [p for nids in insts for p in nids if p not in tried]
        for q in tried:
            self.infer_on.discard(q)
        random.Random(seed).shuffle(left)
        for p in left:
            tried.append(p)
            self.infer_on.add(p)
            enabled = self._enabled(cone, node, site)
            if self._attempt(node, cone, self.t.blob(cone, enabled),
                             self._infer_pins(node, p, cone, pins), seed,
                             write=False) is not None \
                    or self._chain_probe(node, site, [p], seed, cone, pins):
                return p
            self.infer_on.discard(p)
        return None

    def _chain_probe(self, node, site, chain, seed, cone, pins) -> bool:
        """M9a5c: whether the last writer of *chain* (inferred nodes, run
        last to first before *node*) can read an object a writer of its
        own outputs, at most MAX_DEPTH deep: a probe with that writer on
        too, reading the current object. The writer is picked again when
        the last of *chain* is solved; all turned off again here."""
        from zuspec.ir.core.xf.pss_lower.infer import MAX_DEPTH
        t = self.t
        si = [q for _, by in getattr(t.tree.nodes[chain[-1]], "state_infer", ())
              for _, nids in by for q in nids]
        if not si or len(chain) >= MAX_DEPTH:
            return False
        for q in si:
            self.infer_on.add(q)
            run = chain + [q]
            enabled = self._enabled(cone, node, site)
            ok = self._attempt(node, cone, t.blob(cone, enabled),
                               self._infer_pins(node, run, cone, pins), seed,
                               write=False) is not None \
                or self._chain_probe(node, site, run, seed, cone, pins)
            self.infer_on.discard(q)
            if ok:
                return True
        return False

    def _infer_pins(self, node, p, cone, pins) -> list:
        """*pins* for a probe of inferred node *p* before *node*: *node*'s
        state inputs from a pool *p* writes are what *p* outputs, not the
        current object (M9a5); *p*'s own subtree runs next, so its state
        inputs and ``prev`` read the current object now."""
        t = self.t
        chain = p if isinstance(p, list) else [p]
        # M9a5c: in a chain, each writer reads what the next one writes
        # and only the last reads the current object
        readers = [node] + chain[:-1]
        out = list(pins)
        for r, w in zip(readers, chain):
            written = {s for x in t.state_writes[w] for _, pid in x.pools
                       for s in t.pools[pid].slots}
            out = [x for x in out if not (x[1].node == r and x[1].live_from in written)]
        for i, v in enumerate(cone.vars):
            if v.live_from is not None and t.inferred.get(v.node) == chain[-1] \
                    and not self.committed[v.node]:
                out.append((i, v, self.obj.get_field(v.live_from)))
        return out

    def _picked(self, pid: int, obj: list) -> None:
        """*obj*, of pool *pid*, has one more consumer."""
        by = self.outputs[pid]
        objs = by[obj[1]]
        last = objs.pop()
        if last is not obj:
            objs[obj[2]] = last
            last[2] = obj[2]
        if not objs:
            # an empty count kept would be sorted by every later pick
            # (_candidates): one object read N times made a run O(N^2)
            del by[obj[1]]
        obj[1] += 1
        nxt = by.setdefault(obj[1], [])
        obj[2] = len(nxt)
        nxt.append(obj)

    def _unsat(self, node, cone, enabled, pins):
        t = self.t
        n = t.nodes[node]
        cons = "; ".join(t.con_text(cone, i) for i in enabled) or "(none)"
        fixed = ", ".join(
            "%s=%s" % (v.name, self._list_text(val) if v.array else _domain_value(val, v))
            for _, v, val in pins) or "(none)"
        msg = ("no values for traversal %r (%s) satisfy the constraints in force: "
               "%s; with %s" % (n.path or "<root>", n.type_qname, cons, fixed))
        # the host's fixed values: an export's arguments, a field override
        host = []
        for v in cone.vars:
            b = self.bounds.get(v.name, self.bounds.get(v.slot)) if v.rand else None
            if b is not None and b[0] is not None and b[0] == b[1]:
                host.append("%s=%s" % (v.name, b[0]))
        if host:
            msg += "; fixed by the caller: " + ", ".join(host)
        # F3.8b: the constraints in force that conflict, by source line
        text, core = self._conflict(cone, enabled, pins)
        if text:
            msg += "; " + text
        msg += self._state_cut_hint(node, pins, text)
        msg += self._fed_hint(node)
        why = self.chains.why(node)
        if why:
            msg += "; " + why
        e = ScopeUnsatError(msg)
        e.core = core
        raise e

    def _pick_cut_hint(self, node, pk) -> str:
        """The traversals whose output buffer input *pk* tried, each having
        chosen its object without lookahead to *node*'s constraints."""
        t = self.t
        mine = {p for _, p in pk.pools}
        by = [n for n in range(len(t.nodes)) if self.committed[n] and n != node
              and "$infer" not in t.nodes[n].path
              and any(p in mine for w in t.buffer_writes[n] for _, p in w.pools)]
        if not by:
            return ""
        names = ", ".join("%r (%s)" % (t.nodes[n].path or "<root>", t.nodes[n].type_qname)
                          for n in by[:4]) + (", ..." if len(by) > 4 else "")
        return ("; %s output %s without lookahead to this input's constraints (%s)"
                % (names, "it" if len(by) == 1 else "them", self.CUT_DOC))

    def _fed_hint(self, node) -> str:
        """4a3: *node* runs in an arrangement for a consumer's buffer input
        that no completed object satisfied: that input, and the traversals
        whose objects it did not pick. "" otherwise."""
        t = self.t
        c = self.shape_inf.feeding.get(node)
        pk = next((q for q in t.nodes_picks[c]
                   if any(node in ns for _, ns in q.infer_nodes)), None) \
            if c is not None else None
        if pk is None:
            return ""
        n = t.nodes[c]
        return ("; it was inferred for buffer input %r of traversal %r (%s), which no "
                "object output so far satisfies" % (pk.ref, n.path or "<root>", n.type_qname)
                + self._pick_cut_hint(c, pk))

    #: What an inexact-cut hint points the reader to.
    CUT_DOC = "an inexact cut, pssc docs/design/cut-points.md §3"

    def _state_cut_hint(self, node, pins, conflict: str) -> str:
        """The traversals that output the state objects *node* reads, when
        the conflict needs those values: they chose them without lookahead
        to *node*'s constraints (step 5). "" when there are none."""
        t = self.t
        state = self.__dict__.get("_state_slot")
        if state is None:
            state = self._state_slot = {s: p.id for p in t.pools
                                        if p.kind == "state" for s in p.slots}
        by = {}
        for _, v, _ in pins:
            pid = state.get(v.live_from) if v.node == node else None
            w = self.state_by.get(pid) if pid is not None else None
            if w is None or "$infer" in t.nodes[w].path:
                continue
            if conflict and "given " not in conflict:
                continue
            if conflict and "%s=" % v.name not in conflict.split("given ", 1)[1]:
                continue
            by.setdefault(pid, w)
        return "".join(
            "; %s's current object was output by %r (%s), which chose it without "
            "lookahead to this traversal's constraints on it (%s)"
            % (self._pool_name(pid), t.nodes[w].path or "<root>", t.nodes[w].type_qname,
               self.CUT_DOC) for pid, w in sorted(by.items()))

    def _conflict(self, cone, enabled, pins) -> Tuple[str, list]:
        """The constraints of *cone* in force (*enabled*) that conflict
        under *pins* (``[(i, var, value)]``), each with its traversal and
        line, and the pinned values the conflict needs; with their
        locations. ("", []) when no core can be found."""
        from .unsat_core import explain
        t = self.t
        if cone.id in t.array_cones or not enabled:
            return "", []
        enabled = tuple(enabled)
        core, need = explain(t._problem(cone, enabled),
                             {i: _domain_value(val, v) for i, v, val in pins})
        if not core:
            return "", []
        at = {id(cone.constraints[i].constraint): i for i in enabled}
        parts = []
        for c in core:
            i = at.get(id(c))
            where = "%s:%d" % (c.loc.file or "", c.loc.line or 0)
            if i is None:
                parts.append(where)
                continue
            parts.append("%s: %s (%s)" % (self._owner(cone, i), self._con_own(cone, i), where))
        text = "conflicting constraints: " + ", ".join(parts)
        given = [(cone.vars[i].name, val) for i, val in sorted(need.items())]
        if given:
            text += "; given " + ", ".join("%s=%s" % g for g in given)
        return text, [c.loc for c in core]

    def _owner(self, cone, i) -> str:
        n = self.t.nodes[cone.constraints[i].owner]
        return "%s (%s)" % (n.path or "<root>", n.type_qname)

    def _con_own(self, cone, i) -> str:
        """Constraint *i*'s text, its owner's fields named from the owner."""
        path = self.t.nodes[cone.constraints[i].owner].path
        text = self.t.con_text(cone, i)
        return text.replace(path + ".", "") if path else text

    def _list_text(self, h) -> str:
        if self.heap is None:
            return "list"
        return "{%s}" % ", ".join(str(x) for x in self.heap.items(h))


def _pool_for(pools, comp) -> int:
    """The pool of ``(instance, pool)`` pairs *pools* for instance *comp*."""
    if len(pools) == 1:
        return pools[0][1]
    for k, pid in pools:
        if k == comp:
            return pid
    raise VMError("no pool for component instance %r" % comp)


def _loop_counter(frame, v) -> int:
    """The value of loop index *v* in the nearest frame above *frame* that
    runs node ``v.loop_node`` and holds the counter."""
    f = frame.parent if frame is not None else None
    while f is not None:
        if f.node == v.loop_node and v.loop_local in f.coro.frame_locals:
            return f.locals[f.coro.frame_locals.index(v.loop_local)]
        f = f.parent
    raise VMError("loop index %r is read by a `with` outside its loop" % v.loop_local)


def _busy_word(v, mask: int) -> int:
    """Busy variable *v*'s word of a pool's busy *mask* (busy_word)."""
    return (mask >> (SC.BUSY_WORD_BITS * v.busy_word)) & ((1 << v.width) - 1)


def _slots_read(x, out: List[int]) -> List[int]:
    """The object slots (``ExprRefField``) constraint IR *x* reads."""
    if isinstance(x, E.ExprRefField):
        out.append(x.index)
    elif dc.is_dataclass(x) and not isinstance(x, type):
        for f in dc.fields(x):
            v = getattr(x, f.name)
            for y in (v if isinstance(v, list) else (v,)):
                if dc.is_dataclass(y) and not isinstance(y, type):
                    _slots_read(y, out)
    return out


def _domain_value(val: int, v) -> int:
    """An object slot's 64-bit pattern as a value of *v*'s domain."""
    w = v.width if v.width and v.width > 0 else 32
    x = int(val) & ((1 << w) - 1)
    if v.signed and x >> (w - 1):
        x -= 1 << w
    return x


_OPS = {E.BinOp.Lt: "<", E.BinOp.LtE: "<=", E.BinOp.Gt: ">", E.BinOp.GtE: ">=",
        E.BinOp.Eq: "==", E.BinOp.NotEq: "!=", E.BinOp.Add: "+", E.BinOp.Sub: "-",
        E.BinOp.Mult: "*", E.BinOp.Div: "/", E.BinOp.Mod: "%", E.BinOp.And: "&&",
        E.BinOp.Or: "||", E.BinOp.BitAnd: "&", E.BinOp.BitOr: "|",
        E.BinOp.BitXor: "^", E.BinOp.LShift: "<<", E.BinOp.RShift: ">>"}


def describe(c, names: List[str]) -> str:
    """A constraint as PSS-like text, slots named by their tree path."""
    def ex(e) -> str:
        if isinstance(e, E.ExprRefField):
            return names[e.index] if 0 <= e.index < len(names) else "$%d" % e.index
        if isinstance(e, E.ExprConstant):
            return str(e.value)
        if isinstance(e, E.ExprBin):
            return "%s %s %s" % (ex(e.lhs), _OPS.get(e.op, e.op.name), ex(e.rhs))
        if isinstance(e, E.ExprUnary):
            return "%s%s" % ({"Not": "!", "USub": "-", "Invert": "~"}.get(
                e.op.name, e.op.name), ex(e.operand))
        if isinstance(e, E.ExprBool):
            j = " && " if e.op is E.BoolOp.And else " || "
            return "(" + j.join(ex(v) for v in e.values) + ")"
        if isinstance(e, (E.ExprIfExp, _IfExpP2)):
            return "(%s ? %s : %s)" % (ex(e.test), ex(e.body), ex(e.orelse))
        if isinstance(e, E.ExprCast):
            dt = e.target_type
            tn = getattr(dt, "name", None) or type(dt).__name__
            if type(dt).__name__ == "DataTypeInt" and tn != "bool":
                tn = "%s[%d]" % ("int" if dt.signed else "bit", dt.bits or 32)
            return "(%s)%s" % (tn, ex(e.value))
        if type(e).__name__ == "ExprIn":
            return "%s in %s" % (ex(e.value), ex(e.container))
        if isinstance(e, E.ExprCall) and isinstance(e.func, E.ExprAttribute):
            return "%s.%s()" % (ex(e.func.value), e.func.attr)   # l.size()
        return type(e).__name__
    def body(cs) -> str:
        return con(cs[0]) if len(cs) == 1 else "{ %s }" % "; ".join(con(x) for x in cs)

    def con(c) -> str:
        if isinstance(c, C.ConstraintExpr):
            return ex(c.expr)
        if isinstance(c, C.ConstraintSoft):
            return "soft " + ex(c.expr)
        if isinstance(c, C.ConstraintImplies):
            return "%s -> %s" % (ex(c.antecedent), body(c.body))
        if isinstance(c, C.ConstraintIfElse):
            s = "if (%s) %s" % (ex(c.cond), body(c.then_body))
            return s + (" else %s" % body(c.else_body) if c.else_body else "")
        if isinstance(c, C.ConstraintUnique):
            return "unique { %s }" % ", ".join(ex(x) for x in c.items)
        if isinstance(c, C.ConstraintForeach):
            return "foreach (%s[%s]) %s" % (ex(c.array), c.index_var, body(c.body))
        return type(c).__name__
    return con(c)
