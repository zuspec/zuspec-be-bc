"""
coverage.py -- sample an action's inline covergroups (F4.4).

An action with covergroups samples them once, when it completes: after its
``exec body`` and its activity (LRM 15.6). :func:`with_cov_sample`
marks that point in the coroutine with an ``ScExecBlock`` of kind
``cov_sample`` whose ``stmts`` are the ``CovergroupDef``s; :func:`lower_cov_sample`
lowers the marker to ordinary bytecode that evaluates each coverpoint (and
``iff``) into registers, stages them with ``ARG``, then one ``COV_SAMPLE covg, n`` per covergroup
(staged, as for CALL: an instruction has at most four inline arguments).

Bins, crosses and iff flags are data, not code: :func:`covg_doc` describes a
covergroup as JSON for the image's COVG section, read by the coverage service.
A bin value or ``with``/select expression it cannot describe is a lowering
error, never dropped.
"""
from __future__ import annotations

import copy
import dataclasses as dc
import warnings
from typing import List, Optional

from zuspec.ir.core import scenario as SC
from zuspec.ir.core import expr as E
from zuspec.ir.core.data_type import (DataTypeArray, DataTypeBundle, DataTypeClass,
                                       DataTypeStruct)

from ..model import Op
from .errors import LoweringError

#: the marker's ``ScExecBlock.kind``
COV_SAMPLE_KIND = "cov_sample"
#: the start-of-action marker for claimed resources' covergroups (5b2): not
#: the completion marker a ``return`` samples
COV_SAMPLE_START_KIND = "cov_sample_start"


def action_covergroups(coro, types) -> list:
    """The covergroups *coro*'s action samples (none if it has no type): its
    own, then those of each struct field (F4.9, 5c, LRM 18.6 Table 23: a
    struct's covergroups are sampled with the action that holds it)."""
    t = (types or {}).get(coro.action_type) if coro.action_type else None
    cgs = list(getattr(t, "covergroups", None) or [])
    if t is not None:
        cgs += _struct_covergroups(t, coro.action_type, (), types or {})
        cgs += _flow_covergroups(t, coro.action_type, types or {})
    return cgs


def claim_covergroups(coro, types) -> list:
    """The covergroups of the resource objects *coro*'s action locks or
    shares (5b2), sampled when the action starts. LRM 18.6 Table 23 samples
    them before the first action that references them; bc keeps no
    per-instance state, so each claimer samples its claim."""
    t = (types or {}).get(coro.action_type) if coro.action_type else None
    if t is None:
        return []
    return _flow_covergroups(t, coro.action_type, types or {}, ("Lock", "Share"))


def _flow_covergroups(t, owner: str, types, kinds=("Output",)) -> list:
    """The covergroups of *t*'s flow-object fields of *kinds* (5b, LRM 18.6
    Table 23: an output's are sampled when the outputting action completes),
    each re-rooted at its field (``self.v`` -> ``self.o.v``, or ``self.o[1].v``
    for an element of an array) and named by it (``pss_top::W::o.cs``); the
    covergroups of its struct fields come with it."""
    out = []
    for f in getattr(t, "fields", None) or []:
        if getattr(getattr(f, "kind", None), "name", None) not in kinds:
            continue
        ft, paths = _flow_type(f.datatype, types), [(f.name,)]
        if ft is None and isinstance(f.datatype, DataTypeArray):
            ft = _flow_type(f.datatype.element_type, types)
            paths = [(f.name, i) for i in range(max(f.datatype.size, 0))]
        if ft is None:
            continue
        for fpath in paths:
            for cg in getattr(ft, "covergroups", None) or []:
                c = _rebase(copy.deepcopy(cg), fpath)
                inst = cg.instance_name or cg.name
                c.type_name = cg.type_name or f"{cg.parent or ft.name}::{inst}"
                c.instance_name = f"{_path_name(fpath)}.{inst}"
                c.parent = owner
                # 5b3: a per_instance one is collected per pool
                c.flow_ref = _path_name(fpath)
                out.append(c)
            out += _struct_covergroups(ft, owner, fpath, types)
    return out


def _flow_type(dt, types):
    """*dt* (or the type it names) when it is a flow object type, else None."""
    if getattr(dt, "flow_kind", None) is None:
        dt = types.get(getattr(dt, "name", None) or "")
    return dt if getattr(dt, "flow_kind", None) is not None else None


def _path_name(path: tuple) -> str:
    """``("o", 1, "s")`` -> ``o[1].s``."""
    out = ""
    for p in path:
        out += f"[{p}]" if isinstance(p, int) else (f".{p}" if out else p)
    return out


#: field kinds that refer to a flow or resource object, not hold a struct
_FLOW_KINDS = ("Input", "Output", "Lock", "Share")


def _struct_covergroups(t, owner: str, path: tuple, types, depth: int = 0) -> list:
    """The covergroups of the struct fields of *t* (recursively), ``rand``
    or not (5c, LRM 18.6 Table 23: a data structure's are sampled with the
    context that holds it), each re-rooted at its field (``self.v`` ->
    ``self.s.v``) and named by its place in *owner* (``pss_top::A::s.cg``);
    a covergroup declared inline in struct ``S`` is reported as type
    ``S::cg``. Flow and resource object fields are left to
    ``_flow_covergroups``."""
    out = []
    if depth > 8:
        return out
    for f in getattr(t, "fields", None) or []:
        if getattr(getattr(f, "kind", None), "name", None) in _FLOW_KINDS:
            continue
        st = f.datatype
        if not _is_struct(st):
            st = types.get(getattr(f, "type_qname", None) or "")
            if not _is_struct(st):
                continue
        if getattr(st, "flow_kind", None) is not None:
            continue
        fpath = path + (f.name,)
        for cg in getattr(st, "covergroups", None) or []:
            c = _rebase(copy.deepcopy(cg), fpath)
            inst = cg.instance_name or cg.name
            c.type_name = cg.type_name or f"{cg.parent or st.name}::{inst}"
            c.instance_name = f"{_path_name(fpath)}.{inst}"
            c.parent = owner
            out.append(c)
        out += _struct_covergroups(st, owner, fpath, types, depth + 1)
    return out


def _is_struct(t) -> bool:
    """A plain struct: not an action, component or bundle (an action handle's
    covergroups are sampled by its own traversal)."""
    return (isinstance(t, DataTypeStruct)
            and not isinstance(t, (DataTypeClass, DataTypeBundle)))


def _rebase(node, path: tuple):
    """*node* with each ``self`` replaced by ``self.<path>`` (an int in
    *path* is an index: ``self.o[1]``)."""
    if isinstance(node, E.TypeExprRefSelf):
        e = node
        for name in path:
            e = (E.ExprSubscript(value=e, slice=E.ExprConstant(value=name))
                 if isinstance(name, int) else E.ExprAttribute(value=e, attr=name))
        return e
    if isinstance(node, list):
        return [_rebase(n, path) for n in node]
    if dc.is_dataclass(node) and not isinstance(node, type):
        for f in dc.fields(node):
            if f.name == "loc":
                continue
            v = getattr(node, f.name)
            if isinstance(v, list) or dc.is_dataclass(v):
                setattr(node, f.name, _rebase(v, path))
    return node


def with_cov_sample(coro, types):
    """*coro* with a ``cov_sample`` marker at its sampling point, when its
    action has covergroups: at the end, when the action completes (LRM 15.6),
    after ``exec body`` and after an activity lowered inline. A ``return`` in
    ``exec body`` samples before it leaves (procedural.py, ``StmtReturn``).
    Its claimed resources' covergroups are sampled when it starts, once the
    solve has picked them."""
    cgs = action_covergroups(coro, types)
    start = claim_covergroups(coro, types)
    if not cgs and not start:
        return coro
    body = list(coro.body)
    if cgs:
        body = body + [SC.ScExecBlock(kind=COV_SAMPLE_KIND, stmts=cgs)]
    if start:
        # after the solve that picks the claimed instances, before exec body
        at = 0
        while at < len(body) and (isinstance(body[at], SC.ScSolveProblem) or (
                isinstance(body[at], SC.ScExecBlock)
                and body[at].kind in ("init", "pre_solve", "post_solve"))):
            at += 1
        body.insert(at, SC.ScExecBlock(kind=COV_SAMPLE_START_KIND, stmts=start))
    return dc.replace(coro, body=body)


def lower_cov_sample(ctx, s) -> None:
    """Lower a ``cov_sample`` marker: per covergroup, its coverpoint values
    and iff flags into registers, then ``COV_SAMPLE``."""
    from .procedural import assign_convert, ev, truth
    from .types import from_datatype
    lw = ctx.lowerer
    for cg in s.stmts:
        regs: List[int] = []
        widths = []
        for cp in cg.coverpoints:
            if cp.target is None:
                raise LoweringError(f"coverpoint {cp.name!r} has no expression",
                                    loc=cp.loc)
            r, t = ev(ctx, cp.target)
            if cp.data_type is not None:
                # 15.3.1 b-c: the value is converted to the declared type,
                # which the bins and automatic bins then range over
                want = from_datatype(cp.data_type)
                r, t = assign_convert(ctx, r, t, want), want
            regs.append(r)
            widths.append((t.width, bool(t.signed),
                           t.items if t.kind == "enum" else None))
            if cp.iff is not None:
                regs.append(truth(ctx, *ev(ctx, cp.iff)))
        for cr in cg.crosses:
            if cr.iff is not None:
                regs.append(truth(ctx, *ev(ctx, cr.iff)))
        cid = covg_id(lw, ctx.coro_name, cg, widths)
        for i, r in enumerate(regs):
            ctx.emit(Op.ARG, (r, i), src_ref=ctx.cur_src_ref)
        ctx.emit(Op.COV_SAMPLE, (cid, len(regs)), src_ref=ctx.cur_src_ref)


def covg_id(lw, coro_name: str, cg, widths) -> int:
    """*cg*'s index in ``lw.covgs`` (the COVG section), added on first use."""
    name = f"{cg.parent}::{cg.instance_name or cg.name}" if cg.parent else cg.name
    for i, d in enumerate(lw.covgs):
        if d["name"] == name:
            return i
    lw.covgs.append(covg_doc(cg, name, widths))
    return len(lw.covgs) - 1


def per_instance_covgs(covgs: List[dict], trees) -> None:
    """Add to *covgs* one per-instance collection (LRM 18.7.2) for each
    ``per_instance`` covergroup at each node of *trees* reached by a
    contiguous path of named handles (no anonymous ``#k`` step): named
    ``<root>.<path>.<instance>`` (Ex 185's ``entry.a1.cg``), with ``type``
    the per-type collection it rolls up into and ``at`` where the VM sends
    the samples. A node's action body is shared by every node of its type,
    so its ``COV_SAMPLE`` names the per-type id and the VM redirects it by
    the frame's node; anonymous traversals stay per type."""
    base = [(i, d) for i, d in enumerate(covgs)
            if (d.get("options") or {}).get("per_instance") and "at" not in d
            and "pool_at" not in d]
    flows = [(i, d) for i, d in base if "flow" in d]
    base = [(i, d) for i, d in base if "flow" not in d]
    by_name = {d["name"]: d for d in covgs}
    for t in trees:
        root = t.nodes[0].type_qname
        rname = root.rpartition("::")[2]
        for n in t.nodes:
            for i, d in base if "#" not in n.path else ():
                owner = d["name"][:-len(d["instance"]) - 2]
                if owner != n.type_qname:
                    continue
                inst = dict(d, name=".".join(p for p in (rname, n.path, d["instance"]) if p),
                            type=d["name"], at={"root": root, "node": n.id, "of": i})
                covgs.append(inst)
            for i, d in flows:
                # 5b3 (LRM 18.7.1, Ex 184): a flow or resource object's
                # collection is its pool's (``pss_top.b1_p.cs``), whichever
                # action outputs or claims it; ``pool_at`` lists the (root,
                # node, component instance or None: any, per-type id) whose
                # samples the VM sends there
                if d["name"][:-len(d["instance"]) - 2] != n.type_qname:
                    continue
                pools = n.cov_pools.get(d["flow"]) or ()
                for k, path in pools:
                    name = "%s.%s" % (path, d["instance"][len(d["flow"]) + 1:])
                    inst = by_name.get(name)
                    if inst is None:
                        inst = {x: v for x, v in d.items() if x != "flow"}
                        inst.update(name=name, type=d.get("type", d["name"]), pool_at=[])
                        covgs.append(inst)
                        by_name[name] = inst
                    inst["pool_at"].append([root, n.id, k if len(pools) > 1 else None, i])


def covg_doc(cg, name: str, widths) -> dict:
    """*cg* as plain JSON data: coverpoints (width, signedness, iff, bins, and
    ``items`` [[name, value], ...] for an enum) and crosses (coverpoints, iff,
    select bins)."""
    cps = []
    for cp, (w, sg, items) in zip(cg.coverpoints, widths):
        d = {"name": cp.name, "width": w, "signed": sg,
             "iff": cp.iff is not None,
             "bins": [_resolve(cp, _bin_doc(cp.name, b), b, w, sg, items)
                      for b in cp.bins]}
        if items:
            d["items"] = [list(i) for i in items]
        if getattr(cp, "detect_overlap", False):
            _warn_overlaps(cp, d["bins"], w, sg)
        _options(d, cp, ("at_least", "weight", "goal", "auto_bin_max", "comment"))
        cps.append(d)
    crosses = [_options({"name": cr.name, "coverpoints": list(cr.coverpoints),
                         "iff": cr.iff is not None,
                         "bins": [_at({"name": b.name, "kind": b.kind.name.lower(),
                                       "select": _expr_doc(b.select, b.loc)}, b)
                                  for b in cr.bins]},
                        cr, ("at_least", "weight", "goal", "comment"))
               for cr in cg.crosses]
    doc = {"name": name, "instance": cg.instance_name or cg.name,
           "coverpoints": cps, "crosses": crosses}
    if getattr(cg, "options", None) is not None:
        _options(doc, cg.options, ("name", "at_least", "weight", "goal",
                                   "auto_bin_max", "per_instance", "comment"))
    # An instance of a covergroup type: ``name`` stays the instance's own
    # (``A::cx``), ``type`` is what a report sums the instances under.
    if getattr(cg, "type_name", None):
        doc["type"] = cg.type_name
    if getattr(cg, "flow_ref", None) and (doc.get("options") or {}).get("per_instance"):
        doc["flow"] = cg.flow_ref
    return doc


def _options(d: dict, obj, keys) -> dict:
    """*d* with ``options``: those of *keys* whose value on *obj* (a
    dataclass) differs from the default (none: no ``options`` key)."""
    defaults = {f.name: f.default for f in dc.fields(obj)}
    opts = {k: getattr(obj, k) for k in keys
            if k in defaults and getattr(obj, k) != defaults[k]}
    if opts:
        d["options"] = opts
    return d


def _bin_doc(cp_name: str, b) -> dict:
    vals = []
    for v in b.values:
        if isinstance(v, E.ExprRange):
            vals.append([_const(v.lower, cp_name, b), _const(v.upper, cp_name, b)])
        else:
            vals.append(_const(v, cp_name, b))
    d = {"name": b.name, "kind": ("default" if b.is_default else b.kind.name.lower()),
         "values": vals, "array": bool(b.array)}
    if b.array_size is not None:
        d["size"] = _const(b.array_size, cp_name, b)
    if b.with_expr is not None:
        d["with"] = _expr_doc(b.with_expr, b.loc)
    return _at(d, b)


class CoverageWarning(UserWarning):
    """A covergroup the LRM says a tool warns about (LRM 19.6:
    ``option.detect_overlap``; 18.3.7: a bin value the coverpoint's type
    cannot hold); the text starts ``file:line: ``."""


def _domain(w: int, sg: bool):
    return ((-(1 << (w - 1)), (1 << (w - 1)) - 1) if sg and w > 0
            else (0, (1 << w) - 1))


def _where(b) -> str:
    return ("%s:%s: " % (getattr(b.loc, "file", None) or "<unknown>", b.loc.line)
            if getattr(b.loc, "line", None) else "")


def _resolve(cp, d: dict, b, w: int, sg: bool, items) -> dict:
    """*d* (a bin's doc) with its values resolved against the coverpoint's
    type (LRM 18.3.7, Ex 180): a value the type cannot hold is warned about
    (``CoverageWarning``) and left out; a range that holds some values the
    type can is cut to them. A bin with values left with none is marked
    ``empty`` (an empty ``values`` list alone means the whole domain)."""
    if items or w <= 0 or not d["values"]:
        return d
    lo, hi = _domain(w, sg)
    kept = []
    for v in d["values"]:
        a, z = v if isinstance(v, list) else (v, v)
        if not all(x is None or isinstance(x, int) for x in (a, z)):
            kept.append(v)
            continue
        ca = lo if a is None else a
        cz = hi if z is None else z
        if lo <= ca and cz <= hi:
            kept.append(v)
            continue
        text = a if not isinstance(v, list) else "%s..%s" % (
            "" if a is None else a, "" if z is None else z)
        na, nz = max(ca, lo), min(cz, hi)
        if not isinstance(v, list) or na > nz:
            then = "left out"
        else:
            v = [None if a is None else na, None if z is None else nz]
            kept.append(v)
            then = "cut to %d..%d" % (na, nz)
        warnings.warn(CoverageWarning(
            "%scoverpoint %r: bins %r value %s is outside the coverpoint's "
            "type (%s, %d..%d); %s" % (_where(b), cp.name, b.name, text,
                                       "int[%d]" % w if sg else "bit[%d]" % w,
                                       lo, hi, then)), stacklevel=3)
    d["values"] = kept
    if not kept:
        d["empty"] = True
    return d


def _warn_overlaps(cp, docs: List[dict], w: int, sg: bool) -> None:
    """With ``option.detect_overlap`` (LRM 19.6), a warning for each pair of
    ``bins`` declarations of *cp* whose range lists share a value, located
    at the later one. ``ignore_bins``/``illegal_bins`` are left out: they
    overlap ``bins`` on purpose, to take values out of them."""
    lo, hi = _domain(w, sg)
    seen = []
    for b, d in zip(cp.bins, docs):
        if d["kind"] != "bins" or d.get("empty"):
            continue
        rs = []
        for v in d["values"] or [[None, None]]:
            a, z = v if isinstance(v, list) else (v, v)
            rs.append((lo if a is None else a, hi if z is None else z))
        for name, prev in seen:
            common = [(max(a, c), min(z, e)) for a, z in rs for c, e in prev
                      if max(a, c) <= min(z, e)]
            if common:
                a, z = min(common)
                where = _where(b)
                warnings.warn(CoverageWarning(
                    "%scoverpoint %r: bins %r overlaps bins %r (value %s) "
                    "(option.detect_overlap)"
                    % (where, cp.name, b.name, name,
                       a if a == z else "%d..%d" % (a, z))), stacklevel=2)
        seen.append((b.name, rs))


def _at(d: dict, b) -> dict:
    """An illegal bin's doc with its source ``file`` and ``line``: where a
    hit on it is reported (``cov.covergroup.illegal_hits``)."""
    if d["kind"] == "illegal" and getattr(b.loc, "line", None):
        d["file"] = getattr(b.loc, "file", None) or ""
        d["line"] = int(b.loc.line)
    return d


def _const(e, cp_name: str, b) -> Optional[int]:
    """A bin bound as an int (None: an open end)."""
    if e is None:
        return None
    v = _fold(e)
    if v is None:
        raise LoweringError(f"coverpoint {cp_name!r} bin {b.name!r}: value is not "
                            f"a constant bc can describe yet", loc=b.loc)
    return v


def _fold(e) -> Optional[int]:
    if isinstance(e, E.ExprConstant) and isinstance(e.value, (int, bool)):
        return int(e.value)
    if isinstance(e, E.ExprUnary) and e.op.name in ("USub", "Neg"):
        v = _fold(e.operand)
        return None if v is None else -v
    return None


def _expr_doc(e, loc) -> Optional[dict]:
    """A ``with`` filter or cross select as a small JSON tree: ``{"c": v}``,
    ``{"ref": name}`` (a coverpoint, or ``item``), ``{"op", "args"}``."""
    if e is None:
        return None
    v = _fold(e)
    if v is not None:
        return {"c": v}
    if isinstance(e, E.ExprAttribute) and type(e.value).__name__ == "TypeExprRefSelf":
        return {"ref": e.attr}
    for cls in ("ExprRefLocal", "ExprRefUnresolved", "ExprRefParam"):
        if type(e).__name__ == cls and isinstance(getattr(e, "name", None), str):
            return {"ref": e.name}
    if isinstance(e, E.ExprBin):
        return {"op": e.op.name, "args": [_expr_doc(e.lhs, loc), _expr_doc(e.rhs, loc)]}
    if isinstance(e, E.ExprUnary):
        return {"op": e.op.name, "args": [_expr_doc(e.operand, loc)]}
    if isinstance(e, E.ExprBool):
        return {"op": e.op.name, "args": [_expr_doc(x, loc) for x in e.values]}
    if isinstance(e, E.ExprCompare) and len(e.ops) == 1:
        return {"op": e.ops[0].name,
                "args": [_expr_doc(e.left, loc), _expr_doc(e.comparators[0], loc)]}
    raise LoweringError(f"covergroup expression {type(e).__name__} is not "
                        f"supported on bc yet", loc=loc)
