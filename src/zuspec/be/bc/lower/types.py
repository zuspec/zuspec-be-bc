"""
types.py -- the static types procedural lowering computes (LRM 8.7).

Registers are 64 bits wide and untyped. The *lowering* knows every value's PSS
type and keeps each register **canonical** for it: an N-bit signed value is held
sign-extended to 64 bits, an unsigned one zero-extended, a ``bool`` as 0/1. With
that invariant the 64-bit ADD/SUB/MUL/AND/OR/XOR/SHL are correct once their
result is re-normalized to the expression's type, and only compare, divide,
modulus and right shift need signed variants -- which :mod:`.procedural` builds
from the existing opcodes, so the ISA (and the native engine that mirrors it)
does not change.

Widths above 64 bits cannot be held and are rejected, never truncated silently.

A ``struct`` is not a register value: it is a :class:`StructT`, a list of
scalar leaves laid out by ir-core's ``pss_lower.layout`` (the same layout the
action object uses), and procedural code moves it leaf by leaf.
"""

import dataclasses as dc
from typing import Optional, Tuple

from .errors import LoweringError


#: the heap collection kinds of :attr:`T.kind` (spec/heap.md)
COLLECTIONS = ("list", "map", "set")


@dc.dataclass(frozen=True)
class T:
    width: int
    signed: bool
    kind: str = "int"              # int | bool | enum | string | chandle | exec | opaque | float | compref
    items: Optional[Tuple[Tuple[str, int], ...]] = None  # enum: (name, value)
    name: Optional[str] = None
    elem: Optional["T"] = None     # list/set: the element type; map: the value type (F6.10a)
    key: Optional["T"] = None      # map: the key type (F6.10b)
    reg_size: Optional[int] = None # compref to `reg_sized_c<SZ>`: SZ (any register that wide)
    #: a chandle declared ``addr_handle_t``. The same type to the model; only
    #: a host's typed API tells an address from an opaque handle.
    addr: bool = dc.field(default=False, compare=False)

    @property
    def is_bool(self) -> bool:
        return self.kind == "bool"

    @property
    def is_float(self) -> bool:
        """float32/float64 (F6.6): the register holds binary64 bits."""
        return self.kind == "float"

    def as_int(self) -> "T":
        """The integer type arithmetic sees (an enum is its value; bool is bit)."""
        if self.kind in ("int", "string", "float"):
            return self
        return T(self.width, self.signed)

    def descriptor(self) -> dict:
        """What the runtime formatter needs to print a value of this type."""
        d = {"kind": self.kind, "width": self.width, "signed": self.signed}
        if self.items is not None:
            d["items"] = [list(i) for i in self.items]
            if self.kind == "enum" and self.name:
                d["enum"] = self.name     # its type, for a host's typed API
        return d

    def api_descriptor(self) -> dict:
        """:meth:`descriptor`, with what only a host's typed API needs:
        ``"addr": True`` for an ``addr_handle_t``, which a plain ``chandle``
        does not have."""
        d = self.descriptor()
        if self.addr:
            d["addr"] = True
        return d


@dc.dataclass(frozen=True)
class StructT:
    """A struct value's type: its scalar leaves, in layout order.

    Two struct values are compatible when their leaves are: the front end has
    already checked that they are the same struct type (LRM 8.5.3).
    """
    leaves: Tuple[Tuple[Tuple[str, ...], T], ...]
    name: Optional[str] = None
    #: the names of the struct types it derives from, nearest first (8.3)
    bases: Tuple[str, ...] = dc.field(default=(), compare=False)

    kind = "struct"
    is_bool = False
    signed = False

    def as_int(self):
        raise LoweringError(f"struct {self.name or ''} used where a scalar is needed")

    def sub(self, attr: str):
        """The type of field *attr*: a scalar ``T`` or a nested ``StructT``,
        with the index of its first leaf; None if there is no such field."""
        idx = [i for i, (p, _) in enumerate(self.leaves) if p[0] == attr]
        if not idx:
            return None
        if len(idx) == 1 and len(self.leaves[idx[0]][0]) == 1:
            return self.leaves[idx[0]][1], idx[0]
        return StructT(tuple((p[1:], t) for p, t in
                             (self.leaves[i] for i in idx))), idx[0]

    def descriptor(self) -> dict:
        raise LoweringError(f"struct {self.name or ''} cannot be formatted by message()")

    api_descriptor = descriptor


BOOL = T(1, False, "bool")
I32 = T(32, True)
U64 = T(64, False)
STRING = T(64, False, "string")
CHANDLE = T(64, False, "chandle")
ADDR_HANDLE = T(64, False, "chandle", addr=True)     # equal to CHANDLE
#: a null component reference (F6.8b); kind "compref" values are instance numbers
NULL_REF = 0xFFFFFFFF
FLOAT32 = T(32, True, "float")
FLOAT64 = T(64, True, "float")
#: ``executor()``'s value (24.6.2.5): an EXEC row id, 0xFFFFFFFF = null (F5.4c)
EXEC = T(32, False, "exec")


def literal_type(v, width: int = 0, signed=None) -> T:
    """Table 21, from ir-core's ``int_literal_type``: an unsized decimal
    constant is int[N] and an unsized hex or binary one bit[N], N minimal but
    >= 32; a sized one (``8'hFF``) is its size. *width* and *signed* are the
    ``ExprConstant``'s. A value that fits only as unsigned 64 bits
    (``18446744073709551615``) is typed ``bit[64]``: the ``int[65]`` the LRM
    gives it cannot be held, and every legal use of it truncates to 64 bits
    anyway.
    """
    if isinstance(v, bool):
        return BOOL
    if isinstance(v, float):
        return FLOAT64
    from zuspec.ir.core.expr import ExprConstant, int_literal_type
    w, s = int_literal_type(ExprConstant(value=v, width=width, signed=signed))
    if w > 64:
        raise LoweringError(f"constant {v} needs more than 64 bits; bc holds 64")
    return I32 if (w, s) == (32, True) else T(w, s)


def from_datatype(dt) -> T:
    """The :class:`T` of a Layer-0 ``DataType``."""
    cn = type(dt).__name__
    if cn == "DataTypeInt":
        if getattr(dt, "name", None) == "bool":
            return BOOL
        bits = getattr(dt, "bits", None)
        if bits is None or bits <= 0:
            bits = 32
        if bits > 64:
            raise LoweringError(f"bit width {bits} exceeds the 64 bits bc holds")
        return T(bits, bool(getattr(dt, "signed", False)))
    if cn == "DataTypeEnum":
        items = tuple((k, int(v)) for k, v in (getattr(dt, "items", {}) or {}).items())
        return T(32, True, "enum", items, getattr(dt, "name", None))
    if cn == "DataTypeString":
        return STRING
    if cn == "DataTypeRef":
        # A type nothing resolves: a struct template's parameter (``TRAIT
        # trait`` in ``addr_region_s<TRAIT>``), since pssc does not specialize
        # struct templates yet. It holds one opaque slot, which a struct copy
        # moves; reading or writing it is refused where it happens.
        return T(64, False, "opaque", name=getattr(dt, "ref_name", None))
    if cn == "DataTypeFloat":
        return FLOAT32 if getattr(dt, "bits", 64) == 32 else FLOAT64
    if cn == "DataTypeEntityRef":
        # `ref C` (F6.8b): the referenced instance's number from the frame's
        # instance (procedural ``CompCtx.inst``); null is NULL_REF.
        tgt = dt.target
        return T(32, False, "compref",
                 name=getattr(tgt, "ref_name", None) or getattr(tgt, "name", None),
                 reg_size=getattr(dt, "size_bits", None))
    if cn == "DataTypeComponent":
        # A variable of a component type holds an executor handle
        # (``my_exec_c ex = executor();``, 24.6.2.5): EXEC's value, an EXEC
        # row id, with the type it was declared as. A call through it is
        # dispatched over the executor instances of that type.
        return T(32, False, "exec", name=getattr(dt, "name", None))
    if cn == "DataTypeChandle":
        # addr_handle_t (21.13.3): bc models only transparent address spaces,
        # where a handle is its address (bc procedural gaps B-D6). The front
        # end names a chandle by the typedef it was declared with.
        name = (getattr(dt, "name", None) or "").rpartition("::")[2]
        return ADDR_HANDLE if name == "addr_handle_t" else CHANDLE
    if cn in ("DataTypeList", "DataTypeSet", "DataTypeMap"):
        # a heap handle (spec/heap.md; 0 = the empty collection); keys,
        # elements and values may be scalars, strings or collections,
        # which the outer one owns (F6.10c3; structs: F6.10c)
        kind = {"DataTypeList": "list", "DataTypeSet": "set", "DataTypeMap": "map"}[cn]
        parts = []
        for f in (("key_type", "value_type") if kind == "map" else ("element_type",)):
            et = getattr(dt, f, None)
            try:
                el = (None if et is None else value_type(et)
                      if f != "key_type" else from_datatype(et))
            except LoweringError:
                el = None
            # a collection key is held by value, compared by contents (3h3)
            ok = ("int", "bool", "enum", "string", "compref") + COLLECTIONS
            if isinstance(el, StructT):
                # held by value as a nested heap list of its leaves, one int
                # cell each (3h2): a string or collection leaf would need a
                # cell of its own kind
                bad = [p for p, t in el.leaves
                       if t.kind not in ("int", "bool", "enum", "float")]
                if bad:
                    raise LoweringError(
                        f"{kind}s of struct {el.name or ''} with a string or "
                        f"collection field ({'.'.join(bad[0])}) are not "
                        f"supported by bc yet")
            elif el is None or el.kind not in ok:
                what = getattr(el, "kind", None) or type(et).__name__.replace("DataType", "").lower()
                raise LoweringError(f"{kind}s of {what} "
                                    f"are not supported by bc yet")
            parts.append(el)
        return T(64, False, kind, elem=parts[-1],
                 key=parts[0] if kind == "map" else None)
    raise LoweringError(f"type {cn} ({getattr(dt, 'name', '')}) is not supported "
                        f"by bc procedural code")


def value_type(dt, types=None):
    """The type of a value of Layer-0 type *dt*: :class:`StructT` for a
    plain-data struct or a fixed-size data array (its fields are its indices,
    F6.1a), else :func:`from_datatype` (a collection is a heap handle)."""
    from zuspec.ir.core.xf.pss_lower import layout
    if not (layout.is_struct(dt, types) or layout.is_array(dt, types)):
        return from_datatype(dt)
    st = layout.resolve(dt, types)
    leaves = []
    for leaf in layout.value_leaves(st, types):
        try:
            # a collection leaf is a heap handle the struct owns (F6.10c1)
            leaves.append((leaf.path, from_datatype(leaf.datatype)))
        except LoweringError as e:
            raise LoweringError(f"struct {getattr(st, 'name', '')!s} field "
                                f"{leaf.name}: {e}")
    bases, b = [], getattr(st, "super", None)
    while b is not None and len(bases) < 64:
        b = layout.resolve(b, types)
        bases.append(getattr(b, "name", None))
        b = getattr(b, "super", None)
    return StructT(tuple(leaves), getattr(st, "name", None), tuple(bases))


def merge(a: T, b: T) -> T:
    """Table 22 for two integer operands: the larger size; signed iff both are.
    With a float operand (8.7.1), the wider float."""
    if a.is_float or b.is_float:
        return FLOAT64 if 64 in (t.width for t in (a, b) if t.is_float) else FLOAT32
    a, b = a.as_int(), b.as_int()
    return T(max(a.width, b.width), a.signed and b.signed)
