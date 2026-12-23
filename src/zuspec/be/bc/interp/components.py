"""
components.py -- the component tree at run time (P1.5).

The elaborated component tree (ir-core ``ScComponentTree``) is ONE object, the
*component object*: each instance a slot range (P1-D1). A frame runs in one
instance (``Frame.comp``) and its ``LD_COMP``/``ST_COMP`` slot ``k`` is the
component object's slot ``base(comp) + k``. The coroutine that constructs the
tree -- initial values, ``init_down`` top-down, ``init_up`` bottom-up -- runs
to completion before the entry action starts (LRM 20.1.3: before the root
action's ``pre_solve``).
"""

from typing import FrozenSet, List, Optional, Set

from .extern import Obj
from .heap import HEAP_CELL_COLL, HEAP_CELL_STR

#: A register group's handle slot (ir-core ``comp_tree.HANDLE``).
HANDLE = "$handle"

#: slot kinds whose value is a heap handle -> the heap cell kind
_HEAP_SLOTS = {"list": HEAP_CELL_COLL, "map": HEAP_CELL_COLL,
               "set": HEAP_CELL_COLL, "string": HEAP_CELL_STR}


class CompObj(Obj):
    """The component object of a tree with register groups: it notes which
    groups' handles have been written (``set_handle``, 21.14.4; ``placed``),
    so a check of an access decides "placed or not" on the handle, never on
    the address -- a group may be placed at address 0 (the ``unbound``
    sanitizer)."""

    def __init__(self, field_names, handles: FrozenSet[int]):
        super().__init__(field_names=field_names)
        self._handles = handles
        #: the ``$handle`` slots written since construction began
        self.placed: Set[int] = set()

    def set_field(self, index: int, value: int) -> None:
        self.values[index] = int(value)
        if index in self._handles:
            self.placed.add(index)


class CompTable:
    """The component object's layout, each instance's base, and the
    constructing coroutine."""

    def __init__(self, tree, init_coro: Optional[int]):
        self.names: List[str] = [f.name for f in sorted(tree.fields, key=lambda f: f.slot)]
        self.bases: List[int] = [i.base for i in tree.instances]
        self.paths: List[str] = [i.path for i in tree.instances]
        self.types: List[str] = [i.type_qname for i in tree.instances]
        #: the root component type; each slot's type descriptor (the
        #: lowering fills these; LAYOUT section)
        self.root: str = getattr(tree, "root", "")
        self.slot_types: List[dict] = []
        #: coroutine index constructing the tree, or None if nothing does
        self.init_coro = init_coro
        #: the tree has run_start/run_end blocks: coroutines init_coro + 1
        #: ($run_start) and + 2 ($run_end) run around a root action
        self.run_hooks: bool = False

    @property
    def run_start_coro(self) -> Optional[int]:
        return self.init_coro + 1 if self.run_hooks else None

    @property
    def run_end_coro(self) -> Optional[int]:
        return self.init_coro + 2 if self.run_hooks else None

    def new_obj(self) -> Obj:
        handles = frozenset(i for i, n in enumerate(self.names)
                            if n == HANDLE or n.endswith("." + HANDLE))
        if handles:
            return CompObj(self.names, handles)
        return Obj(field_names=self.names)

    def _heap_slots(self):
        """(slot, heap cell kind) of each slot that holds a heap handle."""
        for i, d in enumerate(self.slot_types):
            ck = _HEAP_SLOTS.get((d or {}).get("kind"))
            if ck is not None:
                yield i, ck

    def copy_obj(self, src: Obj, heap) -> Obj:
        """A private copy of tree *src* (host-abi.md "Scenario lifecycle"):
        its strings and collections are copied too, as a store to a slot
        frees the value it held."""
        obj = self.new_obj()
        obj.values = list(src.values)
        if isinstance(src, CompObj):
            obj.placed = set(src.placed)
        for i, ck in self._heap_slots():
            obj.values[i] = heap.copy(obj.values[i], ck)
        return obj

    def free_obj(self, obj: Obj, heap) -> None:
        """Free what tree *obj* (:meth:`copy_obj`) holds on the heap."""
        for i, ck in self._heap_slots():
            heap.free(obj.values[i], ck)
            obj.values[i] = 0

    def group_handle_slot(self, inst: int) -> Optional[int]:
        """The ``$handle`` slot of the register group register instance
        *inst* is in, or None (not known: no layout names)."""
        cache = self.__dict__.setdefault("_group_handle", {})
        if inst in cache:
            return cache[inst]
        slot = None
        if 0 <= inst < len(self.paths) and self.paths[inst]:
            group = self.paths[inst].rpartition(".")[0]
            name = f"{group}.{HANDLE}" if group else HANDLE
            try:
                slot = self.names.index(name)
            except ValueError:
                slot = None
        cache[inst] = slot
        return slot

    def base(self, comp: Optional[int]) -> int:
        return self.bases[comp] if comp is not None else 0
