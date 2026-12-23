"""A host's typed API tells an address from an opaque handle; the model does
not (docs/spec/zbc-format.md, ENTRY ``sig``)."""
import pytest

from zuspec.be.bc.lower.types import CHANDLE, from_datatype
from zuspec.ir.core.data_type import DataTypeChandle


@pytest.mark.parametrize("name,addr", [
    (None, False), ("my_h_t", False), ("addr_handle_t", True),
    ("addr_reg_pkg::addr_handle_t", True)])
def test_an_address_handle_is_marked_for_the_host_only(name, addr):
    t = from_datatype(DataTypeChandle(name=name))
    assert t == CHANDLE and hash(t) == hash(CHANDLE)
    assert t.descriptor() == {"kind": "chandle", "width": 64, "signed": False}
    assert t.api_descriptor() == {**t.descriptor(), **({"addr": True} if addr else {})}
