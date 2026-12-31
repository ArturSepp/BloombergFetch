"""Compare NumPy docstrings with signatures for the declared public functions.

Only the package export list is inspected. No Bloomberg request is made.
"""

import inspect
import re
import pytest

import bbg_fetch


@pytest.mark.parametrize("name", [name for name in bbg_fetch.__all__
                                  if inspect.isfunction(getattr(bbg_fetch, name))])
def test_public_function_contract(name: str) -> None:
    """Require exact parameter coverage and a return contract for each result."""
    function = getattr(bbg_fetch, name)
    doc = inspect.getdoc(function)
    assert doc, name
    signature = inspect.signature(function)
    sections = re.split(r"^([A-Za-z][A-Za-z ]*)\n-+\s*$", doc, flags=re.MULTILINE)
    bodies = dict(zip(sections[1::2], sections[2::2]))
    if signature.parameters:
        assert "Parameters" in bodies, name
    documented = {
        parameter.strip().lstrip("*")
        for line in bodies.get("Parameters", "").splitlines()
        if line and not line[0].isspace() and " : " in line
        for parameter in line.split(" : ", 1)[0].split(",")
    }
    assert documented == set(signature.parameters), name
    if signature.return_annotation not in (None, "None"):
        assert bodies.get("Returns", "").strip(), name
