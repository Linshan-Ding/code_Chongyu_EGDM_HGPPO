"""No algorithm, gate or experimental inputs may change with storage routing."""

import ast
import inspect

from pce2 import formal, panels, study


def test_only_witness_roots_differ():
    for original, adapter, label, new_root in (
        (
            panels.reference_score,
            formal.reference_score,
            'home/"references"',
            'home / "formal-references"',
        ),
        (
            study.design,
            formal.design,
            "home, folder, phase, panel, cases, policies",
            'home / "formal-sim" / panel, folder, phase, panel, cases, policies',
        ),
    ):
        src = inspect.getsource(original)
        assert src.count(label) == 1
        assert ast.dump(ast.parse(src.replace(label, new_root))) == ast.dump(
            ast.parse(inspect.getsource(adapter))
        )
        for name in original.__code__.co_names:
            if name in original.__globals__:
                assert original.__globals__[name] is adapter.__globals__[name]
