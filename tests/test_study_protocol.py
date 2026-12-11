"""Protocol lock: hashes, amendments and the refusal of unapproved confirmatory work."""

import pytest

from rhca.study import protocol
from rhca.study.protocol import ProtocolError


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """A small repository tree that stands in for the locked material."""
    for name, text in {
        "rhca/a.py": "A = 1\n",
        "rhca/sub/b.py": "B = 2\n",
        "configs/study.yaml": "budget: 1\n",
        "configs/prompts/task.md": "task\n",
        "requirements.txt": "numpy==2.5.3\n",
        "docs/protocol.md": "# Protocol\n",
        "tests/test_x.py": "not covered\n",
        "rhca/__pycache__/a.cpython-313.pyc": "ignored",
    }.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf8")
    monkeypatch.setattr(protocol, "ROOT", tmp_path)
    monkeypatch.setattr(protocol, "LOCK", tmp_path / "protocol.lock.json")
    return tmp_path


def test_the_lock_covers_source_configuration_dependencies_and_protocol(tree):
    assert list(protocol.source_files()) == [
        "configs/prompts/task.md", "configs/study.yaml", "docs/protocol.md", "requirements.txt",
        "rhca/a.py", "rhca/sub/b.py"]
    before = protocol.source_hash()
    (tree / "tests/test_x.py").write_text("changed\n")
    assert protocol.source_hash() == before
    (tree / "configs/prompts/task.md").write_text("another task\n")
    assert protocol.source_hash() != before


def test_confirmatory_work_needs_the_lock_and_an_unchanged_source(tree):
    with pytest.raises(ProtocolError, match="needs the protocol lock"):
        protocol.require_lock()
    assert protocol.state() == {"locked": False, "source_sha256": protocol.source_hash()}
    record = protocol.lock()
    assert record["lock_hash"] == protocol.source_hash() and record["amendments"] == []
    assert protocol.require_lock()["lock_hash"] == record["lock_hash"]
    with pytest.raises(ProtocolError, match="amend"):
        protocol.lock()
    (tree / "rhca/a.py").write_text("A = 3\n")
    with pytest.raises(ProtocolError, match="rhca/a.py"):
        protocol.require_lock()
    assert protocol.state()["source_is_approved"] is False
    # Restoring the file restores the approval.
    (tree / "rhca/a.py").write_text("A = 1\n")
    assert protocol.require_lock()["lock_hash"] == record["lock_hash"]


def test_an_amendment_approves_a_change_and_keeps_the_lock_hash(tree):
    record = protocol.lock()
    with pytest.raises(ProtocolError, match="nothing to amend"):
        protocol.amend("a reason that is long enough to be accepted")
    (tree / "rhca/a.py").write_text("A = 3\n")
    (tree / "rhca/sub/b.py").unlink()
    (tree / "rhca/c.py").write_text("C = 4\n")
    with pytest.raises(ProtocolError, match="reason"):
        protocol.amend("too short")
    amended = protocol.amend("Fix of an off-by-one error in the report tables; no effect on design runs.")
    assert amended["lock_hash"] == record["lock_hash"]
    changed = amended["amendments"][0]["changed"]
    assert set(changed) == {"rhca/a.py", "rhca/sub/b.py", "rhca/c.py"} and changed["rhca/sub/b.py"] is None
    assert protocol.require_lock()["lock_hash"] == record["lock_hash"]
    state = protocol.state()
    assert state["source_is_approved"] and state["approved_source_sha256"] == protocol.source_hash()
    assert state["amendments"][0]["files"] == ["rhca/a.py", "rhca/c.py", "rhca/sub/b.py"]
    # A further change is again refused until it is amended.
    (tree / "configs/study.yaml").write_text("budget: 2\n")
    with pytest.raises(ProtocolError, match="configs/study.yaml"):
        protocol.require_lock()
    protocol.amend("Second amendment: the budget entry was corrected after the lock.")
    assert len(protocol.require_lock()["amendments"]) == 2


def test_lock_preconditions(tree):
    def failing():
        raise ProtocolError("the tuning is missing")

    with pytest.raises(ProtocolError, match="tuning is missing"):
        protocol.lock(checks=(failing,))
    assert protocol.read() is None
    (tree / "docs/protocol.md").unlink()
    with pytest.raises(ProtocolError, match="docs/protocol.md"):
        protocol.lock()
