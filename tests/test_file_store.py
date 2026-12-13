"""FileStore must never delete anything outside a packet's own folder."""

import pytest

from evidenceengine.storage.file_store import FileStore


def test_delete_packet_removes_only_that_packet(tmp_path):
    store = FileStore(str(tmp_path / "uploads"))
    store.save("one", "a.txt", b"a")
    kept = store.save("two", "b.txt", b"b")

    store.delete_packet("one")

    assert not (tmp_path / "uploads" / "one").exists()
    with open(kept, "rb") as f:
        assert f.read() == b"b"


def test_delete_packet_is_fine_when_already_gone(tmp_path):
    FileStore(str(tmp_path / "uploads")).delete_packet("never-existed")


@pytest.mark.parametrize("packet_id", ["", ".", "..", "../outside", "/"])
def test_delete_packet_refuses_paths_outside(tmp_path, packet_id):
    store = FileStore(str(tmp_path / "uploads"))
    kept = store.save("one", "a.txt", b"a")
    outside = tmp_path / "outside"
    outside.mkdir()

    with pytest.raises(ValueError):
        store.delete_packet(packet_id)

    assert outside.exists()
    with open(kept, "rb") as f:
        assert f.read() == b"a"
