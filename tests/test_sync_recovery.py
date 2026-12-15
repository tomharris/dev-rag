import os
from unittest.mock import Mock

import pytest

from devrag.ingest.session_indexer import SessionsIndexer
from devrag.ingest.slack_indexer import SlackIndexer
from devrag.ingest.slite_indexer import SliteIndexer
from devrag.stores.metadata_db import MetadataDB


class Dense:
    def embed(self, texts):
        return [[0.1] * 768 for _ in texts]


@pytest.fixture
def stores(vector_store, tmp_dir, sparse_encoder):
    return vector_store, MetadataDB(str(tmp_dir / "meta.db")), Dense(), sparse_encoder


def test_empty_page_removes_old_sections(stores):
    client = Mock()
    index = SliteIndexer(*stores, client)
    for stamp, content in [("1", "# A\na\n# B\nb"), ("2", "")]:
        client.list_notes.return_value = [{"id": "p", "lastEditedAt": stamp}]
        client.get_note.return_value = {"id": "p", "content": content}
        index.sync()
        assert stores[0].count("slite_pages") == (2 if content else 0)
    assert stores[1].get_chunks_for_slite_page("default", "p") == []


def test_empty_session_and_late_tie(stores, tmp_dir):
    index = SessionsIndexer(*stores, tmp_dir)
    stores[1].set_session_sync_cursor("default", "1")
    for name in ["a", "b"]:
        path = tmp_dir / f"{name}.jsonl"
        path.write_text('{"type":"user","message":{"content":"q"}}\n'
                        '{"type":"assistant","message":{"content":"a"}}\n')
        os.utime(path, (2, 2))
        assert index.sync().files_indexed == 1
    path.write_text("")
    os.utime(path, (3, 3))
    index.sync()
    assert stores[0].count("session_logs") == 1
    assert stores[1].get_chunks_for_session("default", "b") == []


def test_partial_thread_keeps_cursor_and_overlap_preserves_history(stores):
    client = Mock()
    client.users_list.return_value = []
    client.list_conversations.return_value = [{"id": "c", "is_member": True}]
    first = {"ts": "10", "text": "first"}
    root = {"ts": "20", "text": "root", "reply_count": 1}
    client.conversations_history.return_value = [first]
    index = SlackIndexer(*stores, client)
    index.sync()
    client.conversations_history.return_value = [first, root]
    client.conversations_replies.side_effect = TimeoutError()
    assert index.sync().channels_errored == 1
    assert stores[1].get_slack_sync_cursor("c") == "10"
    client.conversations_replies.side_effect = None
    client.conversations_replies.return_value = [root, {"ts": "21", "text": "reply"}]
    index.sync()
    client.conversations_history.return_value = [root, {"ts": "30", "text": "next"}]
    index.sync()
    assert stores[0].count("slack_messages") == 3
    assert len(stores[1].get_chunks_for_slack_channel("c")) == 3


def test_retry_reconciles_interrupted_page(stores, tmp_dir, monkeypatch):
    store, meta, dense, sparse = stores
    client = Mock()
    client.list_notes.return_value = [{"id": "p", "lastEditedAt": "2"}]
    client.get_note.return_value = {"id": "p", "content": "# A\na\n# B\nb"}
    upsert = store.upsert

    def interrupted(**kwargs):
        upsert(**kwargs)
        raise TimeoutError("lost acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(store, "upsert", interrupted)
        with pytest.raises(TimeoutError, match="lost acknowledgement"):
            SliteIndexer(*stores, client).sync()
    assert meta.get_slite_sync_cursor("default") is None
    client.get_note.return_value["content"] = "# A\na"
    reopened = MetadataDB(str(tmp_dir / "meta.db"))
    SliteIndexer(store, reopened, dense, sparse, client).sync()
    assert store.count("slite_pages") == 1
    assert reopened.get_slite_sync_cursor("default") == "2"
