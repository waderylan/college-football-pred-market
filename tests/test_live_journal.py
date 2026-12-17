from dataclasses import replace

import pytest

from satlab.core.journal import Event, Issue, Journal, Packet, WriterBusy

FIRST = "2026-12-12T18:00:00+00:00"
SECOND = "2026-12-12T18:00:01+00:00"
THIRD = "2026-12-12T18:00:02+00:00"


def test_packet_health_and_revision_history(tmp_path):
    journal = Journal(tmp_path, "demo01")
    first_packet = Packet("feed", "first", FIRST, SECOND, raw=b"play", retain_raw=True)
    event = Event("play", "play1", {"yards": 3}, game_id="game1")
    with journal.writer({"offline": True}) as writer:
        (first,) = writer.record(first_packet, [event], cursor={"offset": 1})
        assert writer.record(first_packet, [event], cursor={"offset": 1}) == []
        overlap = replace(first_packet, request_id="overlap", received_at=SECOND)
        assert writer.record(overlap, [event], cursor={"offset": 2}) == []
        corrected = replace(event, payload={"yards": 5}, published_at=THIRD)
        (second,) = writer.record(
            replace(overlap, request_id="correction"), [corrected]
        )
        (tombstone,) = writer.record(
            replace(overlap, request_id="removed", ready_at=THIRD),
            [replace(event, tombstone=True, payload=None)],
        )

    assert journal.latest(as_of=(SECOND, first["seq"]), game_id="game1")[0][
        "payload"
    ] == {"yards": 3}
    assert journal.latest(as_of=(SECOND, second["seq"]))[0]["payload"] == {"yards": 3}
    assert journal.latest(as_of=(THIRD, second["seq"]))[0]["payload"] == {"yards": 5}
    assert journal.latest(as_of=(THIRD, tombstone["seq"])) == []
    assert [row["revision"] for row in journal.events()] == [1, 2, 3]
    assert journal.status()["packet_count"] == 4
    assert journal.status()["last_seq"] == 3
    assert journal.status()["bytes"] == 4 * len(b"play")
    assert journal.status()["cursors"] == {"feed": {"offset": 2}}


def test_writer_lease_stop_and_transaction_rollback(tmp_path):
    journal = Journal(tmp_path, "demo01")
    peer = Journal(tmp_path, "demo01")
    first = Packet("feed", "first", FIRST, FIRST)
    second = Packet("feed", "second", SECOND, SECOND)
    event = Event("play", "play1", {"yards": 1})

    def fail_write():
        raise RuntimeError("interrupted")

    with journal.writer() as writer:
        with pytest.raises(WriterBusy), peer.writer():
            pytest.fail("a second writer acquired the lease")
        writer.record(first, [event], cursor=1)
        with pytest.raises(RuntimeError, match="interrupted"):
            writer.record(
                second,
                [replace(event, payload={"yards": 2})],
                [Issue("timeout")],
                2,
                before_cursor=fail_write,
            )
        assert peer.status()["packet_count"] == 1
        assert peer.status()["reason_counts"] == {}
        assert writer.cursor("feed") == 1
        assert peer.request_stop()["state"] == "stopping"
        assert writer.should_stop()

    assert peer.status()["state"] == "stopped"
    with peer.writer() as writer:
        assert writer.cursor("feed") == 1
        assert not writer.should_stop()
        writer.record(second, [replace(event, payload={"yards": 2})], cursor=2)
    assert [row["seq"] for row in journal.events()] == [1, 2]
    assert journal.status()["cursors"] == {"feed": 2}
