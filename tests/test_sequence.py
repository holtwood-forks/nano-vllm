"""Unit tests for Sequence: data model, pickle round-trip."""

import pickle

import pytest

from nanovllm.engine.sequence import Sequence, SequenceStatus


def test_initial_state():
    seq = Sequence([1, 2, 3])
    assert seq.seq_id >= 0
    assert seq.status == SequenceStatus.WAITING
    assert seq.token_ids == [1, 2, 3]
    assert seq.last_token == 3
    assert seq.num_tokens == 3
    assert seq.num_prompt_tokens == 3
    assert seq.num_cached_tokens == 0
    assert seq.num_scheduled_tokens == 0
    assert seq.is_prefill is True
    assert seq.num_completion_tokens == 0
    assert seq.num_blocks == 1
    assert len(seq) == 3


def test_append_token():
    seq = Sequence([1, 2, 3])
    seq.append_token(4)
    assert seq.token_ids == [1, 2, 3, 4]
    assert seq.last_token == 4
    assert seq.num_tokens == 4
    assert seq.num_completion_tokens == 1


def test_block_indexing(monkeypatch):
    monkeypatch.setattr(Sequence, "block_size", 4)
    seq = Sequence(list(range(10)))
    assert seq.num_blocks == 3
    assert seq.block(0) == [0, 1, 2, 3]
    assert seq.block(1) == [4, 5, 6, 7]
    assert seq.block(2) == [8, 9]
    assert seq.last_block_num_tokens == 2


def test_block_indexing_exact_boundary(monkeypatch):
    monkeypatch.setattr(Sequence, "block_size", 4)
    seq = Sequence(list(range(8)))
    assert seq.num_blocks == 2
    assert seq.last_block_num_tokens == 4


def test_prompt_completion_split():
    seq = Sequence([1, 2, 3])
    seq.append_token(4)
    seq.append_token(5)
    assert seq.prompt_token_ids == [1, 2, 3]
    assert seq.completion_token_ids == [4, 5]


# ---------------------------------------------------------------------------
# pickle round-trip (used by the TP SharedMemory RPC)
# ---------------------------------------------------------------------------

class TestPickle:
    def test_roundtrip_prefill_state(self):
        seq = Sequence([10, 20, 30])
        data = pickle.dumps(seq)
        restored = pickle.loads(data)

        assert restored.num_tokens == 3
        assert restored.num_prompt_tokens == 3
        assert restored.num_cached_tokens == 0
        assert restored.num_scheduled_tokens == 0
        assert restored.block_table == []
        assert restored.token_ids == [10, 20, 30]
        assert restored.last_token == 30

    def test_roundtrip_decode_state(self):
        seq = Sequence([10, 20, 30])
        seq.is_prefill = False
        seq.append_token(40)
        # simulate block allocation
        seq.block_table = [7, 8]
        seq.num_cached_tokens = 4
        seq.num_scheduled_tokens = 0

        data = pickle.dumps(seq)
        restored = pickle.loads(data)

        assert restored.num_tokens == 4
        assert restored.num_prompt_tokens == 3
        assert restored.num_cached_tokens == 4
        assert restored.block_table == [7, 8]
        # decode state: __setstate__ discards token_ids, keeps last_token
        assert restored.token_ids == []
        assert restored.last_token == 40