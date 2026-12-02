"""Unit tests for Scheduler: chunked prefill, preemption, decode invariants.

These tests run on CPU only (no torch).  See conftest.py for the import
harness, and test_block_manager.py for the monkeypatched block_size fixture.
"""

import types

import pytest

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus


def _cfg(num_blocks=8, block_size=4, max_num_seqs=4, max_num_batched_tokens=8, eos=-1):
    return types.SimpleNamespace(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        eos=eos,
        kvcache_block_size=block_size,
        num_kvcache_blocks=num_blocks,
    )


@pytest.fixture
def bs(monkeypatch):
    monkeypatch.setattr(Sequence, "block_size", 4)
    return 4


def _seq(ids):
    return Sequence(list(ids))


# ---------------------------------------------------------------------------
# prefill (single-step)
# ---------------------------------------------------------------------------

class TestPrefill:
    def test_single_step(self, bs):
        sch = Scheduler(_cfg())
        seq = _seq(range(6))
        sch.add(seq)

        scheduled, is_prefill = sch.schedule()
        assert is_prefill is True
        assert scheduled == [seq]
        assert seq.num_scheduled_tokens == 6
        assert seq.status == SequenceStatus.RUNNING
        assert len(seq.block_table) == 2

    def test_multiple_seqs_same_step(self, bs):
        sch = Scheduler(_cfg(max_num_batched_tokens=16))
        s1 = _seq(range(5))
        s2 = _seq(range(5))
        sch.add(s1)
        sch.add(s2)

        scheduled, is_prefill = sch.schedule()
        assert len(scheduled) == 2
        assert s1.status == SequenceStatus.RUNNING
        assert s2.status == SequenceStatus.RUNNING


# ---------------------------------------------------------------------------
# chunked prefill
# ---------------------------------------------------------------------------

class TestChunkedPrefill:
    def test_long_seq_is_chunked(self, bs):
        sch = Scheduler(_cfg(max_num_batched_tokens=8))
        seq = _seq(range(14))
        sch.add(seq)

        scheduled, is_prefill = sch.schedule()
        assert is_prefill and scheduled == [seq]
        assert seq.num_scheduled_tokens == 8
        assert seq.status == SequenceStatus.WAITING
        assert seq in sch.waiting

        sch.postprocess(scheduled, [100], is_prefill)
        assert seq.num_cached_tokens == 8
        assert len(seq) == 14                     # no token appended mid-chunk

        scheduled, is_prefill = sch.schedule()
        assert seq.num_scheduled_tokens == 6
        sch.postprocess(scheduled, [100], is_prefill)
        assert seq.status == SequenceStatus.RUNNING
        assert len(seq) == 15                     # sampled token appended

    def test_second_seq_not_chunked_same_step(self, bs):
        """Only the head of the waiting queue gets chunked (scheduler.py:42)."""
        sch = Scheduler(_cfg(max_num_batched_tokens=8))
        s1 = _seq(range(6))
        s2 = _seq(range(6))
        sch.add(s1)
        sch.add(s2)

        scheduled, _ = sch.schedule()
        assert scheduled == [s1]                  # s2 deferred, not chunked
        assert s2.status == SequenceStatus.WAITING

    def test_exact_fit_second_seq(self, bs):
        """If budget remains after the first seq, the second is scheduled."""
        sch = Scheduler(_cfg(max_num_batched_tokens=12))
        s1 = _seq(range(6))
        s2 = _seq(range(6))
        sch.add(s1)
        sch.add(s2)

        scheduled, _ = sch.schedule()
        assert len(scheduled) == 2
        assert s1.status == s2.status == SequenceStatus.RUNNING


# ---------------------------------------------------------------------------
# preemption
# ---------------------------------------------------------------------------

class TestPreemption:
    def test_preempt_on_block_exhaustion(self, bs):
        """Decode with zero free blocks preempts the tail of the running queue."""
        # 6 blocks total; seq1: 2, seq2: 2 -> 2 free after prefill
        # each allocates 1 more during decode -> 0 free; next alloc preempts.
        sch = Scheduler(_cfg(num_blocks=6, max_num_batched_tokens=16))
        s1 = _seq(range(8))
        s2 = _seq(range(8))
        sch.add(s1)
        sch.add(s2)

        scheduled, is_prefill = sch.schedule()
        assert len(scheduled) == 2
        sch.postprocess(scheduled, [1, 2], is_prefill)

        # run enough decode steps to exhaust free blocks
        for _ in range(4):
            scheduled, is_prefill = sch.schedule()
            assert is_prefill is False
            sch.postprocess(scheduled, [1] * len(scheduled), is_prefill)

        # next decode triggers preemption
        scheduled, is_prefill = sch.schedule()
        assert is_prefill is False
        assert scheduled == [s1]
        assert s2.status == SequenceStatus.WAITING
        assert s2.block_table == []
        assert sch.waiting[0] is s2
        assert s2.is_prefill is True


# ---------------------------------------------------------------------------
# postprocess (finish conditions)
# ---------------------------------------------------------------------------

class TestPostprocess:
    def test_finish_on_max_tokens(self, bs):
        from nanovllm.sampling_params import SamplingParams

        sch = Scheduler(_cfg(eos=-1))
        seq = Sequence(list(range(4)), SamplingParams(max_tokens=1))
        sch.add(seq)

        scheduled, is_prefill = sch.schedule()
        sch.postprocess(scheduled, [42], is_prefill)
        assert seq.status == SequenceStatus.FINISHED
        assert seq.block_table == []
        assert sch.is_finished()

    def test_finish_on_eos(self, bs):
        sch = Scheduler(_cfg(eos=42))
        seq = _seq(range(4))
        sch.add(seq)

        scheduled, is_prefill = sch.schedule()
        sch.postprocess(scheduled, [42], is_prefill)
        assert seq.status == SequenceStatus.FINISHED
        assert sch.is_finished()

    def test_ignore_eos_skips_finish(self, bs):
        from nanovllm.sampling_params import SamplingParams

        sch = Scheduler(_cfg(eos=42))
        seq = Sequence(list(range(4)), SamplingParams(ignore_eos=True))
        sch.add(seq)

        scheduled, is_prefill = sch.schedule()
        sch.postprocess(scheduled, [42], is_prefill)
        assert seq.status == SequenceStatus.RUNNING        # not finished
        assert not sch.is_finished()


# ---------------------------------------------------------------------------
# decode block-allocation invariant (pins #240 discussion — see issue)
# ---------------------------------------------------------------------------

class TestDecodeBlockAllocation:
    def test_block_table_covers_write_position(self, bs):
        """At every decode schedule, block_table holds ceil(len/bs) blocks.

        The schedule/postprocess ordering means len(seq) already includes the
        token whose KV the upcoming forward will write (position len-1), so
        may_append's ``len%bs == 1`` fires exactly when that position starts a
        new block -- neither one step early nor one step late.
        """
        sch = Scheduler(_cfg(num_blocks=16, max_num_batched_tokens=16))
        seq = _seq(range(bs))
        sch.add(seq)

        scheduled, is_prefill = sch.schedule()
        sch.postprocess(scheduled, [500], is_prefill)       # len = bs + 1

        for step in range(3 * bs):
            scheduled, is_prefill = sch.schedule()
            assert is_prefill is False
            assert seq in scheduled

            write_pos = len(seq) - 1
            needed = write_pos // bs + 1
            assert len(seq.block_table) == needed, (
                f"step {step}: len={len(seq)}, pos={write_pos}, "
                f"blocks={len(seq.block_table)}, expected {needed}"
            )

            sch.postprocess(scheduled, [500 + step], is_prefill)