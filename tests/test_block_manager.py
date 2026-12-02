"""Unit tests for BlockManager: allocation, prefix-cache reuse, ref counting.

These tests run on CPU only (no torch).  BlockManager is pure Python over
xxhash + numpy.  See conftest.py for the import harness.
"""

import pytest

from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence


@pytest.fixture
def bs(monkeypatch):
    """Shrink Sequence.block_size (class attr) so boundary cases are cheap."""
    monkeypatch.setattr(Sequence, "block_size", 4)
    return 4


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _make_seq(token_ids):
    return Sequence(list(token_ids))


def _prefill(bm, seq):
    """Emulate the engine flow: allocate -> run prefill -> hash_blocks."""
    num_cached = bm.can_allocate(seq)
    assert num_cached >= 0
    bm.allocate(seq, num_cached)
    seq.num_scheduled_tokens = seq.num_tokens - seq.num_cached_tokens
    bm.hash_blocks(seq)
    seq.num_cached_tokens += seq.num_scheduled_tokens
    seq.num_scheduled_tokens = 0
    return num_cached


# ---------------------------------------------------------------------------
# allocate / deallocate lifecycle
# ---------------------------------------------------------------------------

class TestAllocateDeallocate:
    def test_empty_cache_no_hit(self, bs):
        bm = BlockManager(num_blocks=8, block_size=bs)
        seq = _make_seq(range(2 * bs))
        assert bm.can_allocate(seq) == 0

    def test_lifecycle(self, bs):
        bm = BlockManager(num_blocks=8, block_size=bs)
        seq = _make_seq(range(2 * bs))
        assert seq.num_blocks == 2

        bm.allocate(seq, 0)
        assert len(seq.block_table) == 2
        assert len(bm.free_block_ids) == 6
        assert seq.num_cached_tokens == 0

        bm.deallocate(seq)
        assert seq.block_table == []
        assert len(bm.free_block_ids) == 8

    def test_partial_block_prompt(self, bs):
        """Prompt that does not fill its last block — num_blocks rounds up."""
        bm = BlockManager(num_blocks=4, block_size=bs)
        seq = _make_seq(range(bs + 1))          # 5 tokens -> 2 blocks
        assert seq.num_blocks == 2
        bm.allocate(seq, 0)
        assert len(seq.block_table) == 2


# ---------------------------------------------------------------------------
# prefix-cache reuse
# ---------------------------------------------------------------------------

class TestPrefixCache:
    def test_second_seq_reuses_full_blocks(self, bs):
        bm = BlockManager(num_blocks=16, block_size=bs)
        prefix = list(range(2 * bs))
        seq1 = _make_seq(prefix + [111])
        _prefill(bm, seq1)

        seq2 = _make_seq(prefix + [222])
        cached = bm.can_allocate(seq2)
        assert cached == 2                        # both full blocks hit
        bm.allocate(seq2, cached)
        assert seq2.block_table[:2] == seq1.block_table[:2]
        assert bm.blocks[seq1.block_table[0]].ref_count == 2

        # only the tail block is new
        assert len(bm.free_block_ids) == 16 - 3 - 1

    def test_token_verification_prevents_false_hit(self, bs):
        bm = BlockManager(num_blocks=8, block_size=bs)
        tokens = list(range(bs))
        h = BlockManager.compute_hash(tokens)
        # poison: map hash to a block whose content differs
        bm.blocks[3].update(hash=h, token_ids=[999] * bs)
        bm.hash_to_block_id[h] = 3

        seq = _make_seq(tokens + [1])
        assert bm.can_allocate(seq) == 0          # token check rejects the hit

    def test_shared_block_survives_first_dealloc(self, bs):
        bm = BlockManager(num_blocks=8, block_size=bs)
        prefix = list(range(bs))
        seq1 = _make_seq(prefix + [1])
        _prefill(bm, seq1)
        seq2 = _make_seq(prefix + [2])
        cached = bm.can_allocate(seq2)
        assert cached == 1
        bm.allocate(seq2, cached)

        shared = seq1.block_table[0]
        assert bm.blocks[shared].ref_count == 2

        bm.deallocate(seq2)
        assert bm.blocks[shared].ref_count == 1
        assert shared in bm.used_block_ids

        bm.deallocate(seq1)
        assert bm.blocks[shared].ref_count == 0
        assert shared not in bm.used_block_ids

    def test_reallocated_block_no_stale_hit(self, bs):
        """Stale hash mapping survives reallocation — token check saves us."""
        bm = BlockManager(num_blocks=4, block_size=bs)
        tokens_a = list(range(bs))
        h = BlockManager.compute_hash(tokens_a)

        # Poison a block with correct hash but wrong content, as if it was
        # reallocated.  hash_to_block_id[h] is stale.
        bm.blocks[0].update(hash=h, token_ids=[77] * bs)
        bm.hash_to_block_id[h] = 0

        seq = _make_seq(tokens_a + [1])
        assert bm.can_allocate(seq) == 0          # token check rejects the hit

    def test_allocate_block_drops_own_hash(self, bs):
        """_allocate_block removes stale hash mapping when reusing a block."""
        bm = BlockManager(num_blocks=1, block_size=bs)
        tokens = list(range(bs))
        h = BlockManager.compute_hash(tokens)

        blk = bm._allocate_block()
        bm.blocks[blk].update(hash=h, token_ids=tokens)
        bm.hash_to_block_id[h] = blk
        bm.blocks[blk].ref_count = 0
        bm._deallocate_block(blk)

        assert h in bm.hash_to_block_id           # survived deallocation
        blk2 = bm._allocate_block()               # only block available → same
        assert blk2 == blk
        assert h not in bm.hash_to_block_id       # stale mapping cleaned up


# ---------------------------------------------------------------------------
# compute_hash
# ---------------------------------------------------------------------------

class TestComputeHash:
    def test_different_prefix_gives_different_hash(self, bs):
        a = BlockManager.compute_hash([1, 2, 3, 4])
        b = BlockManager.compute_hash([5, 6, 7, 8])
        assert a != b

    def test_chained_hash(self, bs):
        """Second block's hash includes the previous block's hash as prefix."""
        tokens = list(range(2 * bs))
        h = -1
        for i in range(2):
            h = BlockManager.compute_hash(tokens[i * bs:(i + 1) * bs], h)
        # chain-all keys produce the same hash as flat-all call
        flat = BlockManager.compute_hash(
            tokens[:bs] + tokens[bs:2 * bs], prefix=-1
        )
        assert h != flat
        assert h != -1


# ---------------------------------------------------------------------------
# block boundary helpers (relevant to issue #240)
# ---------------------------------------------------------------------------

class TestBlockBoundary:
    def test_can_append_condition(self, bs):
        bm = BlockManager(num_blocks=4, block_size=bs)
        seq = _make_seq(range(bs))
        _prefill(bm, seq)
        # append the sampled token (postprocess)
        seq.append_token(100)                     # len = bs + 1

        assert len(seq) % bs == 1
        assert bm.can_append(seq) is True         # needs 1 free block
        bm.may_append(seq)
        assert len(seq.block_table) == 2

    def test_append_never_allocates_mid_block(self, bs):
        bm = BlockManager(num_blocks=4, block_size=bs)
        seq = _make_seq(range(bs))
        _prefill(bm, seq)
        seq.append_token(100)                     # len bs+1 -> alloc
        bm.may_append(seq)

        for _ in range(bs - 1):                   # fill remaining slots in block 1
            seq.append_token(200)
            bm.may_append(seq)

        assert len(seq.block_table) == 2          # no extra alloc mid-block (len == 2*bs)
        seq.append_token(300)                     # len = 2*bs + 1 → triggers alloc
        bm.may_append(seq)
        assert len(seq.block_table) == 3