"""Import harness for GPU-free unit tests.

``nanovllm/__init__.py`` imports ``LLM``, which transitively pulls in torch
and flash_attn.  The modules tested here (block_manager, scheduler, sequence,
sampling_params) are pure Python and only need xxhash + numpy, so we register a
bare ``nanovllm`` package module to bypass the real ``__init__``, and stub
``transformers`` if it is not installed (``nanovllm.config`` references
``AutoConfig`` at class-definition time).

If the full dependency stack is installed, the real package is used as-is.
"""

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _ensure_bare_package() -> None:
    if "nanovllm" in sys.modules:
        return
    pkg = types.ModuleType("nanovllm")
    pkg.__path__ = [str(ROOT / "nanovllm")]
    sys.modules["nanovllm"] = pkg


def _ensure_transformers() -> None:
    try:
        import transformers  # noqa: F401
    except ImportError:
        stub = types.ModuleType("transformers")
        stub.AutoConfig = type("AutoConfig", (), {})
        sys.modules["transformers"] = stub


_ensure_bare_package()
_ensure_transformers()