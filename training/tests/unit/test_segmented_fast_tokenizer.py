"""Exercise segment semantics without a checkpoint or a model-specific template."""

import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer, models

import training
from training.tokenization.segmented import SegmentedFastTokenizer


def test_shared_backend_isolation_and_pickle():
    backend = Tokenizer(models.BPE({"a": 0, "b": 1}, []))
    backend.add_special_tokens(["ab"])
    backend.enable_padding(length=5)
    backend.enable_truncation(max_length=1)
    original = backend.to_str()
    segments = SegmentedFastTokenizer(SimpleNamespace(backend_tokenizer=backend))
    for adapter in (segments, pickle.loads(pickle.dumps(segments))):

        def encode(protocol):
            return adapter.tokenize_segment("abab", allow_special=protocol)

        with ThreadPoolExecutor(max_workers=4) as pool:
            assert list(pool.map(encode, [False, True] * 16)) == [[0, 1, 0, 1], [2, 2]] * 16
        assert adapter.decode(np.int64(2)) == "ab"
        assert adapter.decode(np.asarray([2, 2])) == backend.decode([2, 2], skip_special_tokens=False)
    assert backend.to_str() == original
    assert not backend.encode_special_tokens


def test_builders_import_without_renderer_or_recipe_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pathlib import Path
import training
from training.tokenization import kimi_k31, qwen4
assert Path(training.__file__).samefile(sys.argv[1])
assert "training.renderer" not in sys.modules
assert "training.utils" not in sys.modules
""",
            training.__file__,
        ],
        cwd=Path(training.__file__).resolve().parent.parent,
        check=True,
    )


def test_previous_builder_paths_use_the_same_implementation():
    from training.tokenization import kimi_k31, qwen4
    from training.utils import kimi_k31_tokenizer, qwen4_tokenizer

    for previous, current in ((kimi_k31_tokenizer, kimi_k31), (qwen4_tokenizer, qwen4)):
        assert previous.build_fast_tokenizer is current.build_fast_tokenizer
        assert previous.write_bundle is current.write_bundle
