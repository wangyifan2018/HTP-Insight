import numpy as np

from scripts.exact_qwen_cp_kv import lookup


def test_lookup_rounds_positive_halves_up_and_saturates():
    table = lookup(np.float32(1), 32768, np.float32(2), 0)
    assert table.dtype == np.uint16
    assert table[32767:32773].tolist() == [0, 0, 1, 1, 2, 2]

    table = lookup(np.float32(2), 0, np.float32(1), 1)
    assert table[:3].tolist() == [1, 3, 5]
    assert table[-2:].tolist() == [65535, 65535]


def test_equal_kv_encodings_preserve_all_codes():
    scale = np.float32(0.00340009155)
    assert np.array_equal(lookup(scale, 38226, scale, 38226), np.arange(65536, dtype=np.uint16))
