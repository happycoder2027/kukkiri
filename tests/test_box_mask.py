"""Box-local detection masks must behave exactly like the dense masks they replace."""
import base64
import zlib

import cv2
import numpy as np
import pytest

from kukkiri.box_mask import BoxMask, packed_bits
from kukkiri.mask_review import pack_mask, unpack_mask


def _random_mask(rng, h, w):
    dense = np.zeros((h, w), bool)
    for _ in range(rng.integers(0, 4)):
        y, x = rng.integers(0, h), rng.integers(0, w)
        dense[y:y+rng.integers(1, 60), x:x+rng.integers(1, 60)] = rng.random((1,)) < .9
    return dense & (rng.random((h, w)) < rng.uniform(.3, 1))


@pytest.mark.parametrize('seed', range(4))
def test_box_mask_matches_dense_operations(seed):
    rng = np.random.default_rng(seed)
    for _ in range(150):
        h, w = int(rng.integers(1, 200)), int(rng.integers(1, 200))
        dense = _random_mask(rng, h, w)
        hint = (int(rng.integers(-5, w)), int(rng.integers(-5, h)), int(rng.integers(0, w+5)), int(rng.integers(0, h+5)))
        box = BoxMask.from_dense(dense.astype(np.uint8)*int(rng.integers(1, 3)), hint)
        assert np.array_equal(np.asarray(box), dense)
        assert box.area == dense.sum() and box.any() == dense.any() and box.sum() == dense.sum()
        if dense.any():
            assert box.rect == cv2.boundingRect(dense.view(np.uint8))
        assert np.array_equal(packed_bits(box), np.packbits(dense))
        y0, y1 = sorted(rng.integers(0, h+1, 2))
        x0, x1 = sorted(rng.integers(0, w+1, 2))
        assert np.array_equal(box[y0:y1, x0:x1], dense[y0:y1, x0:x1])
        dx, dy = int(rng.integers(-w, w)), int(rng.integers(-h, h))
        shift = np.float32([[1, 0, dx], [0, 1, dy]])
        expected = cv2.warpAffine(dense.view(np.uint8), shift, (w, h), flags=cv2.INTER_NEAREST).view(bool)
        assert np.array_equal(np.asarray(box.shifted(dx, dy)), expected)
        matrix = np.array([[rng.uniform(.3, 3), 0, rng.uniform(-w, w)],
                           [0, rng.uniform(.3, 3), rng.uniform(-h, h)]], np.float32)
        expected = cv2.warpAffine(dense.view(np.uint8), matrix, (w, h), flags=cv2.INTER_NEAREST).view(bool)
        warped = box.warped(matrix)
        assert np.array_equal(np.asarray(warped), expected) and warped.area == expected.sum()
        rolled = np.roll(dense, 7, 1)
        other = BoxMask.from_dense(rolled)
        assert np.array_equal(np.asarray(box.union(other)), dense | rolled)
        assert np.array_equal(np.logical_and(box, other), dense & rolled)
        assert np.array_equal(~box, ~dense)


def test_box_mask_packs_like_the_dense_mask():
    dense = np.zeros((90, 130), bool)
    cv2.ellipse(dense.view(np.uint8), (60, 40), (25, 14), 20, 0, 360, 1, -1)
    box = BoxMask.from_dense(dense)
    assert pack_mask(box) == pack_mask(dense)
    assert np.array_equal(unpack_mask(pack_mask(box)), dense)


def test_packed_masks_remain_ordinary_zlib_streams():
    dense = np.zeros((1080, 1920), bool)
    dense[400:620, 800:1100] = True
    packed = pack_mask(dense)
    assert zlib.decompress(base64.b64decode(packed['data'])) == np.packbits(dense).tobytes()
    assert np.array_equal(unpack_mask(packed), dense)
