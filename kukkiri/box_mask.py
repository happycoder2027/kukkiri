"""Box-local boolean masks for the detection scan.

A detector mask normally covers a few percent of the frame, but every CPU step
used to read, write and page-fault the whole frame. ``BoxMask`` keeps only the
tight foreground crop and its frame position. It behaves like an immutable
full-frame boolean array: unknown consumers receive an exact dense copy via
``__array__``; hot paths (IoU windows, components, shifts, warps, packing)
use the crop directly and produce bit-identical results.
"""
from __future__ import annotations

import os

import cv2
import numpy as np


def enabled():
    from kukkiri.detection_pipeline import enabled as pipeline
    return pipeline() and os.environ.get('KUKKIRI_DETECT_BOX_MASKS', '1') != '0'


def _binary(window):
    if window.dtype == np.bool_:
        return np.ascontiguousarray(window)
    return np.not_equal(window, 0)


class BoxMask:
    __slots__ = ('shape', 'x', 'y', 'crop', 'area', '__weakref__')
    dtype = np.dtype(np.bool_)
    ndim = 2
    __hash__ = None

    def __init__(self, shape, x, y, crop, area=None):
        """``crop`` must be a C-contiguous bool array whose border rows and
        columns contain foreground (a tight crop), or an empty array."""
        self.shape = (int(shape[0]), int(shape[1]))
        self.x, self.y = int(x), int(y)
        self.crop = crop
        self.area = int(np.count_nonzero(crop)) if area is None else int(area)

    # Construction -----------------------------------------------------------
    @classmethod
    def tight(cls, shape, x, y, window, area=None):
        """Tighten an arbitrary window placed at frame position (x, y)."""
        binary = _binary(window)
        rx, ry, rw, rh = cv2.boundingRect(binary.view(np.uint8)) if binary.size else (0, 0, 0, 0)
        if not rw or not rh:
            return cls(shape, 0, 0, np.zeros((0, 0), bool), 0)
        crop = binary[ry:ry+rh, rx:rx+rw]
        # Own the small crop; never retain a large (possibly pinned) parent.
        crop = crop.copy() if crop.base is not None or crop is window else np.ascontiguousarray(crop)
        return cls(shape, x+rx, y+ry, crop, area)

    @classmethod
    def from_dense(cls, mask, hint=None):
        """Exact box-local copy of a dense mask (nonzero = foreground).

        ``hint`` is a frame box (x0, y0, x1, y1) that normally contains all
        foreground. It is verified by pixel count; otherwise the whole frame
        is searched.
        """
        if isinstance(mask, cls):
            return mask
        mask = np.asarray(mask)
        h, w = mask.shape
        total = int(np.count_nonzero(mask))
        if not total:
            return cls((h, w), 0, 0, np.zeros((0, 0), bool), 0)
        if hint is not None:
            x0, y0, x1, y1 = (int(v) for v in hint)
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            if x0 < x1 and y0 < y1:
                window = mask[y0:y1, x0:x1]
                if int(np.count_nonzero(window)) == total:
                    return cls.tight((h, w), x0, y0, window, total)
        return cls.tight((h, w), 0, 0, mask, total)

    @classmethod
    def coerce(cls, mask):
        return mask if isinstance(mask, cls) else cls.from_dense(mask)

    # Geometry ----------------------------------------------------------------
    @property
    def size(self):
        return self.shape[0]*self.shape[1]

    @property
    def rect(self):
        return (self.x, self.y, self.crop.shape[1], self.crop.shape[0])

    @property
    def bounds(self):
        return (self.x, self.y, self.x+self.crop.shape[1], self.y+self.crop.shape[0])

    def __len__(self):
        return self.shape[0]

    def __repr__(self):
        return f'BoxMask(shape={self.shape}, rect={self.rect}, area={self.area})'

    # Dense compatibility -------------------------------------------------------
    def dense(self):
        out = np.zeros(self.shape, bool)
        h, w = self.crop.shape
        if self.area:
            out[self.y:self.y+h, self.x:self.x+w] = self.crop
        return out

    def __array__(self, dtype=None, copy=None):
        out = self.dense()
        return out if dtype is None else out.astype(dtype, copy=False)

    def astype(self, dtype, *args, **kwargs):
        return self.dense().astype(dtype, copy=False)

    def view(self, *args):
        return self.dense().view(*args)

    def copy(self):
        return self.dense()

    def tobytes(self):
        return self.dense().tobytes()

    def __bool__(self):
        raise ValueError('The truth value of a mask is ambiguous; use any()')

    def any(self, *args, **kwargs):
        if args or any(v is not None for k, v in kwargs.items() if k in ('axis', 'out')):
            return self.dense().any(*args, **kwargs)
        return self.area > 0

    def sum(self, *args, **kwargs):
        if args or any(v is not None for v in kwargs.values()):
            return self.dense().sum(*args, **kwargs)
        return self.area

    def __invert__(self): return ~self.dense()
    def __and__(self, other): return np.logical_and(self.dense(), other)
    def __rand__(self, other): return np.logical_and(other, self.dense())
    def __or__(self, other): return np.logical_or(self.dense(), other)
    def __ror__(self, other): return np.logical_or(other, self.dense())
    def __xor__(self, other): return np.logical_xor(self.dense(), other)
    def __rxor__(self, other): return np.logical_xor(other, self.dense())
    def __eq__(self, other): return self.dense() == np.asarray(other)
    def __ne__(self, other): return self.dense() != np.asarray(other)

    # Window access -------------------------------------------------------------
    def window(self, y0, y1, x0, x1):
        """Return mask[y0:y1, x0:x1] (already clipped to the frame)."""
        h, w = self.crop.shape
        cy0, cx0 = y0-self.y, x0-self.x
        cy1, cx1 = y1-self.y, x1-self.x
        if 0 <= cy0 <= cy1 <= h and 0 <= cx0 <= cx1 <= w:
            return self.crop[cy0:cy1, cx0:cx1]
        out = np.zeros((max(0, y1-y0), max(0, x1-x0)), bool)
        iy0, iy1 = max(cy0, 0), min(cy1, h)
        ix0, ix1 = max(cx0, 0), min(cx1, w)
        if iy0 < iy1 and ix0 < ix1:
            out[iy0-cy0:iy1-cy0, ix0-cx0:ix1-cx0] = self.crop[iy0:iy1, ix0:ix1]
        return out

    def __getitem__(self, key):
        if (isinstance(key, tuple) and len(key) == 2 and all(isinstance(k, slice) for k in key)
                and all(k.step in (None, 1) for k in key)):
            (y0, y1, _), (x0, x1, _) = key[0].indices(self.shape[0]), key[1].indices(self.shape[1])
            return self.window(y0, max(y0, y1), x0, max(x0, x1))
        return self.dense()[key]

    # Exact transforms ----------------------------------------------------------
    def shifted(self, dx, dy):
        """Integer translation with frame clipping, like an exact NEAREST warp."""
        h, w = self.shape
        x0, y0 = self.x+dx, self.y+dy
        ch, cw = self.crop.shape
        if not self.area:
            return self
        cx0, cy0 = max(0, -x0), max(0, -y0)
        cx1, cy1 = min(cw, w-x0), min(ch, h-y0)
        if cx0 >= cx1 or cy0 >= cy1:
            return BoxMask(self.shape, 0, 0, np.zeros((0, 0), bool), 0)
        if (cx0, cy0, cx1, cy1) == (0, 0, cw, ch):
            return BoxMask(self.shape, x0, y0, self.crop, self.area)
        return BoxMask.tight(self.shape, x0+cx0, y0+cy0, self.crop[cy0:cy1, cx0:cx1])

    def warped(self, matrix):
        """Exact ``cv2.warpAffine(INTER_NEAREST)`` into the same frame size for
        a float32 scale+translation matrix (no shear). OpenCV's own source
        index for every destination column and row is read back from two 1-D
        warps of index ramps, so rounding matches the full-frame warp."""
        h, w = self.shape
        if not self.area:
            return self
        a, c, e, f = (float(matrix[0][0]), float(matrix[0][2]), float(matrix[1][1]), float(matrix[1][2]))
        ramp_x = (np.arange(w, dtype=np.float32)+1)[None]
        X = cv2.warpAffine(ramp_x, np.float32([[a, 0, c], [0, e, 0]]), (w, 1), flags=cv2.INTER_NEAREST)[0].astype(np.int64)-1
        ramp_y = (np.arange(h, dtype=np.float32)+1)[:, None]
        Y = cv2.warpAffine(ramp_y, np.float32([[a, 0, 0], [0, e, f]]), (1, h), flags=cv2.INTER_NEAREST)[:, 0].astype(np.int64)-1
        ch, cw = self.crop.shape
        cols = np.flatnonzero((X >= self.x) & (X < self.x+cw))
        rows = np.flatnonzero((Y >= self.y) & (Y < self.y+ch))
        if not len(cols) or not len(rows):
            return BoxMask(self.shape, 0, 0, np.zeros((0, 0), bool), 0)
        # Positive scales map monotonically, so the selected rows and columns
        # are contiguous destination ranges.
        window = self.crop[np.ix_(Y[rows]-self.y, X[cols]-self.x)]
        return BoxMask.tight(self.shape, int(cols[0]), int(rows[0]), window)

    def union(self, other):
        other = BoxMask.coerce(other)
        if not other.area: return self
        if not self.area: return other
        x0, y0 = min(self.x, other.x), min(self.y, other.y)
        x1, y1 = (max(self.bounds[2], other.bounds[2]), max(self.bounds[3], other.bounds[3]))
        out = np.zeros((y1-y0, x1-x0), bool)
        for part in (self, other):
            ph, pw = part.crop.shape
            out[part.y-y0:part.y-y0+ph, part.x-x0:part.x-x0+pw] |= part.crop
        return BoxMask(self.shape, x0, y0, out)

    # Exact serialization -------------------------------------------------------
    def packbits(self):
        """Exactly ``np.packbits(dense.ravel())`` without building the frame."""
        h, w = self.shape
        packed = np.zeros((h*w+7)//8, np.uint8)
        if not self.area:
            return packed
        ch, cw = self.crop.shape
        start, stop = self.y*w, (self.y+ch)*w
        a, b = start//8*8, min(h*w, (stop+7)//8*8)
        bits = np.zeros(b-a, bool)
        band = bits[start-a:start-a+ch*w].reshape(ch, w)
        band[:, self.x:self.x+cw] = self.crop
        chunk = np.packbits(bits)
        packed[a//8:a//8+len(chunk)] = chunk
        return packed


def packed_bits(mask):
    """``np.packbits`` of any boolean mask, using the box-local path if possible."""
    if isinstance(mask, BoxMask):
        return mask.packbits()
    return np.packbits(np.asarray(mask, bool))
