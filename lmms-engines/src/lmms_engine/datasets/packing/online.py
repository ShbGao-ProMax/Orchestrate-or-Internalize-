
from typing import Any, Iterator, List, Tuple

from .base import OnlinePackingStrategy


class FirstFitPacking(OnlinePackingStrategy):

    def __init__(self, packing_length: int) -> None:
        super().__init__(packing_length)
        self._buffer: List[Any] = []
        self._buffer_length: int = 0

    def add(self, item: Any, length: int) -> Iterator[List[Any]]:
        if self._buffer_length > 0 and self._buffer_length + length > self.packing_length:
            yield self._buffer
            self._buffer = []
            self._buffer_length = 0

        self._buffer.append(item)
        self._buffer_length += length

    def flush(self) -> Iterator[List[Any]]:
        if self._buffer:
            yield self._buffer
        self._buffer = []
        self._buffer_length = 0


class BestFitPacking(OnlinePackingStrategy):

    def __init__(
        self,
        packing_length: int,
        num_open_buckets: int = 4,
        fill_threshold: float = 0.95,
    ) -> None:
        super().__init__(packing_length)
        if num_open_buckets < 1:
            raise ValueError("num_open_buckets must be >= 1")
        if not 0.0 < fill_threshold <= 1.0:
            raise ValueError("fill_threshold must be in (0, 1]")
        self.num_open_buckets = num_open_buckets
        self.fill_full = int(packing_length * fill_threshold)
        self._buckets: List[List[Any]] = []

    def _find_best_bucket(self, length: int) -> int:
        best_idx = -1
        best_remain = self.packing_length + 1
        for i, (blen, _) in enumerate(self._buckets):
            remain = self.packing_length - blen - length
            if 0 <= remain < best_remain:
                best_remain = remain
                best_idx = i
        return best_idx

    def add(self, item: Any, length: int) -> Iterator[List[Any]]:
        idx = self._find_best_bucket(length)

        if idx == -1:
            if len(self._buckets) < self.num_open_buckets:
                self._buckets.append([length, [item]])
            else:
                evict_idx = max(range(len(self._buckets)), key=lambda i: self._buckets[i][0])
                yield self._buckets[evict_idx][1]
                self._buckets[evict_idx] = [length, [item]]
            return

        self._buckets[idx][0] += length
        self._buckets[idx][1].append(item)

        if self._buckets[idx][0] >= self.fill_full:
            yield self._buckets.pop(idx)[1]

    def flush(self) -> Iterator[List[Any]]:
        for blen, items in self._buckets:
            if items:
                yield items
        self._buckets = []


class BalancedPacking(OnlinePackingStrategy):

    def __init__(
        self,
        packing_length: int,
        num_buckets: int = 8,
        max_swap_iters: int = 200,
        min_gain: int = 1,
    ) -> None:
        super().__init__(packing_length)
        if num_buckets < 1:
            raise ValueError("num_buckets must be >= 1")
        self.num_buckets = num_buckets
        self.max_swap_iters = max_swap_iters
        self.min_gain = min_gain

        self._buckets: List[List[Any]] = []

    def _find_best_bucket(self, length: int) -> int:
        best_idx = -1
        best_remain = self.packing_length + 1
        for i, (blen, _) in enumerate(self._buckets):
            remain = self.packing_length - blen - length
            if 0 <= remain < best_remain:
                best_remain = remain
                best_idx = i
        return best_idx

    def add(self, item: Any, length: int) -> Iterator[List[Any]]:
        idx = self._find_best_bucket(length)

        if idx >= 0:
            self._buckets[idx][0] += length
            self._buckets[idx][1].append((item, length))
            return

        if len(self._buckets) < self.num_buckets:
            self._buckets.append([length, [(item, length)]])
            return

        sums = [b[0] for b in self._buckets]
        packs = [b[1] for b in self._buckets]
        if len(packs) >= 2:
            self._balance(packs, sums)
        for i, (s, p) in enumerate(zip(sums, packs)):
            self._buckets[i] = [s, p]

        oldest = self._buckets.pop(0)
        yield [it for it, _ in oldest[1]]

        self._buckets.append([length, [(item, length)]])

    def flush(self) -> Iterator[List[Any]]:
        if len(self._buckets) >= 2:
            sums = [b[0] for b in self._buckets]
            packs = [b[1] for b in self._buckets]
            self._balance(packs, sums)
            self._buckets = [[s, p] for s, p in zip(sums, packs)]

        for _, pairs in self._buckets:
            if pairs:
                yield [it for it, _ in pairs]
        self._buckets = []

    def _balance(
        self,
        packs: List[List[Tuple[Any, int]]],
        sums: List[int],
    ) -> None:
        n = self.packing_length

        for _ in range(self.max_swap_iters):
            hi = max(range(len(sums)), key=lambda i: sums[i])
            lo = min(range(len(sums)), key=lambda i: sums[i])
            gap = sums[hi] - sums[lo]
            if gap <= self.min_gain:
                break

            best_move_idx = -1
            best_new_gap = gap
            for idx, (_, ilen) in enumerate(packs[hi]):
                if sums[lo] + ilen > n:
                    continue
                new_gap = abs((sums[hi] - ilen) - (sums[lo] + ilen))
                if new_gap < best_new_gap:
                    best_new_gap = new_gap
                    best_move_idx = idx

            if best_move_idx >= 0:
                item, ilen = packs[hi].pop(best_move_idx)
                packs[lo].append((item, ilen))
                sums[hi] -= ilen
                sums[lo] += ilen
                continue

            best_swap = None
            best_new_gap = gap
            for i, (_, a) in enumerate(packs[hi]):
                for j, (_, b) in enumerate(packs[lo]):
                    if a <= b:
                        continue
                    new_hi = sums[hi] - a + b
                    new_lo = sums[lo] - b + a
                    if new_hi > n or new_lo > n:
                        continue
                    new_gap = abs(new_hi - new_lo)
                    if new_gap + self.min_gain < gap and new_gap < best_new_gap:
                        best_new_gap = new_gap
                        best_swap = (i, j)

            if best_swap is None:
                break

            i, j = best_swap
            packs[hi][i], packs[lo][j] = packs[lo][j], packs[hi][i]
            sums[hi] = sum(l for _, l in packs[hi])
            sums[lo] = sum(l for _, l in packs[lo])
