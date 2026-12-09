"""Step 3: dedup across all corpora, then cap repeated sources.

Corpora are processed in priority order (tier, then config/corpora.yaml order), so the first copy of a
duplicated pair is the curated one. With `dedup.loose` two pairs are the same when they differ only in case
or punctuation ("Yes." = "yes"), which is how crawled copies of a sentence usually differ.

Each pair and each side is reduced to a 64-bit hash, so the global step works on numpy arrays: 25 bytes per
row are held, and about 65 per row at the peak of the sorting (~10 GB for 150M rows).

The cap applies to both sides, because each set serves both directions: at most `max_translations`
distinct translations per identical Greek sentence and per identical English sentence.
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from typing import List

import numpy as np
import pyarrow.parquet as pq
import xxhash

from preprocessing import paths
from preprocessing.decontaminate import match_key
from nmt_utils.environment import worker_count
from preprocessing.shards import GB_PER_WORKER, MaskFn, read_shard, run_stage

LABELS = ['', 'duplicate_pair', 'el_over_cap', 'en_over_cap']


def hash_shard(path: str, loose: bool = False):
    df = read_shard(path, columns=['el', 'en'])
    n = len(df)
    el_keys = [match_key(t) for t in df['el']] if loose else df['el'].tolist()
    en_keys = [match_key(t) for t in df['en']] if loose else df['en'].tolist()
    # xxhash >= 4 only hashes bytes (same digests as xxhash 3 gave for str)
    pair = np.fromiter((xxhash.xxh64_intdigest(f'{a}\t{b}'.encode('utf-8')) for a, b in zip(el_keys, en_keys)),
                       np.uint64, n)
    el = np.fromiter((xxhash.xxh64_intdigest(a.encode('utf-8')) for a in el_keys), np.uint64, n)
    en = np.fromiter((xxhash.xxh64_intdigest(b.encode('utf-8')) for b in en_keys), np.uint64, n)
    return pair, el, en


def first_occurrences(hashes: np.ndarray) -> np.ndarray:
    keep = np.zeros(len(hashes), dtype=bool)
    keep[np.unique(hashes, return_index=True)[1]] = True
    return keep


def over_cap(hashes: np.ndarray, alive: np.ndarray, cap: int) -> np.ndarray:
    """Rows of `alive` whose hash has already been seen `cap` times earlier in the array."""
    idx = np.flatnonzero(alive)
    over = np.zeros(len(hashes), dtype=bool)
    if not len(idx):
        return over
    order = np.argsort(hashes[idx], kind='stable')
    sorted_hashes = hashes[idx][order]
    starts = np.r_[True, sorted_hashes[1:] != sorted_hashes[:-1]]
    group_start = np.maximum.accumulate(np.where(starts, np.arange(len(idx)), 0))
    rank = np.arange(len(idx)) - group_start
    over[idx[order[rank >= cap]]] = True
    return over


def run(conf, corpora: List[str], overwrite: bool = False):
    d = conf.filter_args.dedup
    files = [f for c in corpora for f in paths.shard_files(paths.stage_dir(conf, 'decontaminate', c))]
    ends = np.cumsum([pq.ParquetFile(f).metadata.num_rows for f in files], dtype=np.int64)
    starts = np.r_[0, ends[:-1]].astype(np.int64)
    total = int(ends[-1]) if len(files) else 0

    # Filled shard by shard, so the per-shard hashes are freed as they arrive.
    pair, el, en = (np.empty(total, np.uint64) for _ in range(3))
    with ProcessPoolExecutor(max_workers=worker_count(conf.num_workers, GB_PER_WORKER)) as executor:
        for start, end, hashed in zip(starts, ends, executor.map(hash_shard, files, repeat(d.loose), chunksize=1)):
            pair[start:end], el[start:end], en[start:end] = hashed

    codes = np.zeros(total, dtype=np.uint8)
    alive = first_occurrences(pair)
    codes[~alive] = LABELS.index('duplicate_pair')
    del pair

    for side, hashes in (('el', el), ('en', en)):
        over = over_cap(hashes, alive, d.max_translations)
        codes[over] = LABELS.index(f'{side}_over_cap')
        alive &= ~over

    print(f'[dedup] {total:,} pairs -> {int(alive.sum()):,} kept')
    shard_codes = {f: codes[start:end] for f, start, end in zip(files, starts, ends)}

    # Global step: which copy survives depends on every corpus at once, so the masks are always recomputed.
    # Shards whose mask and input did not change are not rewritten, which keeps the later stages valid.
    return run_stage(conf, 'dedup', 'decontaminate', corpora,
                     lambda corpus, i, src: MaskFn(shard_codes[src], LABELS), overwrite=overwrite)
