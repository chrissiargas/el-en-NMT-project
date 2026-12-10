"""Parquet shard I/O and the per-shard stage runner shared by every pipeline step.

A step is a picklable `Step`: `fn(df) -> (df, reasons)`, where `reasons` holds '' for each kept row and a
short label for each removed one. `run_stage` applies it to every shard of every corpus in parallel, writes
the kept rows to the next stage, and records counts per reason plus samples of kept and removed pairs.

Resuming is by fingerprint, not by file time. Each output shard records a hash of the step (its class, its
`version` and its settings) and of the fingerprint of its input shard. A shard is skipped only when that hash
is unchanged, so a changed threshold or a changed input re-runs exactly the shards it affects, and re-running
a step that produces the same result leaves everything downstream valid.
"""
import json
import os
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xxhash
from tqdm import tqdm

from nmt_utils.environment import worker_count
from preprocessing import paths

SIDECAR = '_shards'
GB_PER_WORKER = 1.5  # one 500K-row shard as a DataFrame, plus the copies a step makes
STATS = '_stats.json'
KEPT_SAMPLES = '_samples_kept.parquet'
REMOVED_SAMPLES = '_samples_removed.parquet'


def read_shard(path: str, columns: Optional[List[str]] = None) -> pd.DataFrame:
    return pq.read_table(path, columns=columns).to_pandas()


def read_stage(conf, stage: str, corpus: str, columns: Optional[List[str]] = None) -> pd.DataFrame:
    files = paths.shard_files(paths.stage_dir(conf, stage, corpus))
    assert files, f'No shards for {corpus} in stage {stage}'
    return pd.concat([read_shard(f, columns) for f in files], ignore_index=True)


def write_shard(df: pd.DataFrame, path: str):
    table = pa.Table.from_pandas(df, preserve_index=False)
    # All-None columns come out as `null`; make them strings so every shard of a stage shares one schema.
    table = table.cast(pa.schema([
        pa.field(f.name, pa.string() if pa.types.is_null(f.type) else f.type) for f in table.schema
    ]))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    pq.write_table(table, tmp, compression='zstd')
    os.replace(tmp, path)


def write_shards(df: pd.DataFrame, folder: str, shard_size: int) -> List[str]:
    if os.path.exists(folder):
        shutil.rmtree(folder)
    files = []
    for i, start in enumerate(range(0, max(len(df), 1), shard_size)):
        files.append(os.path.join(folder, paths.shard_name(i)))
        write_shard(df.iloc[start:start + shard_size], files[-1])
    return files


def write_json(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def read_stats(folder: str) -> Optional[Dict]:
    path = os.path.join(folder, STATS)
    if not os.path.exists(path):
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def write_jsonl(rows: List[Dict], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def read_jsonl(path: str) -> List[Dict]:
    with open(path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def keep_all(n: int) -> np.ndarray:
    return np.full(n, '', dtype=object)


def fingerprint(*parts) -> str:
    h = xxhash.xxh64()
    for part in parts:
        h.update(part if isinstance(part, bytes) else repr(part).encode('utf-8'))
        h.update(b'\x00')
    return h.hexdigest()


class Step:
    """Base class of the pipeline steps.

    `state()` returns the settings that change the output. Bump `version` when the code of a step changes what
    it writes. Both go into the fingerprint that decides whether a finished shard is still valid.
    """
    version = 1

    def state(self):
        return ()

    def fingerprint(self) -> str:
        return fingerprint(type(self).__name__, self.version, self.state())

    def __call__(self, df: pd.DataFrame):
        raise NotImplementedError


class PassThrough(Step):
    def __call__(self, df: pd.DataFrame):
        return df, keep_all(len(df))


class MaskFn(Step):
    """Applies reasons computed beforehand for a whole corpus (global steps such as dedup and quality).

    Row i gets `labels[codes[i]]`; `labels[0]` must be '' (keep). One byte per row instead of one string.
    """

    def __init__(self, codes: np.ndarray, labels: List[str]):
        assert labels[0] == '', 'labels[0] must be the keep label'
        self.codes = np.asarray(codes, dtype=np.uint8)
        self.labels = list(labels)

    def state(self):
        return self.labels, xxhash.xxh64_hexdigest(self.codes.tobytes())

    def __call__(self, df: pd.DataFrame):
        assert len(df) == len(self.codes), f'{len(df)} rows but {len(self.codes)} reasons'
        return df, np.array(self.labels, dtype=object)[self.codes]


def sample_rows(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return df.sample(n=min(n, len(df)), random_state=seed) if len(df) else df


def sample_by_reason(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if not len(df):
        return df
    return pd.concat([sample_rows(g, n, seed) for _, g in df.groupby('reason', sort=True)], ignore_index=True)


def _sidecar(dst: str, suffix: str) -> str:
    folder, name = os.path.split(dst)
    return os.path.join(folder, SIDECAR, name.replace('.parquet', suffix))


def _process(task):
    fn, src, dst, n_samples, seed, signature = task
    df = read_shard(src)
    n_in = len(df)
    df, reasons = fn(df)
    reasons = np.asarray(reasons, dtype=object)
    assert len(reasons) == len(df) == n_in, 'a step must return one reason per input row'
    keep = reasons == ''

    write_shard(df[keep], dst)
    write_shard(sample_rows(df[keep], n_samples, seed), _sidecar(dst, '.kept.parquet'))
    write_shard(sample_by_reason(df[~keep].assign(reason=reasons[~keep]), n_samples, seed),
                _sidecar(dst, '.removed.parquet'))
    # Written last: a shard without this file, or with another fingerprint, is processed again.
    write_json({'in': n_in, 'out': int(keep.sum()), 'removed': dict(Counter(reasons[~keep].tolist())),
                'fingerprint': signature}, _sidecar(dst, '.json'))
    return dst


def _read_sidecar(shard: str) -> Optional[Dict]:
    path = _sidecar(shard, '.json')
    if not os.path.exists(path):
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def shard_fingerprint(shard: str) -> str:
    """Identifies the content of a shard: the fingerprint it was written with, or size and time for raw shards."""
    stats = _read_sidecar(shard)
    if stats and stats.get('fingerprint'):
        return stats['fingerprint']
    info = os.stat(shard)
    return f'{info.st_size}:{info.st_mtime_ns}'


def _is_done(dst: str, signature: str) -> bool:
    stats = _read_sidecar(dst)
    return os.path.exists(dst) and stats is not None and stats.get('fingerprint') == signature


def written_with(dst: str, signature: str) -> bool:
    """True when the shard `dst` exists and was written with `signature` (a step fingerprint plus its input's)."""
    return _is_done(dst, signature)


def finalize(conf, stage: str, corpus: str):
    """Merge the per-shard stats and samples of one corpus."""
    folder = paths.stage_dir(conf, stage, corpus)
    n_samples, seed = conf.filter_args.samples, conf.seed

    stats = {'in': 0, 'out': 0, 'removed': Counter()}
    kept, removed = [], []
    for dst in paths.shard_files(folder):
        with open(_sidecar(dst, '.json'), 'r', encoding='utf-8') as f:
            s = json.load(f)
        stats['in'] += s['in']
        stats['out'] += s['out']
        stats['removed'].update(s['removed'])
        kept.append(read_shard(_sidecar(dst, '.kept.parquet')))
        removed.append(read_shard(_sidecar(dst, '.removed.parquet')))

    stats['removed'] = dict(stats['removed'].most_common())
    write_json(stats, os.path.join(folder, STATS))
    write_shard(sample_rows(pd.concat(kept, ignore_index=True), n_samples, seed), os.path.join(folder, KEPT_SAMPLES))
    write_shard(sample_by_reason(pd.concat(removed, ignore_index=True), n_samples, seed),
                os.path.join(folder, REMOVED_SAMPLES))

    removed_pct = 100 * (1 - stats['out'] / stats['in']) if stats['in'] else 0.0
    print(f'[{stage}] {corpus}: {stats["in"]:,} -> {stats["out"]:,} ({removed_pct:.1f}% removed)')
    return stats


def run_stage(conf,
              stage: str,
              src_stage: str,
              corpora: List[str],
              make_fn: Callable[[str, int, str], Step],
              overwrite: bool = False,
              num_workers: Optional[int] = None,
              mp_context=None,
              initializer=None,
              initargs=()):
    """Run `make_fn(corpus, shard_index, src_path)` on every shard of `src_stage` and write `stage`.

    Shards whose fingerprint is unchanged are skipped; `overwrite` processes every shard again.
    """
    tasks = []
    for corpus in corpora:
        src_dir = paths.stage_dir(conf, src_stage, corpus)
        dst_dir = paths.stage_dir(conf, stage, corpus)
        src_files = paths.shard_files(src_dir)
        if not src_files:
            print(f'[{stage}] {corpus}: no shards in {src_dir}, skipping')
            continue

        # Drop outputs whose input shard no longer exists (the upstream step was re-sharded).
        src_names = {os.path.basename(f) for f in src_files}
        for dst in paths.shard_files(dst_dir):
            if os.path.basename(dst) not in src_names:
                for stale in [dst] + [_sidecar(dst, suffix) for suffix in ('.json', '.kept.parquet', '.removed.parquet')]:
                    if os.path.exists(stale):
                        os.remove(stale)

        for i, src in enumerate(src_files):
            dst = os.path.join(dst_dir, os.path.basename(src))
            fn = make_fn(corpus, i, src)
            signature = fingerprint(fn.fingerprint(), shard_fingerprint(src))
            if not overwrite and _is_done(dst, signature):
                continue
            tasks.append((fn, src, dst, conf.filter_args.samples, conf.seed + i, signature))

    if corpora:
        print(f'[{stage}] {len(tasks)} shards to process')
    if tasks:
        workers = min(num_workers or worker_count(conf.num_workers, GB_PER_WORKER), len(tasks))
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp_context,
                                 initializer=initializer, initargs=initargs) as executor:
            futures = [executor.submit(_process, task) for task in tasks]
            for future in tqdm(as_completed(futures), total=len(futures), desc=stage, ncols=100, colour='green'):
                future.result()

    return {corpus: finalize(conf, stage, corpus) for corpus in corpora
            if paths.shard_files(paths.stage_dir(conf, stage, corpus))}
