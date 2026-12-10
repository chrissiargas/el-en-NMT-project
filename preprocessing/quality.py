"""Step 7: the quality cut. What this step keeps is the filtered corpus.

A pair is kept when its Bicleaner-AI score and its LaBSE score both reach the thresholds of its tier
(`quality.min_bicleaner` and `quality.min_labse`; null skips a check). A corpus can set its own
`min_bicleaner` in config/corpora.yaml (EUbookshop). Both scorers must agree because they fail on different
pairs.

Two optional size limits follow, and both keep the best Bicleaner scores: the `cap` of a corpus (none
sets one now), and `quality.max_pairs`, a budget for the non-A tiers together that is spread over corpora by
temperature so that no single crawl dominates.

When Bicleaner is switched off (`scoring.bicleaner_cmd: null`) its thresholds are skipped and LaBSE ranks.
"""
from typing import List

import numpy as np
import pandas as pd

from preprocessing import paths
from preprocessing.sampling import allocate
from preprocessing.shards import MaskFn, read_shard, run_stage

LABELS = ['', 'below_bicleaner', 'below_labse', 'over_cap', 'over_budget']


def keep_best(codes: np.ndarray, scores: np.ndarray, n: int, label: str):
    """Among the rows still kept, mark all but the `n` best-scoring ones with `label`."""
    kept = np.flatnonzero(codes == 0)
    ranked = kept[np.argsort(-np.nan_to_num(scores[kept], nan=-1.0), kind='stable')]
    codes[ranked[n:]] = LABELS.index(label)


def run(conf, corpora: List[str], overwrite: bool = False):
    q = conf.filter_args.quality
    use_bicleaner = bool(conf.filter_args.scoring.bicleaner_cmd)
    if not use_bicleaner:
        print('[quality] Bicleaner is off (scoring.bicleaner_cmd: null): cutting on LaBSE alone')
    files, sizes, ranking, codes = {}, {}, {}, {}

    for corpus in corpora:
        c = conf.registry[corpus]
        files[corpus] = paths.shard_files(paths.stage_dir(conf, 'score', corpus))
        shards = [read_shard(f, ['bicleaner', 'labse']) for f in files[corpus]]
        sizes[corpus] = [len(s) for s in shards]
        scores = pd.concat(shards, ignore_index=True) if shards else pd.DataFrame({'bicleaner': [], 'labse': []})
        ranking[corpus] = scores['bicleaner' if use_bicleaner else 'labse'].to_numpy()
        codes[corpus] = np.zeros(len(scores), dtype=np.uint8)

        thresholds = {'labse': q.min_labse[c.tier]}
        if use_bicleaner:
            thresholds['bicleaner'] = c.min_bicleaner if c.min_bicleaner is not None else q.min_bicleaner[c.tier]
        for column, threshold in thresholds.items():  # Bicleaner last, so it names the pairs that fail both
            if threshold is None:
                continue
            values = scores[column].to_numpy()
            assert not len(values) or not np.isnan(values).all(), \
                f'{corpus} has no {column} scores: add tier {c.tier} to filter_args.scoring.tiers and run the ' \
                f'score step, or set filter_args.quality.min_{column} to null for this tier'
            codes[corpus][~(values >= threshold)] = LABELS.index(f'below_{column}')  # a missing score fails

        if c.cap is not None:
            keep_best(codes[corpus], ranking[corpus], c.cap, 'over_cap')

    if q.max_pairs:
        available = {c: int((codes[c] == 0).sum()) for c in corpora if conf.registry[c].tier != 'A'}
        for corpus, quota in allocate(available, q.max_pairs, q.temperature).items():
            keep_best(codes[corpus], ranking[corpus], quota, 'over_budget')
            print(f'[quality] {corpus}: {available[corpus]:,} pass the thresholds, budget keeps {quota:,}')

    shard_codes = {}
    for corpus in corpora:
        ends = np.cumsum(sizes[corpus], dtype=np.int64)
        for f, start, end in zip(files[corpus], np.r_[0, ends[:-1]].astype(np.int64), ends):
            shard_codes[f] = codes[corpus][start:end]

    # Global step: a budget depends on every corpus at once, so the masks are always recomputed. Shards whose
    # mask and input did not change are not rewritten.
    return run_stage(conf, 'quality', 'score', corpora,
                     lambda corpus, i, src: MaskFn(shard_codes[src], LABELS), overwrite=overwrite)
