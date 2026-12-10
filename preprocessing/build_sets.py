"""Plan section 4: build the Bridge set, the SFT set and the CPO source pool from the quality stage.

Every set stores both languages, so one build serves el->en and en->el; preprocessing/prepare.py picks
the direction. Selection runs on the small numeric columns first and reads the text of chosen rows only.

- bridge: `tier_a_share` random Tier A pairs plus the best-scoring A-/B pairs, both spread over corpora
  by temperature. "Best-scoring" is taken within sentence-length bands (LENGTH_BANDS), so the chosen pairs
  keep their corpus's mix of lengths: LaBSE scores short lines highest, and a plain top-k picked mostly
  one-liners from OpenSubtitles and short lines from ParaCrawl. `is_clean` marks Tier A and pairs with Bicleaner >= `clean_bicleaner`, for the
  noisy-to-clean ending of stage 1.
- sft: the human-translated `sft.corpora` plus the top `web_top_fraction` of each A-/B corpus, within the
  length window, where Bicleaner and LaBSE both pass; best Bicleaner first.
- preference_pool: the next-best SFT candidates, disjoint from sft, as CPO sources.

Without Bicleaner (`scoring.bicleaner_cmd: null`) LaBSE takes its place for ranking, the Bicleaner conditions
are skipped and `is_clean` marks Tier A only.
"""
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from preprocessing import paths
from preprocessing.sampling import allocate
from preprocessing.shards import read_shard, write_json, write_shards

META = ['corpus', 'tier', 'bicleaner', 'labse', 'el_words', 'en_words']
LENGTH_BANDS = [0, 5, 10, 20, 40, np.inf]  # Greek words: 1-5, 6-10, 11-20, 21-40, more


def load_meta(conf, corpus: str) -> pd.DataFrame:
    frames = []
    for f in paths.shard_files(paths.stage_dir(conf, 'quality', corpus)):
        m = read_shard(f, META)
        frames.append(m.assign(shard=f, row=np.arange(len(m))))
    assert frames, f'No quality-stage shards for {corpus}'
    return pd.concat(frames, ignore_index=True)


def gather(selected: pd.DataFrame) -> pd.DataFrame:
    """Attach el/en text to selected metadata rows."""
    if not len(selected):
        return pd.DataFrame(columns=['el', 'en'] + [c for c in selected.columns if c not in ('shard', 'row')])
    parts = []
    for shard, rows in selected.groupby('shard', sort=False):
        text = read_shard(shard, ['el', 'en']).iloc[rows['row'].values].reset_index(drop=True)
        parts.append(pd.concat([text, rows.drop(columns=['shard', 'row']).reset_index(drop=True)], axis=1))
    return pd.concat(parts, ignore_index=True)


def rank_column(conf) -> str:
    return 'bicleaner' if conf.filter_args.scoring.bicleaner_cmd else 'labse'


def best_by_length(pool: pd.DataFrame, quota: int, by_score: str) -> pd.DataFrame:
    """The best `quota` rows by `by_score`, taken in each length band in proportion to the band's size."""
    band = pd.cut(pool['el_words'], LENGTH_BANDS, labels=False, include_lowest=True)
    sizes = band.value_counts()
    exact = sizes / sizes.sum() * quota
    shares = np.floor(exact).astype(int)
    shares[(exact - shares).sort_values(ascending=False).index[:quota - shares.sum()]] += 1  # largest remainders
    return pd.concat([pool[band == b].sort_values(by_score, ascending=False, kind='stable').head(n)
                      for b, n in shares.items() if n])


def take(pools: Dict[str, pd.DataFrame], total: int, temperature: float, by_score: Optional[str],
         seed: int) -> pd.DataFrame:
    """Spread `total` over the corpora; within one, the best rows by `by_score` per length band, or random rows."""
    quotas = allocate({c: len(p) for c, p in pools.items()}, total, temperature)
    picked = []
    for corpus, quota in quotas.items():
        pool = pools[corpus]
        if not quota:
            continue
        if by_score:
            picked.append(best_by_length(pool, quota, by_score))
        else:
            picked.append(pool.sample(n=quota, random_state=seed))
    return pd.concat(picked) if picked else pd.DataFrame(columns=META + ['shard', 'row'])


def save(conf, name: str, selected: pd.DataFrame):
    data = gather(selected).sample(frac=1.0, random_state=conf.seed).reset_index(drop=True)
    folder = paths.set_dir(conf, name)
    write_shards(data, folder, conf.shard_size)

    composition = data.groupby(['tier', 'corpus']).agg(pairs=('el', 'size'), bicleaner=('bicleaner', 'mean'),
                                                       labse=('labse', 'mean'), el_words=('el_words', 'mean'))
    write_json({'pairs': len(data), 'corpora': composition.reset_index().round(3).to_dict(orient='records')},
               os.path.join(folder, '_composition.json'))
    print(f'[sets] {name}: {len(data):,} pairs\n{composition.round(3).to_string()}')


def build_bridge(conf, meta: Dict[str, pd.DataFrame]):
    b, T = conf.set_args.bridge, conf.set_args.temperature
    target_a = int(b.size * b.tier_a_share)

    rank = rank_column(conf)
    tier_a = take({c: m for c, m in meta.items() if conf.registry[c].tier == 'A'}, target_a, T, None, conf.seed)
    web = take({c: m for c, m in meta.items() if conf.registry[c].tier != 'A'}, b.size - target_a, T, rank, conf.seed)

    selected = pd.concat([part for part in (tier_a, web) if len(part)] or [tier_a])
    selected['is_clean'] = selected['tier'] == 'A'
    if rank == 'bicleaner':
        selected['is_clean'] |= selected['bicleaner'] >= b.clean_bicleaner
    save(conf, 'bridge', selected)


def build_sft(conf, meta: Dict[str, pd.DataFrame]):
    s, T = conf.set_args.sft, conf.set_args.temperature
    rank = rank_column(conf)

    pools = {}
    for corpus, m in meta.items():
        tier = conf.registry[corpus].tier
        if corpus not in s.corpora and tier not in ('A-', 'B'):
            continue
        if m[rank].isna().all():
            print(f'[sets] WARNING: {corpus} has no {rank} scores and cannot enter the SFT set; check scoring')
            continue

        ok = m['el_words'].between(s.min_words, s.max_words) & m['en_words'].between(s.min_words, s.max_words) & \
             (m['labse'] >= s.min_labse)
        if rank == 'bicleaner':
            ok &= m['bicleaner'] >= s.min_bicleaner
        if corpus not in s.corpora:
            ok &= m[rank] >= m[rank].quantile(1 - s.web_top_fraction)
        pools[corpus] = m[ok]

    sft = take(pools, s.size, T, rank, conf.seed)
    save(conf, 'sft', sft)

    rest = {c: p.drop(index=sft.index[sft['corpus'] == c]) for c, p in pools.items()}
    save(conf, 'preference_pool', take(rest, conf.set_args.preference_size, T, rank, conf.seed))


def run(conf, corpora: List[str], overwrite: bool = False):
    meta = {corpus: load_meta(conf, corpus) for corpus in corpora}

    build_bridge(conf, meta)
    build_sft(conf, meta)
