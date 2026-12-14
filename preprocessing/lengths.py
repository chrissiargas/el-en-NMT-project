"""Sentence-length statistics of the corpus before filtering (raw) and after (the quality stage).

    python preprocessing/lengths.py --config config/my_config_local.yaml
    python preprocessing/lengths.py --stages raw rules quality      # any stages, in order
    python preprocessing/lengths.py --corpora Europarl OpenSubtitles

Answers whether the filtered corpus is made of short lines: for each corpus, tier and stage it gives the
percentiles of the Greek and English word counts, the share of pairs in each length band, the share of very
short pairs, and the share of all *words* in each band (a band can hold many pairs but few words, and the
words are what a model trains on). Comparing raw with quality shows whether the filters favour short lines.

A word is a whitespace-separated token, as in the pipeline's el_words and en_words columns.

Writes to {root}/reports/lengths/:
    summary.md                    the tables below, per tier and for the largest corpora
    lengths_tiers.csv             per stage and tier (and all corpora): pairs, percentiles, band shares
    lengths_corpora.csv           the same per stage and corpus
    histograms.csv                pairs per word count (0-200, longer in the last bin), per stage, corpus, side
    length_bands_by_tier.png      share of pairs per length band, raw against kept, per tier
    word_share_by_tier.png        share of all Greek words per length band, raw against kept, per tier
    length_hist_by_tier.png       Greek word counts, raw against kept, per tier
    length_bands_by_corpus.png    share of kept pairs per length band, for the largest corpora
"""
import sys
import os
from os.path import dirname
sys.path.insert(0, dirname(dirname(os.path.abspath(__file__))))

import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from config.parser import Parser, TIERS
from nmt_utils.environment import worker_count
from preprocessing import paths
from preprocessing.results import style, millions, label_ink, INK, INK2, SURFACE

MAX_WORDS = 200                       # longer pairs are counted in the last bin
BANDS = [(1, 3), (4, 7), (8, 15), (16, 30), (31, MAX_WORDS)]
BAND_NAMES = ['1-3 words', '4-7', '8-15', '16-30', '31+']
# Ordinal blue ramp (dataviz reference palette, steps 250/350/500/600/700), validated with --ordinal.
BAND_COLORS = ['#84b9f3', '#519ced', '#2370cd', '#1757ac', '#0e3d7e']
RAW_GRAY = '#a3a3a3'
PERCENTILES = [5, 25, 50, 75, 95, 99]
SIDES = ['el', 'en']


# ---------------------------------------------------------------------------------------------- counting

def shard_counts(task):
    """Word-count histograms of one shard, for each side, and of the longer side of each pair."""
    stage, corpus, path = task
    names = pq.read_schema(path).names
    have_counts = 'el_words' in names and 'en_words' in names
    table = pq.read_table(path, columns=['el_words', 'en_words'] if have_counts else ['el', 'en'])
    if have_counts:
        words = {side: table.column(f'{side}_words').to_numpy(zero_copy_only=False).astype(np.int64) for side in SIDES}
    else:  # raw and early stages have no word counts: count them the way the rules step does
        words = {side: np.fromiter((len(t.split()) for t in table.column(side).to_pylist()), np.int64, table.num_rows)
                 for side in SIDES}
    out = {side: np.bincount(np.clip(words[side], 0, MAX_WORDS), minlength=MAX_WORDS + 1) for side in SIDES}
    out['max'] = np.bincount(np.clip(np.maximum(words['el'], words['en']), 0, MAX_WORDS), minlength=MAX_WORDS + 1)
    out['sum_el'] = int(words['el'].sum())   # exact totals: the histogram clips long pairs
    out['sum_en'] = int(words['en'].sum())
    return stage, corpus, out


def count_all(conf, stages: List[str], corpora: List[str]) -> Dict:
    tasks = [(stage, corpus, f) for stage in stages for corpus in corpora
             for f in paths.shard_files(paths.stage_dir(conf, stage, corpus))]
    assert tasks, f'no shards for stages {stages}: run the pipeline first'
    result: Dict = {}
    with ProcessPoolExecutor(max_workers=worker_count(conf.num_workers, 1.0)) as executor:
        for stage, corpus, out in tqdm(executor.map(shard_counts, tasks, chunksize=1), total=len(tasks),
                                       desc='[lengths] counting words', ncols=100):
            bucket = result.setdefault((stage, corpus), {})
            for key, value in out.items():
                bucket[key] = bucket.get(key, 0) + value
    return result


# ---------------------------------------------------------------------------------------------- statistics

WORDS = np.arange(MAX_WORDS + 1)


def percentile(hist: np.ndarray, q: float) -> float:
    total = hist.sum()
    return float(np.searchsorted(np.cumsum(hist), total * q / 100)) if total else float('nan')


def describe(counts: Dict) -> Dict:
    """One row of statistics from summed histograms."""
    el, en, longer = counts['el'], counts['en'], counts['max']
    pairs = int(el.sum())
    row = {'pairs': pairs}
    if not pairs:
        return row
    for side, hist in (('el', el), ('en', en)):
        row[f'{side}_mean'] = round(counts[f'sum_{side}'] / pairs, 1)
        for q in PERCENTILES:
            row[f'{side}_p{q}'] = percentile(hist, q)
    # Bands by the Greek side; the share of pairs and the share of all Greek words in each band.
    words_in = el * WORDS
    for name, (lo, hi) in zip(BAND_NAMES, BANDS):
        row[f'pairs {name}'] = round(100 * el[lo:hi + 1].sum() / pairs, 2)
    for name, (lo, hi) in zip(BAND_NAMES, BANDS):
        row[f'words {name}'] = round(100 * words_in[lo:hi + 1].sum() / max(words_in.sum(), 1), 2)
    row['one-word pairs %'] = round(100 * longer[:2].sum() / pairs, 2)       # both sides a single word
    row['both sides <= 3 words %'] = round(100 * longer[:4].sum() / pairs, 2)
    row['over 50 words %'] = round(100 * el[51:].sum() / pairs, 2)
    return row


def tables(conf, counts: Dict, stages: List[str], corpora: List[str]):
    def summed(keys):
        keys = [k for k in keys if k in counts]
        if not keys:
            return None
        return {f: sum(counts[k][f] for k in keys) for f in counts[keys[0]]}

    rows_c, rows_t = [], []
    for stage in stages:
        for corpus in corpora:
            if (stage, corpus) in counts:
                rows_c.append({'stage': stage, 'corpus': corpus, 'tier': conf.registry[corpus].tier,
                               **describe(counts[(stage, corpus)])})
        for tier in TIERS + ['all']:
            members = corpora if tier == 'all' else [c for c in corpora if conf.registry[c].tier == tier]
            total = summed([(stage, c) for c in members])
            if total is not None:
                rows_t.append({'stage': stage, 'tier': tier, 'corpora': len(members), **describe(total)})
    return pd.DataFrame(rows_c), pd.DataFrame(rows_t), summed


# ---------------------------------------------------------------------------------------------- plots

def band_bars(plt, rows: List[Dict], labels: List[str], prefix: str, title: str, xlabel: str, path: str):
    """100% stacked bars of the length bands, one bar per row."""
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(figsize=(10, 1.5 + 0.42 * len(rows)))
    for i, row in enumerate(rows):
        left = 0.0
        for name, color in zip(BAND_NAMES, BAND_COLORS):
            share = row.get(f'{prefix} {name}', 0.0)
            if share <= 0:
                continue
            ax.barh(i, share, left=left, height=0.62, color=color, edgecolor=SURFACE, linewidth=1.5)
            if share >= 6:
                ax.text(left + share / 2, i, f'{share:.0f}%', va='center', ha='center', fontsize=8,
                        color=label_ink(color))
            left += share
    ax.set_yticks(range(len(rows)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(xlabel)
    ax.grid(axis='y', visible=False)
    ax.set_title(title)
    ax.legend(handles=[Patch(color=c, label=n) for n, c in zip(BAND_NAMES, BAND_COLORS)], loc='upper center',
              bbox_to_anchor=(0.5, -0.45 / len(rows) - 0.08), ncols=len(BAND_NAMES), fontsize=9,
              title='Greek words per pair', title_fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def hist_panels(plt, panels, path: str, first: str, last: str):
    """Per tier: share of pairs per Greek word count, first stage (gray) against last stage (blue)."""
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 1.0 + 1.8 * len(panels)), sharex=True)
    axes = [axes] if len(panels) == 1 else list(axes)
    x = np.arange(1, 101)
    for ax, (tier, before, after) in zip(axes, panels):
        for hist, color, label, width in ((before, RAW_GRAY, first, 1.6), (after, '#257de0', last, 2.0)):
            if hist is None or not hist.sum():
                continue
            share = 100 * hist[1:101] / hist.sum()
            ax.plot(x, share, color=color, linewidth=width, label=label, drawstyle='steps-mid')
            median = percentile(hist, 50)
            ax.axvline(median, color=color, linewidth=1, linestyle='--')
        ax.set_title(f'{tier}   median: {first} {percentile(before, 50):.0f} words, {last} '
                     f'{percentile(after, 50):.0f} words' if before is not None else tier, fontsize=10)
        ax.set_ylabel('% of pairs')
        ax.grid(axis='x', visible=False)
    axes[0].legend(loc='upper right', fontsize=9)
    axes[-1].set_xlim(0, 101)
    axes[-1].set_xlabel('Greek words per pair (1-100); dashed: medians')
    fig.suptitle(f'Sentence length, {first} against {last}, by tier', x=0.01, ha='left', fontweight='bold', color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plots(out: str, tiers_t: pd.DataFrame, corpora_t: pd.DataFrame, counts: Dict, summed, conf,
          stages: List[str], corpora: List[str], top: int) -> List[str]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style(plt)
    first, last = stages[0], stages[-1]
    written = []
    rows, labels = [], []
    for tier in TIERS + ['all']:
        for stage in (first, last) if first != last else (last,):
            r = tiers_t[(tiers_t.tier == tier) & (tiers_t.stage == stage)]
            if len(r) and r.iloc[0].pairs:
                rows.append(r.iloc[0].to_dict())
                labels.append(f'{tier} {stage}  ({millions(r.iloc[0].pairs)})')
    for prefix, name, title, xlabel in (
            ('pairs', 'length_bands_by_tier.png', f'Pairs per length band, {first} against {last}', '% of the pairs'),
            ('words', 'word_share_by_tier.png', f'Greek words per length band, {first} against {last}',
             '% of all Greek words')):
        written.append(os.path.join(out, name))
        band_bars(plt, rows, labels, prefix, title, xlabel, written[-1])

    panels = []
    for tier in TIERS:
        members = [c for c in corpora if conf.registry[c].tier == tier]
        before = summed([(first, c) for c in members]) if first != last else None
        after = summed([(last, c) for c in members])
        if after is not None:
            panels.append((tier, before['el'] if before else None, after['el']))
    written.append(os.path.join(out, 'length_hist_by_tier.png'))
    hist_panels(plt, panels, written[-1], first, last)

    big = corpora_t[corpora_t.stage == last].sort_values('pairs', ascending=False).head(top)
    written.append(os.path.join(out, 'length_bands_by_corpus.png'))
    band_bars(plt, big.to_dict('records'), [f'{r.corpus} ({r.tier}, {millions(r.pairs)})' for r in big.itertuples()],
              'pairs', f'Pairs per length band, the {len(big)} largest corpora ({last})', '% of the pairs',
              written[-1])
    return written


# ---------------------------------------------------------------------------------------------- summary

def write_summary(path: str, tiers_t: pd.DataFrame, corpora_t: pd.DataFrame, stages: List[str], top: int,
                  figures: List[str]):
    pct = ['el_p5', 'el_p25', 'el_p50', 'el_p75', 'el_p95', 'el_mean', 'en_p50', 'en_mean']
    bands = [f'pairs {n}' for n in BAND_NAMES]
    words = [f'words {n}' for n in BAND_NAMES]
    short = ['one-word pairs %', 'both sides <= 3 words %', 'over 50 words %']
    last = stages[-1]
    big = corpora_t[corpora_t.stage == last].sort_values('pairs', ascending=False).head(top)['corpus']
    per = corpora_t[corpora_t.corpus.isin(big)].copy()
    per['order'] = per.corpus.map({c: i for i, c in enumerate(big)})
    per = per.sort_values(['order', 'stage'], key=lambda s: s.map(stages.index) if s.name == 'stage' else s)
    fmt = {'index': False, 'floatfmt': ',.1f'}
    lines = ['# Sentence lengths', '',
             f'Stages: {", ".join(stages)}. Words are whitespace-separated tokens; the bands go by the Greek side. '
             '"words" columns: the share of all Greek words that pairs of that band hold.', '',
             '## Percentiles by tier (word counts)', '', tiers_t[['stage', 'tier', 'pairs'] + pct].to_markdown(**fmt), '',
             '## Pairs per length band by tier (%)', '', tiers_t[['stage', 'tier'] + bands + short].to_markdown(**fmt), '',
             '## Words per length band by tier (% of all Greek words)', '',
             tiers_t[['stage', 'tier'] + words].to_markdown(**fmt), '',
             f'## The {len(big)} largest corpora ({last})', '',
             per[['corpus', 'stage', 'pairs', 'el_p50', 'en_p50', 'el_p95'] + bands + short].to_markdown(**fmt), '',
             '## Figures', ''] + [f'- `{os.path.basename(f)}`' for f in figures] + ['']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def run(conf, corpora: List[str], stages: List[str], out: str, top: int):
    os.makedirs(out, exist_ok=True)
    counts = count_all(conf, stages, corpora)
    corpora_t, tiers_t, summed = tables(conf, counts, stages, corpora)
    corpora_t.to_csv(os.path.join(out, 'lengths_corpora.csv'), index=False)
    tiers_t.to_csv(os.path.join(out, 'lengths_tiers.csv'), index=False)
    long = [{'stage': stage, 'corpus': corpus, 'side': side, 'words': int(w), 'pairs': int(n)}
            for (stage, corpus), c in counts.items() for side in ('el', 'en') for w, n in enumerate(c[side]) if n]
    pd.DataFrame(long).to_csv(os.path.join(out, 'histograms.csv'), index=False)
    figures = plots(out, tiers_t, corpora_t, counts, summed, conf, stages, corpora, top)
    write_summary(os.path.join(out, 'summary.md'), tiers_t, corpora_t, stages, top, figures)

    show = ['stage', 'tier', 'pairs', 'el_p25', 'el_p50', 'el_p75', 'el_p95', 'pairs 1-3 words', 'words 1-3 words',
            'one-word pairs %', 'over 50 words %']
    print(tiers_t[show].to_string(index=False))
    print(f'[lengths] written to {out}:')
    for name in ['summary.md', 'lengths_tiers.csv', 'lengths_corpora.csv', 'histograms.csv'] + figures:
        print('   ', os.path.join(out, os.path.basename(name)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--exp', type=int, default=0)
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--corpora', nargs='+', default=None, help='default: the corpora of main_args.tiers')
    parser.add_argument('--stages', nargs='+', default=['raw', 'quality'], help='first and last are compared')
    parser.add_argument('--top', type=int, default=20, help='corpora in the per-corpus table and figure')
    parser.add_argument('--out', type=str, default=None, help='default: {root}/reports/lengths')
    args = parser.parse_args()
    unknown = [s for s in args.stages if s not in paths.STAGES]
    assert not unknown, f'unknown stages {unknown}; stages are {paths.STAGES}'
    conf = Parser().get_args(args.exp, args.config)
    run(conf, conf.get_corpora(args.corpora), args.stages,
        args.out or os.path.join(paths.report_dir(conf), 'lengths'), args.top)
