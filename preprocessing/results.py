"""Statistics and plots of a finished run: where the pairs went, and what the filtered corpus looks like.

    python preprocessing/results.py --config config/my_config_local.yaml
    python preprocessing/results.py --config config/my_config_local.yaml --top 30 --out ~/el-en-results

Reads every stage's _stats.json, and two columns of the score and quality shards (LaBSE scores, word counts),
so it takes a few minutes on the full run. Writes to {root}/reports/results/ (or --out):

  summary.md                  the headline numbers and the tables below, in one page
  corpora.csv                 per corpus: raw pairs, removed by each step, kept, median LaBSE and length
  tiers.csv, domains.csv      the same, summed per tier and per domain
  reasons.csv                 pairs removed per step and reason, per corpus
  histograms.csv              LaBSE (before and after the cut) and Greek/English words, per corpus and bin
  where_pairs_go_tiers.png    each tier's pairs, split into kept and removed by each step
  where_pairs_go_corpora.png  the same for the --top largest corpora
  kept_by_corpus.png          pairs in the filtered corpus, per corpus
  kept_by_domain.png          pairs in the filtered corpus, per domain
  labse_by_tier.png           LaBSE scores of every scored pair, per tier, with the tier's threshold
  length_by_tier.png          Greek words per pair in the filtered corpus, per tier
  removal_reasons.png         the reasons that removed the most pairs

The CSV files are the table view of every figure. Needs matplotlib.
"""
import sys
import os
from os.path import dirname
sys.path.insert(0, dirname(dirname(os.path.abspath(__file__))))

import argparse
import glob
import json
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from config.parser import Parser, TIERS
from nmt_utils.environment import worker_count
from preprocessing import paths
from preprocessing.shards import read_stats

LABSE_BINS = 100            # 0.01 wide
MAX_WORDS = 150             # longer pairs are counted in the last bin (rules.max_words is 150)
# Removal groups, in the order the stacked bars draw them (after 'kept').
GROUPS = ['kept', 'duplicates', 'rules', 'below Bicleaner threshold', 'below LaBSE threshold', 'size cap',
          'other steps']
SCORES = ['labse', 'bicleaner']
OTHER_STEPS = ['normalize', 'decontaminate', 'langid', 'score']

# Reference palette (dataviz skill, light mode), categorical slots in fixed order; validated as a set.
INK, INK2, GRID, AXIS, SURFACE = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#ffffff'
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']
OTHER = '#a3a3a3'  # the fold-in group is neutral, not a seventh hue
GROUP_COLORS = {**dict(zip(GROUPS[:-1], SERIES)), 'other steps': OTHER}


# ---------------------------------------------------------------------------------------------- counts

def group_of(stage: str, reason: str) -> str:
    if stage == 'dedup':
        return 'duplicates'
    if stage == 'rules':
        return 'rules'
    if stage == 'quality':
        if reason in ('over_cap', 'over_budget'):
            return 'size cap'
        return 'below Bicleaner threshold' if reason == 'below_bicleaner' else 'below LaBSE threshold'
    return 'other steps'


def count_table(conf, corpora: List[str]):
    """Per corpus: raw, kept and removed per group; per corpus, step and reason: removed."""
    rows, reasons = [], []
    for corpus in corpora:
        c = conf.registry[corpus]
        raw = read_stats(paths.stage_dir(conf, 'raw', corpus))
        row = {'corpus': corpus, 'tier': c.tier, 'domain': c.domain, 'raw': raw['out'] if raw else 0}
        row.update({g: 0 for g in GROUPS})
        for stage in paths.STAGES[1:]:
            stats = read_stats(paths.stage_dir(conf, stage, corpus))
            if not stats:
                continue
            for reason, n in stats['removed'].items():
                row[group_of(stage, reason)] += n
                reasons.append({'corpus': corpus, 'tier': c.tier, 'stage': stage, 'reason': reason, 'removed': n})
        quality = read_stats(paths.stage_dir(conf, 'quality', corpus))
        row['kept'] = quality['out'] if quality else 0
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(reasons)


# ---------------------------------------------------------------------------------------------- histograms

def shard_histograms(task):
    stage, corpus, path = task
    names = pq.read_schema(path).names
    scores = [c for c in SCORES if c in names]
    columns = scores + (['el_words', 'en_words'] if stage == 'quality' else [])
    table = pq.read_table(path, columns=columns)
    out = {}
    for column in scores:  # both scores are in [0, 1]; a score that was not computed is null
        values = table.column(column).to_numpy(zero_copy_only=False).astype(np.float64)
        values = values[~np.isnan(values)]
        if len(values):
            out[column] = np.histogram(np.clip(values, 0, 1 - 1e-9), bins=LABSE_BINS, range=(0, 1))[0]
    for column in columns[len(scores):]:
        words = table.column(column).to_numpy(zero_copy_only=False).astype(np.int64)
        out[column] = np.bincount(np.clip(words, 0, MAX_WORDS), minlength=MAX_WORDS + 1)
    return stage, corpus, out


def histograms(conf, corpora: List[str]) -> Dict:
    """{(stage, column): {corpus: counts}} for the LaBSE and Bicleaner scores of the score and quality stages,
    and the word counts of the quality stage."""
    tasks = [(stage, corpus, f) for stage in ('score', 'quality') for corpus in corpora
             for f in paths.shard_files(paths.stage_dir(conf, stage, corpus))]
    result: Dict = {}
    with ProcessPoolExecutor(max_workers=worker_count(conf.num_workers, 1.0)) as executor:
        for stage, corpus, out in tqdm(executor.map(shard_histograms, tasks, chunksize=2), total=len(tasks),
                                       desc='[results] reading scores and lengths', ncols=100):
            for column, counts in out.items():
                bucket = result.setdefault((stage, column), {})
                bucket[corpus] = bucket.get(corpus, 0) + counts
    return result


def median_of(counts, centers) -> float:
    counts = np.asarray(counts)
    if counts.sum() == 0:
        return float('nan')
    return float(centers[np.searchsorted(np.cumsum(counts), counts.sum() / 2)])


LABSE_CENTERS = (np.arange(LABSE_BINS) + 0.5) / LABSE_BINS
WORD_CENTERS = np.arange(MAX_WORDS + 1)


def add_medians(table: pd.DataFrame, key: str, members: Dict[str, List[str]], hist: Dict):
    """Median LaBSE and Bicleaner (scored, kept) and median words (kept) of each row's corpora."""
    def summed(stage, column, names):
        found = [hist.get((stage, column), {}).get(n) for n in names]
        found = [f for f in found if f is not None]
        return np.sum(found, axis=0) if found else np.zeros(1)
    for score in SCORES:
        for stage, when in (('score', 'scored'), ('quality', 'kept')):
            table[f'{score}_median_{when}'] = [round(median_of(summed(stage, score, members[k]), LABSE_CENTERS), 2)
                                               for k in table[key]]
    table['el_words_median_kept'] = [median_of(summed('quality', 'el_words', members[k]), WORD_CENTERS)
                                     for k in table[key]]
    table['en_words_median_kept'] = [median_of(summed('quality', 'en_words', members[k]), WORD_CENTERS)
                                     for k in table[key]]


# ---------------------------------------------------------------------------------------------- plots

def millions(n: float) -> str:
    if n >= 1e6:
        return f'{n / 1e6:.1f}M'
    if n >= 1e3:
        return f'{n / 1e3:.0f}K'
    return f'{n:.0f}'


def plural(n: int) -> str:
    return f'{n} corpus' if n == 1 else f'{n} corpora'


def label_ink(hex_color: str) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return '#0b0b0b' if 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] > 0.25 else '#ffffff'


def style(plt):
    plt.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
        'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'axes.titlecolor': INK, 'axes.titlesize': 12,
        'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
        'axes.axisbelow': True, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
        'legend.frameon': False, 'legend.labelcolor': INK2, 'font.size': 10})


def stacked_shares(plt, table: pd.DataFrame, labels: List[str], title: str, path: str):
    """100% stacked bars: each row's raw pairs split into kept and the removal groups."""
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(figsize=(10, 1.4 + 0.42 * len(table)))
    for i, (_, row) in enumerate(table.iterrows()):
        left = 0.0
        for group in GROUPS:
            share = 100.0 * row[group] / row['raw'] if row['raw'] else 0.0
            if share <= 0:
                continue
            color = GROUP_COLORS[group]
            ax.barh(i, share, left=left, height=0.62, color=color, edgecolor=SURFACE, linewidth=1.5)
            if share >= 7:
                ax.text(left + 1, i, f'{share:.0f}%', va='center', ha='left', fontsize=8, color=label_ink(color))
            left += share
    ax.set_yticks(range(len(table)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel('% of the raw pairs')
    ax.grid(axis='y', visible=False)
    ax.set_title(title)
    present = [g for g in GROUPS if table[g].sum() > 0]  # e.g. no size cap: no empty legend entry
    ax.legend(handles=[Patch(color=GROUP_COLORS[g], label=g) for g in present], loc='upper center',
              bbox_to_anchor=(0.5, -0.5 / len(table) - 0.06), ncols=min(len(present), 4), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def ranked_bars(plt, labels: List[str], values: List[float], title: str, xlabel: str, path: str):
    fig, ax = plt.subplots(figsize=(9, 1.2 + 0.32 * len(values)))
    ax.barh(range(len(values)), values, height=0.6, color=SERIES[0])
    top = max(values) if values else 1
    for y, v in enumerate(values):
        ax.text(v + top * 0.01, y, millions(v), va='center', ha='left', fontsize=8, color=INK)
    ax.set_yticks(range(len(values)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, top * 1.12)
    ax.xaxis.set_major_formatter(lambda x, _: millions(x))
    ax.set_xlabel(xlabel)
    ax.grid(axis='y', visible=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def small_multiples(plt, panels, centers, width, xlabel, title, path, marks=None, xlim=None):
    """One histogram per panel, as % of the panel's pairs. panels: [(name, counts, note)]."""
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 1.0 + 1.7 * len(panels)), sharex=True, sharey=True)
    axes = [axes] if len(panels) == 1 else list(axes)
    for ax, (name, counts, note) in zip(axes, panels):
        counts = np.asarray(counts, dtype=float)
        ax.bar(centers, 100 * counts / max(counts.sum(), 1), width=width, color=SERIES[0],
               edgecolor=SURFACE, linewidth=0.5)
        if marks and name in marks:
            ax.axvline(marks[name], color=INK2, linewidth=1, linestyle='--')
        ax.set_title(f'{name}   {note}', fontsize=10)
        ax.set_ylabel('% of pairs')
        ax.grid(axis='x', visible=False)
    if xlim:
        axes[-1].set_xlim(*xlim)
    axes[-1].set_xlabel(xlabel)
    fig.suptitle(title, x=0.01, ha='left', fontweight='bold', color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plots(conf, out: str, corpora_t: pd.DataFrame, tiers_t: pd.DataFrame, domains_t: pd.DataFrame,
          reasons: pd.DataFrame, hist: Dict, tier_members: Dict[str, List[str]], top: int) -> List[str]:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit('matplotlib is missing: pip install matplotlib (the tables were written)')
    style(plt)
    written = []

    def save(name):
        written.append(os.path.join(out, name))
        return written[-1]

    rows = tiers_t[tiers_t['tier'] != 'all']
    labels = [f'{r.tier}  ({plural(r.corpora)})  {millions(r.raw)} -> {millions(r.kept)}' for r in rows.itertuples()]
    total = tiers_t[tiers_t['tier'] == 'all'].iloc[0]
    labels.append(f'all  ({plural(total.corpora)})  {millions(total.raw)} -> {millions(total.kept)}')
    stacked_shares(plt, pd.concat([rows, tiers_t[tiers_t['tier'] == 'all']]), labels,
                   'Where the pairs go, by tier (raw -> kept)', save('where_pairs_go_tiers.png'))

    big = corpora_t.sort_values('raw', ascending=False).head(top)
    stacked_shares(plt, big, [f'{r.corpus} ({r.tier})  {millions(r.raw)} -> {millions(r.kept)}' for r in big.itertuples()],
                   f'Where the pairs go, the {len(big)} largest corpora (raw -> kept)',
                   save('where_pairs_go_corpora.png'))

    kept = corpora_t.sort_values('kept', ascending=False).head(top)
    ranked_bars(plt, [f'{r.corpus} ({r.tier})' for r in kept.itertuples()], kept['kept'].tolist(),
                f'Pairs in the filtered corpus, the {len(kept)} largest contributors', 'pairs kept',
                save('kept_by_corpus.png'))

    dom = domains_t.sort_values('kept', ascending=False)
    ranked_bars(plt, dom['domain'].tolist(), dom['kept'].tolist(), 'Pairs in the filtered corpus, by domain',
                'pairs kept', save('kept_by_domain.png'))

    for score, name in (('labse', 'LaBSE'), ('bicleaner', 'Bicleaner')):
        scored = hist.get(('score', score), {})
        if not scored:
            continue
        thresholds = {t: v for t, v in dict(getattr(conf.filter_args.quality, f'min_{score}') or {}).items()
                      if v is not None}
        panels = []
        for tier in [t for t in TIERS if any(c in scored for c in tier_members.get(t, []))]:
            counts = np.sum([scored[c] for c in tier_members[tier] if c in scored], axis=0)
            threshold = thresholds.get(tier)
            below = counts[:int(round(threshold * LABSE_BINS))].sum() / max(counts.sum(), 1) if threshold else 0
            note = (f'{millions(counts.sum())} scored pairs, median {median_of(counts, LABSE_CENTERS):.2f}'
                    + (f', {100 * below:.1f}% below the threshold {threshold}' if threshold else ''))
            panels.append((tier, counts.reshape(-1, 2).sum(axis=1), note))
        small_multiples(plt, panels, (np.arange(LABSE_BINS // 2) + 0.5) / (LABSE_BINS // 2), 1 / (LABSE_BINS // 2),
                        f'{name} score (dashed: the tier\'s threshold in filter_args.quality.min_{score})',
                        f'{name} scores of every scored pair, by tier (before the quality cut)',
                        save(f'{score}_by_tier.png'), marks=thresholds, xlim=(0, 1))

    panels = []
    for tier in [t for t in TIERS if tier_members.get(t)]:
        counts = np.sum([hist[('quality', 'el_words')][c] for c in tier_members[tier]
                         if c in hist.get(('quality', 'el_words'), {})], axis=0)
        panels.append((tier, counts[1:101], f'{millions(counts.sum())} kept pairs, median '
                                             f'{median_of(counts, WORD_CENTERS):.0f} words, '
                                             f'{100 * counts[101:].sum() / max(counts.sum(), 1):.1f}% over 100'))
    small_multiples(plt, panels, np.arange(1, 101), 1.0, 'Greek words per pair (1-100)',
                    'Sentence length in the filtered corpus, by tier', save('length_by_tier.png'), xlim=(0, 101))

    top_reasons = reasons.groupby(['stage', 'reason'], as_index=False)['removed'].sum()
    top_reasons = top_reasons.sort_values('removed', ascending=False).head(15)
    ranked_bars(plt, [f'{r.stage}: {r.reason}' for r in top_reasons.itertuples()], top_reasons['removed'].tolist(),
                'The reasons that removed the most pairs (all corpora)', 'pairs removed',
                save('removal_reasons.png'))
    return written


# ---------------------------------------------------------------------------------------------- summary

def sets_table(conf) -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(paths.root(conf), 'sets', '*', '_composition.json'))):
        with open(path) as f:
            composition = json.load(f)
        name = os.path.basename(os.path.dirname(path))
        by_tier = pd.DataFrame(composition['corpora']).groupby('tier')['pairs'].sum() if composition['corpora'] else {}
        rows.append({'set': name, 'pairs': composition['pairs'],
                     **{f'tier {t}': int(by_tier.get(t, 0)) for t in TIERS}})
    return pd.DataFrame(rows)


def write_summary(path: str, corpora_t, tiers_t, domains_t, reasons, sets_t, figures: List[str]):
    total = tiers_t[tiers_t['tier'] == 'all'].iloc[0]
    numeric = {'floatfmt': ',.2f', 'index': False}
    lines = ['# Filtered OPUS el-en: results', '',
             f'- **{int(total.raw):,} raw pairs** in {int(total.corpora)} corpora -> **{int(total.kept):,} kept** '
             f'({100 * total.kept / max(total.raw, 1):.1f}%)',
             f'- median LaBSE of the kept pairs: {total.labse_median_kept:.2f} '
             f'(of every scored pair: {total.labse_median_scored:.2f})',
             f'- median Bicleaner of the kept pairs: {total.bicleaner_median_kept:.2f} '
             f'(of every scored pair: {total.bicleaner_median_scored:.2f})',
             f'- median length of the kept pairs: {total.el_words_median_kept:.0f} Greek / '
             f'{total.en_words_median_kept:.0f} English words', '',
             '## By tier', '', tiers_t.to_markdown(**numeric), '',
             '## By domain', '', domains_t.sort_values('kept', ascending=False).to_markdown(**numeric), '',
             '## Removal reasons (all corpora)', '',
             reasons.groupby(['stage', 'reason'], as_index=False)['removed'].sum()
                    .sort_values('removed', ascending=False).to_markdown(index=False, floatfmt=',.0f'), '']
    if len(sets_t):
        lines += ['## Training sets (sets/)', '', sets_t.to_markdown(index=False, floatfmt=',.0f'), '']
    lines += ['## Per corpus', '', corpora_t.sort_values('raw', ascending=False).to_markdown(**numeric), '',
              '## Figures', ''] + [f'- `{os.path.basename(f)}`' for f in figures] + ['']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def summed(table: pd.DataFrame, key: str, members: Dict[str, List[str]]) -> pd.DataFrame:
    counts = ['raw'] + GROUPS
    out = table.groupby(key, sort=False)[counts].sum().reset_index()
    out.insert(1, 'corpora', [len(members[k]) for k in out[key]])
    out['kept_pct'] = (100 * out['kept'] / out['raw'].clip(lower=1)).round(1)
    return out


def run(conf, corpora: List[str], out: str, top: int):
    os.makedirs(out, exist_ok=True)
    corpora_t, reasons = count_table(conf, corpora)
    corpora_t = corpora_t[corpora_t['raw'] > 0]
    assert len(corpora_t), 'no corpus has a raw stage yet: run the pipeline first'
    hist = histograms(conf, corpora_t['corpus'].tolist())

    tier_members = {t: corpora_t.loc[corpora_t['tier'] == t, 'corpus'].tolist() for t in TIERS}
    tier_members = {t: m for t, m in tier_members.items() if m}
    domain_members = {d: g['corpus'].tolist() for d, g in corpora_t.groupby('domain')}
    single = {c: [c] for c in corpora_t['corpus']}

    corpora_t['kept_pct'] = (100 * corpora_t['kept'] / corpora_t['raw'].clip(lower=1)).round(1)
    add_medians(corpora_t, 'corpus', single, hist)
    tiers_t = summed(corpora_t, 'tier', tier_members)
    tiers_t = tiers_t.sort_values('tier', key=lambda t: t.map(TIERS.index)).reset_index(drop=True)
    all_row = corpora_t[['raw'] + GROUPS].sum().to_frame().T
    all_row.insert(0, 'tier', 'all')
    all_row.insert(1, 'corpora', len(corpora_t))
    all_row['kept_pct'] = round(100 * all_row['kept'].iloc[0] / max(all_row['raw'].iloc[0], 1), 1)
    tier_members['all'] = corpora_t['corpus'].tolist()
    tiers_t = pd.concat([tiers_t, all_row], ignore_index=True)
    add_medians(tiers_t, 'tier', tier_members, hist)
    domains_t = summed(corpora_t, 'domain', domain_members)
    add_medians(domains_t, 'domain', domain_members, hist)
    sets_t = sets_table(conf)

    corpora_t.to_csv(os.path.join(out, 'corpora.csv'), index=False)
    tiers_t.to_csv(os.path.join(out, 'tiers.csv'), index=False)
    domains_t.to_csv(os.path.join(out, 'domains.csv'), index=False)
    reasons.to_csv(os.path.join(out, 'reasons.csv'), index=False)
    long = []
    for (stage, column), per_corpus in hist.items():
        edges = LABSE_CENTERS - 0.5 / LABSE_BINS if column in SCORES else WORD_CENTERS
        for corpus, counts in per_corpus.items():
            long += [{'stage': stage, 'column': column, 'corpus': corpus, 'bin': round(float(b), 3), 'pairs': int(n)}
                     for b, n in zip(edges, counts) if n]
    pd.DataFrame(long).to_csv(os.path.join(out, 'histograms.csv'), index=False)

    del tier_members['all']
    figures = plots(conf, out, corpora_t, tiers_t, domains_t, reasons, hist, tier_members, top)
    write_summary(os.path.join(out, 'summary.md'), corpora_t, tiers_t, domains_t, reasons, sets_t, figures)
    print(tiers_t[['tier', 'corpora', 'raw', 'kept', 'kept_pct', 'labse_median_kept', 'el_words_median_kept']]
          .to_string(index=False))
    print(f'[results] written to {out}:')
    for name in ['summary.md', 'corpora.csv', 'tiers.csv', 'domains.csv', 'reasons.csv', 'histograms.csv'] + figures:
        print('   ', os.path.join(out, os.path.basename(name)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--exp', type=int, default=0)
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--corpora', nargs='+', default=None, help='default: the corpora of main_args.tiers')
    parser.add_argument('--top', type=int, default=25, help='corpora shown in the per-corpus figures')
    parser.add_argument('--out', type=str, default=None, help='default: {root}/reports/results')
    args = parser.parse_args()
    conf = Parser().get_args(args.exp, args.config)
    run(conf, conf.get_corpora(args.corpora), args.out or os.path.join(paths.report_dir(conf), 'results'), args.top)
