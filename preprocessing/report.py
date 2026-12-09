"""Removal-rate tables (plan section 3, "Check every step by eye"), a sample viewer and a score viewer.

    python preprocessing/report.py table
    python preprocessing/report.py inspect --stage rules --corpus HPLT --kind removed --reason numbers -n 20
    python preprocessing/report.py bands --corpus QED --column labse --edges 0.5 0.6 0.7 0.8 -n 8

`bands` shows which share of a scored corpus falls in each score band, with a few pairs from each, so that the
thresholds of the quality step can be set by reading what they would remove.
"""
import sys
import os
from os.path import dirname
sys.path.insert(0, dirname(dirname(os.path.abspath(__file__))))

import argparse
from typing import List, Optional

import numpy as np
import pandas as pd

from config.parser import Parser, TIERS
from preprocessing import paths
from preprocessing.shards import KEPT_SAMPLES, REMOVED_SAMPLES, read_shard, read_stats


def table(conf, corpora: List[str], stages: Optional[List[str]] = None, out: Optional[str] = None):
    all_stages = stages or paths.STAGES
    counts, reasons = [], []
    for corpus in corpora:
        row = {'corpus': corpus, 'tier': conf.registry[corpus].tier}
        for stage in all_stages:
            stats = read_stats(paths.stage_dir(conf, stage, corpus))
            row[stage] = stats['out'] if stats else None
            if stats and stage == 'raw':
                row['raw_in'] = stats['in']
            for reason, n in (stats['removed'].items() if stats else []):
                reasons.append({'stage': stage, 'corpus': corpus, 'reason': reason, 'removed': n,
                                'pct_of_step_input': round(100 * n / max(stats['in'], 1), 2)})
        counts.append(row)

    counts = pd.DataFrame(counts).drop(columns=['raw_in'], errors='ignore')
    stages = [s for s in all_stages if counts[s].notna().any()]
    assert stages, f'No stage of {all_stages} has run for {corpora}'
    totals = counts.groupby('tier', sort=False)[stages].sum(min_count=1).reset_index()
    totals['corpus'] = 'TOTAL ' + totals['tier']
    totals = totals.sort_values('tier', key=lambda t: t.map(TIERS.index))
    counts = pd.concat([counts, totals], ignore_index=True)[['corpus', 'tier'] + stages]

    removal = counts[['corpus', 'tier']].copy()
    for prev, stage in zip(stages, stages[1:]):
        removal[f'{stage} %'] = (100 * (1 - counts[stage] / counts[prev])).round(1)
    removal['kept %'] = (100 * counts[stages[-1]] / counts[stages[0]]).round(1)

    out = out or paths.report_dir(conf)
    os.makedirs(out, exist_ok=True)
    counts.to_csv(os.path.join(out, 'counts.csv'), index=False)
    removal.to_csv(os.path.join(out, 'removal_rates.csv'), index=False)
    pd.DataFrame(reasons).to_csv(os.path.join(out, 'removal_reasons.csv'), index=False)
    with open(os.path.join(out, 'removal_rates.md'), 'w', encoding='utf-8') as f:
        f.write('## Pairs after each step\n\n' + counts.to_markdown(index=False, floatfmt=',.0f') + '\n\n')
        f.write('## Removed at each step (% of that step\'s input)\n\n' + removal.to_markdown(index=False) + '\n')

    print(removal.to_string(index=False))
    print(f'\nWritten to {out}')
    return counts, removal


def inspect(conf, stage: str, corpus: str, kind: str = 'removed', reason: str = None, n: int = 20):
    folder = paths.stage_dir(conf, stage, corpus)
    df = read_shard(os.path.join(folder, REMOVED_SAMPLES if kind == 'removed' else KEPT_SAMPLES))
    if reason:
        assert kind == 'removed', '--reason only applies to removed pairs'
        df = df[df['reason'] == reason]
    for row in df.head(n).itertuples():
        tag = f' [{row.reason}]' if kind == 'removed' else ''
        print(f'--- {corpus} line {row.line_id}{tag}\nEL: {row.el}')
        if hasattr(row, 'en'):  # the TTS stages keep Greek only
            print(f'EN: {row.en}')
    if kind == 'removed' and 'reason' in df:
        print(f'\nReasons in sample: {df["reason"].value_counts().to_dict()}')


def bands(conf, corpus: str, stage: str = 'score', column: str = 'labse', edges: Optional[List[float]] = None,
          n: int = 8, width: int = 160):
    """Share of the pairs in each band of `column`, with `n` random pairs per band from one shard.

    Without the shards (only the summary bundle of preprocessing/export.py was copied), the shares come from
    reports/score_distribution.csv, in steps of 0.01, and the pairs from reports/score_band_samples.parquet.
    """
    files = paths.shard_files(paths.stage_dir(conf, stage, corpus))
    edges = [-np.inf] + sorted(edges or [0.5, 0.6, 0.7, 0.8, 0.9]) + [np.inf]
    if not files and stage == 'score':
        return bands_from_export(conf, corpus, column, edges, n, width)
    assert files, f'No shards for {corpus} in stage {stage}'

    scores = np.concatenate([read_shard(f, [column])[column].to_numpy() for f in files])
    assert not np.isnan(scores).all(), f'{corpus} has no {column} scores in stage {stage}'
    sample = read_shard(files[conf.seed % len(files)], ['el', 'en', column])

    for low, high in zip(edges, edges[1:]):
        share = 100 * ((scores >= low) & (scores < high)).mean()
        print(f'\n===== {corpus} {column} in [{low}, {high}): {share:.1f}% of {len(scores):,} pairs =====')
        band = sample[(sample[column] >= low) & (sample[column] < high)]
        for row in band.sample(n=min(n, len(band)), random_state=conf.seed).itertuples():
            print(f'{getattr(row, column):.2f}  EL: {row.el[:width]}\n      EN: {row.en[:width]}')


def bands_from_export(conf, corpus: str, column: str, edges: List[float], n: int, width: int):
    out = paths.report_dir(conf)
    histogram, samples = os.path.join(out, 'score_distribution.csv'), os.path.join(out, 'score_band_samples.parquet')
    assert os.path.exists(histogram), f'No score shards for {corpus} and no {histogram}: nothing to show'
    dist = pd.read_csv(histogram)
    dist = dist[(dist['corpus'] == corpus) & (dist['column'] == column)]
    assert len(dist), f'{corpus} has no {column} scores in {histogram}'
    rows = pd.read_parquet(samples) if os.path.exists(samples) else pd.DataFrame(columns=['corpus', column])
    rows = rows[(rows['corpus'] == corpus) & rows[column].notna()]
    total = dist['pairs'].sum()
    print(f'(from the exported summary: shares in steps of 0.01; pairs drawn from {len(rows)} band samples)')

    for low, high in zip(edges, edges[1:]):
        in_band = (dist['low'] >= round(low, 2) - 1e-9) & (dist['low'] < round(high, 2) - 1e-9)
        share = 100 * dist.loc[in_band, 'pairs'].sum() / total
        print(f'\n===== {corpus} {column} in [{low}, {high}): {share:.1f}% of {total:,} pairs =====')
        band = rows[(rows[column] >= low) & (rows[column] < high)]
        for row in band.sample(n=min(n, len(band)), random_state=conf.seed).itertuples():
            print(f'{getattr(row, column):.2f}  EL: {row.el[:width]}\n      EN: {row.en[:width]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['table', 'inspect', 'bands'])
    parser.add_argument('--exp', type=int, default=0)
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--corpora', nargs='+', default=None)
    parser.add_argument('--stage', choices=paths.STAGES + paths.TTS_STAGES, default=None,
                        help='default: rules for inspect, score for bands')
    parser.add_argument('--corpus', type=str, default=None)
    parser.add_argument('--kind', choices=['kept', 'removed'], default='removed')
    parser.add_argument('--reason', type=str, default=None)
    parser.add_argument('--column', choices=['labse', 'bicleaner', 'lid_el', 'lid_en'], default='labse')
    parser.add_argument('--edges', nargs='+', type=float, default=None, help='band limits for bands')
    parser.add_argument('-n', type=int, default=None, help='pairs to print: 20 for inspect, 8 per band for bands')
    args = parser.parse_args()

    conf = Parser().get_args(args.exp, args.config)
    if args.command == 'table':
        table(conf, conf.get_corpora(args.corpora))
    elif args.command == 'inspect':
        inspect(conf, args.stage or 'rules', args.corpus, args.kind, args.reason, args.n or 20)
    else:
        bands(conf, args.corpus, args.stage or 'score', args.column, args.edges, args.n or 8)
