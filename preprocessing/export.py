"""Pack the results of a run for download: a small summary bundle, and stages as one tar per corpus.

    python preprocessing/export.py                          # summary + the filtered corpus (stage quality)
    python preprocessing/export.py --stages quality score   # also every scored pair, to re-tune thresholds locally
    python preprocessing/export.py --summary_only

Writes under {dataset_path}/{pair}/export/:

    {pair}-summary.tar.gz   reports/ (removal tables, score distributions and band samples, the log of every
                            run), the stats and the kept/removed samples of every stage and corpus, the eval
                            sets, the set compositions and the OPUS metadata of every archive. Tens of MB.
    {stage}/{corpus}.tar    the parquet shards of one stage for one corpus (already zstd-compressed), with their
                            stats and fingerprints
    SHA256SUMS              checksums of the files above: `sha256sum -c SHA256SUMS` after copying
    MANIFEST.md             pairs and sizes per file, and how to unpack

Every path inside an archive starts with {pair}/, so unpacking all of them into a local dataset_path rebuilds
the layout that report.py and the pipeline read. A tar whose inputs have not changed is not written again.
"""
import sys
import os
from os.path import dirname
sys.path.insert(0, dirname(dirname(os.path.abspath(__file__))))

import argparse
import glob
import hashlib
import json
import tarfile
import time
from typing import Dict, List

import numpy as np
import pandas as pd

from config.parser import Parser
from preprocessing import paths, report
from preprocessing.shards import KEPT_SAMPLES, REMOVED_SAMPLES, SIDECAR, STATS, read_shard, read_stats, write_json

SCORES = ['labse', 'bicleaner', 'lid_el', 'lid_en']
BIN = 0.01                    # width of the score histogram bins
BAND = 0.1                    # width of the bands that samples are drawn from
SAMPLES_PER_BAND = 25
SAMPLE_SHARDS = 3             # shards per corpus read for the band samples (first, middle, last)


## Score summaries: enough to choose the quality thresholds locally without downloading the score stage
def score_summaries(conf, corpora: List[str]):
    histograms, quantiles, samples = [], [], []
    bins = np.round(np.arange(-1.0, 1.0 + BIN / 2, BIN), 2)
    for corpus in corpora:
        files = paths.shard_files(paths.stage_dir(conf, 'score', corpus))
        if not files:
            continue
        tier = conf.registry[corpus].tier
        scores = pd.concat([read_shard(f, SCORES) for f in files], ignore_index=True)
        for column in SCORES:
            values = scores[column].to_numpy(dtype=np.float64)
            present = values[~np.isnan(values)]
            q = np.quantile(present, [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9]) if len(present) else [np.nan] * 7
            quantiles.append({'corpus': corpus, 'tier': tier, 'column': column, 'pairs': len(values),
                              'missing': int(len(values) - len(present)),
                              'mean': float(present.mean()) if len(present) else np.nan,
                              **{f'p{int(p * 100):02d}': round(float(v), 4)
                                 for p, v in zip([0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9], q)}})
            if len(present):
                counts, _ = np.histogram(np.clip(present, -1.0, 1.0 - 1e-9), bins=bins)
                histograms += [{'corpus': corpus, 'tier': tier, 'column': column, 'low': float(low), 'pairs': int(n)}
                               for low, n in zip(bins[:-1], counts) if n]

        picked = sorted({files[0], files[len(files) // 2], files[-1]})[:SAMPLE_SHARDS]
        rows = pd.concat([read_shard(f, ['el', 'en', 'line_id'] + SCORES) for f in picked], ignore_index=True)
        rows = rows[rows['labse'].notna()]
        rows['band'] = np.round(np.floor(rows['labse'] / BAND) * BAND, 2)
        for _, band in rows.groupby('band'):
            samples.append(band.sample(n=min(SAMPLES_PER_BAND, len(band)), random_state=conf.seed)
                           .assign(corpus=corpus, tier=tier))

    out = paths.report_dir(conf)
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(histograms).to_csv(os.path.join(out, 'score_distribution.csv'), index=False)
    pd.DataFrame(quantiles).to_csv(os.path.join(out, 'score_quantiles.csv'), index=False)
    if samples:
        columns = ['corpus', 'tier', 'band', 'line_id'] + SCORES + ['el', 'en']
        pd.concat(samples, ignore_index=True)[columns].to_parquet(os.path.join(out, 'score_band_samples.parquet'),
                                                                  index=False)
    print(f'[export] score distributions of {len({h["corpus"] for h in histograms})} corpora -> {out}')


## Archives
def signature(files: List[str]) -> str:
    h = hashlib.sha256()
    for f in sorted(files):
        info = os.stat(f)
        h.update(f'{f}\0{info.st_size}\0{info.st_mtime_ns}\0'.encode())
    return h.hexdigest()


def write_tar(target: str, files: List[str], base: str, compress: bool):
    os.makedirs(os.path.dirname(target), exist_ok=True)
    tmp = target + '.tmp'
    with tarfile.open(tmp, 'w:gz' if compress else 'w') as tar:
        for f in sorted(files):
            tar.add(f, arcname=os.path.relpath(f, base))
    os.replace(tmp, target)


def summary_files(conf) -> List[str]:
    root = paths.root(conf)
    patterns = ['reports/**/*', 'eval/*.jsonl', f'stages/*/*/{STATS}', f'stages/*/*/{KEPT_SAMPLES}',
                f'stages/*/*/{REMOVED_SAMPLES}', 'sets/*/_composition.json', 'downloads/*/*/opus.json',
                'tts/**/*.json']
    found = set()
    for pattern in patterns:
        found.update(f for f in glob.glob(os.path.join(root, pattern), recursive=True) if os.path.isfile(f))
    return sorted(found)


def stage_files(conf, stage: str, corpus: str) -> List[str]:
    folder = paths.stage_dir(conf, stage, corpus)
    files = paths.shard_files(folder) + glob.glob(os.path.join(folder, SIDECAR, '*.json'))
    files += [os.path.join(folder, name) for name in (STATS, KEPT_SAMPLES, REMOVED_SAMPLES)]
    return [f for f in files if os.path.exists(f)]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def run(conf, corpora: List[str], stages: List[str], summary_only: bool = False) -> str:
    root = paths.root(conf)
    out = os.path.join(root, 'export')
    state_path = os.path.join(out, '.state.json')
    state: Dict = json.load(open(state_path)) if os.path.exists(state_path) else {'tars': {}, 'sha256': {}}

    corpora = [c for c in corpora if read_stats(paths.stage_dir(conf, 'raw', c))]
    assert corpora, f'No converted corpus under {root}: nothing to export'
    report.table(conf, corpora)
    score_summaries(conf, corpora)

    summary = os.path.join(out, f'{conf.pair}-summary.tar.gz')
    write_tar(summary, summary_files(conf), conf.dataset_path, compress=True)
    print(f'[export] {summary}: {os.path.getsize(summary) / 1e6:,.1f} MB')

    manifest = []
    for stage in ([] if summary_only else stages):
        for corpus in corpora:
            files = stage_files(conf, stage, corpus)
            if not paths.shard_files(paths.stage_dir(conf, stage, corpus)):
                continue
            target = os.path.join(out, stage, f'{corpus}.tar')
            key = os.path.relpath(target, out)
            sig = signature(files)
            if state['tars'].get(key) != sig or not os.path.exists(target):
                write_tar(target, files, conf.dataset_path, compress=False)
                state['tars'][key] = sig
            stats = read_stats(paths.stage_dir(conf, stage, corpus)) or {}
            manifest.append({'file': key, 'stage': stage, 'corpus': corpus, 'tier': conf.registry[corpus].tier,
                             'pairs': stats.get('out'), 'bytes': os.path.getsize(target)})
        done = [m for m in manifest if m['stage'] == stage]
        print(f'[export] {stage}: {len(done)} corpora, {sum(m["pairs"] or 0 for m in done):,} pairs, '
              f'{sum(m["bytes"] for m in done) / 1e9:,.2f} GB in {os.path.join(out, stage)}')

    # Checksums, recomputed only for files that changed.
    files = [summary] + [os.path.join(out, m['file']) for m in manifest]
    sums = {}
    for f in files:
        key, info = os.path.relpath(f, out), os.stat(f)
        cached = state['sha256'].get(key)
        if not cached or cached['size'] != info.st_size or cached['mtime_ns'] != info.st_mtime_ns:
            cached = {'size': info.st_size, 'mtime_ns': info.st_mtime_ns, 'sha256': sha256(f)}
            state['sha256'][key] = cached
        sums[key] = cached['sha256']
    with open(os.path.join(out, 'SHA256SUMS'), 'w') as f:
        f.writelines(f'{digest}  {key}\n' for key, digest in sorted(sums.items()))
    write_json(state, state_path)
    write_manifest(conf, out, summary, manifest)
    print(f'[export] done: {out} (MANIFEST.md says what to download)')
    return out


def write_manifest(conf, out: str, summary: str, manifest: List[Dict]):
    lines = [f'# Export of {paths.root(conf)}', '',
             f'Written {time.strftime("%Y-%m-%d %H:%M %Z")}.', '',
             '| File | What | Pairs | Size |', '| --- | --- | ---: | ---: |',
             f'| `{os.path.basename(summary)}` | reports, logs, stats and samples of every stage, eval sets | | '
             f'{os.path.getsize(summary) / 1e6:,.1f} MB |']
    for stage in dict.fromkeys(m['stage'] for m in manifest):
        rows = [m for m in manifest if m['stage'] == stage]
        lines.append(f'| `{stage}/*.tar` ({len(rows)} files) | stage `{stage}`, one tar per corpus | '
                     f'{sum(m["pairs"] or 0 for m in rows):,} | {sum(m["bytes"] for m in rows) / 1e9:,.2f} GB |')
    lines += ['', 'Unpack into the local `dataset_path` (config/my_config_lab.yaml) and check:', '', '```bash',
              'D=/data-sinno/c.siargkas/datasets/el-en-nmt   # local dataset_path',
              f'sha256sum -c SHA256SUMS && tar -xzf {os.path.basename(summary)} -C $D && '
              'for f in */*.tar; do tar -xf $f -C $D; done',
              'python preprocessing/report.py table --config config/my_config_lab.yaml', '```', '']
    for stage in dict.fromkeys(m['stage'] for m in manifest):
        lines += [f'## {stage}', '', '| Corpus | Tier | Pairs | MB |', '| --- | --- | ---: | ---: |']
        lines += [f'| {m["corpus"]} | {m["tier"]} | {m["pairs"] or 0:,} | {m["bytes"] / 1e6:,.1f} |'
                  for m in manifest if m['stage'] == stage]
        lines.append('')
    with open(os.path.join(out, 'MANIFEST.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--exp', type=int, default=0)
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--corpora', nargs='+', default=None, help='default: corpora of main_args.tiers')
    parser.add_argument('--stages', nargs='+', default=['quality'], choices=paths.STAGES)
    parser.add_argument('--summary_only', action='store_true')
    args = parser.parse_args()

    conf = Parser().get_args(args.exp, args.config)
    run(conf, conf.get_corpora(args.corpora), args.stages, args.summary_only)
