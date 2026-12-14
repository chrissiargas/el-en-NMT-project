"""The filtered corpus as JSON lines: one file per corpus, one pair per line.

    python preprocessing/export_jsonl.py --config config/my_config_local.yaml
    python preprocessing/export_jsonl.py --corpora Europarl DGT --overwrite

Reads stages/quality/{corpus}/part-*.parquet and writes {root}/jsonl/{corpus}.jsonl, plus README.md with the
fields and the pairs per file. Each line is one JSON object:

    {"el": "...", "en": "...", "doc_id": null, "line_id": 2, "corpus": "HPLT", "tier": "B", "el_words": 15,
     "en_words": 19, "lid_el": 0.9999, "lid_en": 0.9975, "labse": 0.882, "bicleaner": 0.853}

Text is UTF-8 (Greek is not escaped), scores are rounded to 4 decimals. Files are written under a temporary
name and renamed when complete, and their line counts are checked against the quality stage's statistics.
An existing complete file is skipped unless --overwrite is given.
"""
import sys
import os
from os.path import dirname
sys.path.insert(0, dirname(dirname(os.path.abspath(__file__))))

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from config.parser import Parser
from nmt_utils.environment import worker_count
from preprocessing import paths

STAGE = 'quality'
FIELDS = [('el', 'Greek sentence (normalized)'), ('en', 'English sentence (normalized)'),
          ('doc_id', 'document in the OPUS archive, where OPUS gives one'), ('line_id', 'line in the OPUS archive'),
          ('corpus', 'OPUS corpus'), ('tier', "quality tier: A, A-, B or B'"),
          ('el_words', 'whitespace-separated words, Greek side'), ('en_words', 'the same, English side'),
          ('lid_el', 'GlotLID probability of the top label, Greek side'), ('lid_en', 'the same, English side'),
          ('labse', 'LaBSE similarity, 0-1'), ('bicleaner', 'Bicleaner-AI score, 0-1')]


def expected_pairs(conf, corpus: str) -> int:
    with open(os.path.join(paths.stage_dir(conf, STAGE, corpus), '_stats.json')) as f:
        return json.load(f)['out']


def export_corpus(conf, corpus: str, out_dir: str) -> tuple:
    target = os.path.join(out_dir, f'{corpus}.jsonl')
    tmp = target + '.tmp'
    rows = 0
    with open(tmp, 'w', encoding='utf-8') as f:
        for shard in paths.shard_files(paths.stage_dir(conf, STAGE, corpus)):
            df = pd.read_parquet(shard)
            if len(df):
                text = df.to_json(orient='records', lines=True, force_ascii=False, double_precision=4)
                f.write(text if text.endswith('\n') else text + '\n')   # pandas versions differ here
                rows += len(df)
    expected = expected_pairs(conf, corpus)
    assert rows == expected, f'{corpus}: wrote {rows} pairs, the quality stage has {expected}'
    os.replace(tmp, target)
    return corpus, rows, os.path.getsize(target)


def count_lines(path: str) -> int:
    with open(path, 'rb') as f:
        return sum(chunk.count(b'\n') for chunk in iter(lambda: f.read(1 << 24), b''))


def write_readme(conf, out_dir: str, corpora):
    rows = []
    for corpus in corpora:
        path = os.path.join(out_dir, f'{corpus}.jsonl')
        if os.path.exists(path):
            rows.append((corpus, conf.registry[corpus].tier, conf.registry[corpus].domain, expected_pairs(conf, corpus),
                         os.path.getsize(path)))
    total = sum(r[3] for r in rows)
    lines = ['# Filtered el-en corpus, JSON lines', '',
             f'One file per corpus, one pair per line, from `stages/{STAGE}/` ({time.strftime("%Y-%m-%d")}). '
             f'{len(rows)} files, {total:,} pairs, {sum(r[4] for r in rows) / 1e9:.1f} GB. '
             'Text is UTF-8; the pairs serve both translation directions. '
             'The evaluation sets (`eval/`) are already removed.', '',
             '## Fields', '', '| Field | Meaning |', '| --- | --- |'] + [f'| `{k}` | {v} |' for k, v in FIELDS] + [
             '', '## Reading', '', '```python', 'import json',
             "with open('Europarl.jsonl', encoding='utf-8') as f:",
             '    for line in f:', '        pair = json.loads(line)', '```', '',
             "With pandas: `pd.read_json('Europarl.jsonl', lines=True)` (small files only); "
             "with Hugging Face: `load_dataset('json', data_files='*.jsonl', streaming=True)`.", '',
             '## Files', '', '| File | Tier | Domain | Pairs | MB |', '| --- | --- | --- | ---: | ---: |']
    lines += [f'| {c}.jsonl | {t} | {d} | {n:,} | {b / 1e6:,.0f} |' for c, t, d, n, b in sorted(rows, key=lambda r: -r[3])]
    lines += [f'| **all** | | | **{total:,}** | {sum(r[4] for r in rows) / 1e6:,.0f} |', '']
    with open(os.path.join(out_dir, 'README.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--exp', type=int, default=0)
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--corpora', nargs='+', default=None, help='default: the corpora of main_args.tiers')
    parser.add_argument('--out', type=str, default=None, help='default: {root}/jsonl')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    conf = Parser().get_args(args.exp, args.config)
    corpora = conf.get_corpora(args.corpora)
    out_dir = args.out or os.path.join(paths.root(conf), 'jsonl')
    os.makedirs(out_dir, exist_ok=True)

    todo = []
    for corpus in corpora:
        target = os.path.join(out_dir, f'{corpus}.jsonl')
        if not args.overwrite and os.path.exists(target) and count_lines(target) == expected_pairs(conf, corpus):
            print(f'[jsonl] {corpus}: complete, skipped')
            continue
        todo.append(corpus)
    todo.sort(key=lambda c: -expected_pairs(conf, c))  # largest first, so the pool finishes evenly

    start = time.time()
    with ProcessPoolExecutor(max_workers=min(worker_count(conf.num_workers, 4.0), max(len(todo), 1))) as pool:
        futures = [pool.submit(export_corpus, conf, corpus, out_dir) for corpus in todo]
        for future in as_completed(futures):
            corpus, rows, size = future.result()
            print(f'[jsonl] {corpus}: {rows:,} pairs, {size / 1e6:,.0f} MB')
    write_readme(conf, out_dir, corpora)
    print(f'[jsonl] {len(todo)} files written in {(time.time() - start) / 60:.1f} min to {out_dir}')


if __name__ == '__main__':
    main()
