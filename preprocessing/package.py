"""Pack corpora as line-aligned Greek and English text files, one zip for the originals, one for the cleaned data.

    python preprocessing/package.py --config config/my_config_local.yaml --kind original
    python preprocessing/package.py --config config/my_config_local.yaml --kind cleaned

The corpora come from config/package_list.txt (`--list` for another file). Writes
{dataset_path}/{pair}/packages/el-en_{kind}_{date}.zip, with one folder per corpus:

    original   every file of the OPUS archive, unchanged: {corpus}.el-en.el and {corpus}.el-en.en (line i of one
               is the translation of line i of the other), the .ids/.xml alignment file when OPUS has one,
               README and LICENSE.
    cleaned    the `quality` stage: {corpus}.el and {corpus}.en (line-aligned, normalized text) and
               {corpus}.meta.tsv (the same lines: OPUS document and line number, tier, language-ID and quality
               scores), plus the archive's README and LICENSE.

Both zips hold a MANIFEST.md: the pairs per corpus, and the corpora of the list that are not in the zip, with
the reason. The cleaned data was deduplicated across all corpora (a pair repeated in several corpora is kept
in the highest-priority one only) and had every pair of the test sets removed, so a corpus's cleaned file is
not that corpus filtered on its own; the union of the files has no duplicates.
"""
import sys
import os
from os.path import dirname
sys.path.insert(0, dirname(dirname(os.path.abspath(__file__))))

import argparse
import glob
import json
import shutil
import time
import zipfile
from typing import List, Tuple

from config.parser import Parser
from nmt_utils.environment import set_environment
from preprocessing import paths
from preprocessing.shards import read_shard

CHUNK = 16 * 1024 * 1024
META = ['doc_id', 'line_id', 'tier', 'lid_el', 'lid_en', 'labse', 'bicleaner']


def read_list(path: str) -> List[str]:
    with open(path, encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip() and not line.startswith('#')]


def opus_archive(conf, corpus: str) -> str:
    found = glob.glob(os.path.join(paths.root(conf), 'downloads', corpus, '*', f'{conf.pair}.txt.zip'))
    return found[0] if found else ''


def missing_reason(conf, corpus: str, kind: str) -> str:
    entry = conf.registry.get(corpus)
    if entry is None:
        return 'not in config/corpora.yaml'
    if not getattr(entry, 'enabled', True):
        return f'excluded from the pipeline: {entry.note}' if entry.note else 'excluded from the pipeline'
    if kind == 'original':
        return 'not downloaded'
    return 'no quality-stage output'


def add_original(conf, out: zipfile.ZipFile, corpus: str) -> int:
    lines = 0
    with zipfile.ZipFile(opus_archive(conf, corpus)) as archive:
        for info in archive.infolist():
            name = info.filename
            member = zipfile.ZipInfo(f'{corpus}/{name}', date_time=info.date_time)  # keep the OPUS dates
            member.compress_type = zipfile.ZIP_DEFLATED
            with archive.open(info) as src, out.open(member, 'w', force_zip64=True) as dst:
                while True:
                    block = src.read(CHUNK)
                    if not block:
                        break
                    if name.endswith(f'.{conf.pair}.en'):
                        lines += block.count(b'\n')
                    dst.write(block)
    return lines


def add_cleaned(conf, out: zipfile.ZipFile, corpus: str) -> int:
    files = paths.shard_files(paths.stage_dir(conf, 'quality', corpus))
    tmp = {name: os.path.join(conf.tmpdir, f'package-{corpus}.{name}') for name in ('el', 'en', 'meta.tsv')}
    pairs = 0
    # A zip takes one open member at a time, so the three files are written beside it, then added.
    with open(tmp['el'], 'w', encoding='utf-8') as el, open(tmp['en'], 'w', encoding='utf-8') as en, \
            open(tmp['meta.tsv'], 'w', encoding='utf-8') as meta:
        meta.write('\t'.join(META) + '\n')
        for f in files:
            df = read_shard(f)
            if not len(df):
                continue
            for column in ('el', 'en'):  # normalized text has no tabs or newlines; checked, not assumed
                assert not df[column].str.contains('[\t\n\r]', regex=True).any(), f'{f}: {column} has a line break'
            el.write('\n'.join(df['el']) + '\n')
            en.write('\n'.join(df['en']) + '\n')
            df.reindex(columns=META).to_csv(meta, sep='\t', header=False, index=False, float_format='%.4f',
                                            na_rep='')
            pairs += len(df)
    for name, path in tmp.items():
        out.write(path, f'{corpus}/{corpus}.{name}')
        os.remove(path)

    archive = opus_archive(conf, corpus)  # the licence and citation of the source travel with the data
    if archive:
        with zipfile.ZipFile(archive) as opus:
            for name in ('README', 'LICENSE'):
                if name in opus.namelist():
                    out.writestr(f'{corpus}/{name}', opus.read(name))
    return pairs


def manifest(kind: str, included: List[Tuple[str, int]], missing: List[Tuple[str, str]]) -> str:
    total = sum(n for _, n in included)
    lines = [f'# el-en corpora: {kind}', '', f'Written {time.strftime("%Y-%m-%d %H:%M")}. '
             f'{len(included)} corpora, {total:,} sentence pairs.', '']
    if kind == 'original':
        lines += ['Each folder holds the OPUS archive of the corpus unchanged: `{corpus}.el-en.el` and '
                  '`{corpus}.el-en.en` are line-aligned (line i of one is the translation of line i of the other), '
                  'one sentence per line, UTF-8. README and LICENSE give the source, the citation and the licence.', '']
    else:
        lines += ['Each folder holds the filtered pairs of the corpus: `{corpus}.el` and `{corpus}.en` are '
                  'line-aligned, one sentence per line, UTF-8, normalized (Unicode NFC, Greek-specific fixes; '
                  'casing and punctuation kept). `{corpus}.meta.tsv` has one row per line (after its header): the '
                  'OPUS document and line number, the tier, the language-ID scores and the quality scores (LaBSE, '
                  'Bicleaner-AI). README and LICENSE are those of the OPUS archive.', '',
                  'The filtering removed duplicates across all corpora (a pair found in several corpora is kept '
                  'in the highest-priority one only) and every pair overlapping the test sets (FLORES-200, '
                  'NTREX-128 and held-out parts of Europarl, EMEA, TED2020 and SETIMES). A corpus\'s file is '
                  'therefore not that corpus filtered on its own; together the files have no duplicates.', '']
    lines += ['| Corpus | Pairs |', '| --- | ---: |'] + [f'| {c} | {n:,} |' for c, n in included]
    if missing:
        lines += ['', '## Not included', '', '| Corpus | Reason |', '| --- | --- |'] + \
                 [f'| {c} | {r} |' for c, r in missing]
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default=None)
    p.add_argument('--exp', type=int, default=None)
    p.add_argument('--kind', choices=['original', 'cleaned'], required=True)
    p.add_argument('--list', default=os.path.join(dirname(dirname(os.path.abspath(__file__))), 'config',
                                                  'package_list.txt'))
    p.add_argument('--compresslevel', type=int, default=6)
    a = p.parse_args()
    conf = Parser().get_args(a.exp, config_path=a.config)
    set_environment(conf)

    corpora = read_list(a.list)
    available, missing = [], []
    for corpus in corpora:
        if a.kind == 'original':
            ok = corpus in conf.registry and bool(opus_archive(conf, corpus))
        else:
            ok = corpus in conf.registry and os.path.exists(
                os.path.join(paths.stage_dir(conf, 'quality', corpus), '_stats.json'))
        if ok:
            available.append(corpus)
        else:
            missing.append((corpus, missing_reason(conf, corpus, a.kind)))
    print(f'[package] {a.kind}: {len(available)} of {len(corpora)} corpora; missing: {[c for c, _ in missing]}')

    folder = os.path.join(paths.root(conf), 'packages')
    os.makedirs(folder, exist_ok=True)
    os.makedirs(conf.tmpdir, exist_ok=True)
    target = os.path.join(folder, f'{conf.pair}_{a.kind}_{time.strftime("%Y%m%d")}.zip')
    partial = target + '.partial'

    included = []
    started = time.time()
    with zipfile.ZipFile(partial, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=a.compresslevel,
                         allowZip64=True) as out:
        for i, corpus in enumerate(available, 1):
            n = add_original(conf, out, corpus) if a.kind == 'original' else add_cleaned(conf, out, corpus)
            included.append((corpus, n))
            print(f'[package] {i}/{len(available)} {corpus}: {n:,} pairs ({time.time() - started:,.0f}s)', flush=True)
        text = manifest(a.kind, included, missing)
        out.writestr('MANIFEST.md', text)
    os.replace(partial, target)
    with open(target.replace('.zip', '.MANIFEST.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    print(f'[package] wrote {target}: {os.path.getsize(target) / 1e9:,.1f} GB, '
          f'{sum(n for _, n in included):,} pairs, {time.time() - started:,.0f}s')


if __name__ == '__main__':
    main()
