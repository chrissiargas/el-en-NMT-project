"""Download OPUS Moses archives and convert them to the `raw` stage (parquet shards).

    python constructors/opus.py                       # every corpus selected by main_args.tiers
    python constructors/opus.py --corpora Europarl SETIMES
    python constructors/opus.py --download_only
    python constructors/opus.py --audit               # compare config/corpora.yaml with the live OPUS listing
    python constructors/opus.py --audit --save_listing    # ... and refresh config/opus_listing.json

Download URLs come from the OPUS API. When it does not answer with JSON (a web filter may block it while the
archive store, object.pouta.csc.fi, stays reachable), they come from config/opus_listing.json, a saved copy of
the API's el-en listing, or else from the archive store's fixed URL pattern.

Each row keeps the untouched text plus `doc_id` (the source document from the archive's `.ids` file, when
there is one) and `line_id` (position in the archive), so every later pair traces back to OPUS.
"""
import sys
import os
from os.path import dirname
sys.path.insert(0, dirname(dirname(os.path.abspath(__file__))))

import argparse
import io
import json
import time
import zipfile
from itertools import zip_longest
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

import pandas as pd
import requests
from tqdm import tqdm

from config.parser import Parser
from preprocessing import paths
from preprocessing.shards import write_json, write_shard, STATS

API = 'https://opus.nlpl.eu/opusapi'
LISTING = os.path.join(dirname(dirname(os.path.abspath(__file__))), 'config', 'opus_listing.json')
ARCHIVE_URL = 'https://object.pouta.csc.fi/OPUS-{corpus}/{version}/moses/{pair}.txt.zip'
# The archive store (CSC Allas) answers under both names with the same files. A web filter may block one.
ARCHIVE_HOSTS = ['object.pouta.csc.fi', 'a3s.fi']


def archive_urls(url: str) -> List[str]:
    """The URL, then the same archive on the store's other host names."""
    host = url.split('/')[2]
    if host not in ARCHIVE_HOSTS:
        return [url]
    return [url] + [url.replace(f'//{host}/', f'//{other}/', 1) for other in ARCHIVE_HOSTS if other != host]


def api_entries(params: Dict) -> List[Dict]:
    """The API's answer, or an error that says what came back instead of JSON."""
    response = requests.get(API, params=params, timeout=60)
    response.raise_for_status()
    try:
        return response.json()['corpora']
    except ValueError:
        head = response.content[:200].decode('utf-8', 'replace').replace('\n', ' ')
        raise ValueError(f'the OPUS API answered HTTP {response.status_code}, '
                         f'{response.headers.get("Content-Type", "no content type")}, not JSON: {head!r}') from None


def saved_listing(pair: str) -> Dict[str, Dict]:
    """config/opus_listing.json: corpus -> API entry, saved by `opus.py --audit --save_listing`."""
    if not os.path.exists(LISTING):
        return {}
    with open(LISTING, 'r') as f:
        saved = json.load(f)
    return {e['corpus']: e for e in saved['corpora'] if f'{e["source"]}-{e["target"]}' == pair}


def offline_entry(conf: Parser, corpus: str) -> Dict:
    """The API entry of a corpus without the API: the saved listing, or the archive store's URL pattern."""
    version = conf.registry[corpus].version
    entry = saved_listing(conf.pair).get(corpus)
    if entry and entry['version'] == version:
        return {**entry, 'resolved_from': os.path.basename(LISTING)}
    source, target = conf.pair.split('-')
    return {'corpus': corpus, 'version': version, 'source': source, 'target': target, 'alignment_pairs': None,
            'url': ARCHIVE_URL.format(corpus=corpus, version=version, pair=conf.pair),
            'resolved_from': 'URL pattern'}


class opus:
    def __init__(self, conf: Parser):
        self.conf = conf
        self.source, self.target = conf.pair.split('-')

    def resolve(self, corpus: str) -> Dict:
        version = self.conf.registry[corpus].version
        try:
            entries = api_entries({'corpus': corpus, 'source': self.source, 'target': self.target,
                                   'preprocessing': 'moses', 'version': version})
        except (requests.RequestException, ValueError) as error:
            entry = offline_entry(self.conf, corpus)
            print(f'[raw] {corpus}: no OPUS API ({type(error).__name__}: {error}); '
                  f'URL from the {entry["resolved_from"]}: {entry["url"]}', flush=True)
            return entry
        assert entries, f'OPUS has no Moses release of {corpus} {version} for {self.conf.pair}'
        return entries[0]

    def download(self, corpus: str) -> str:
        folder = paths.download_dir(self.conf, corpus)
        target = os.path.join(folder, f'{self.conf.pair}.txt.zip')
        if os.path.exists(target):
            return target

        entry = self.resolve(corpus)
        os.makedirs(folder, exist_ok=True)
        write_json(entry, os.path.join(folder, 'opus.json'))
        part = target + '.part'
        urls = archive_urls(entry['url'])
        for i, url in enumerate(urls):
            try:
                self.fetch(corpus, url, part)
                break
            except (requests.HTTPError, IOError) as error:
                if i == len(urls) - 1:
                    raise
                print(f'[raw] {corpus}: {url} refused ({type(error).__name__}: {error}); trying {urls[i + 1]}',
                      flush=True)
        os.replace(part, target)
        return target

    @staticmethod
    def fetch(corpus: str, url: str, part: str):
        """Download url into part, resuming what part already holds. Fails unless part ends as a zip."""
        done = os.path.getsize(part) if os.path.exists(part) else 0
        headers = {'Range': f'bytes={done}-'} if done else {}

        with requests.get(url, headers=headers, stream=True, timeout=60) as response:
            if not (done and response.status_code == 416):  # 416: the .part file already holds every byte
                response.raise_for_status()
                if done and response.status_code != 206:  # server ignored the range: start over
                    done = 0
                total = done + int(response.headers.get('Content-Length', 0))
                with open(part, 'ab' if done else 'wb') as f, \
                        tqdm(total=total, initial=done, unit='B', unit_scale=True, desc=corpus, ncols=100) as bar:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
                # A dropped connection can end the stream early without an error.
                size = os.path.getsize(part)
                assert total == done or size == total, \
                    f'{corpus}: download stopped at {size:,} of {total:,} bytes; run again to resume'

        if not zipfile.is_zipfile(part):
            os.remove(part)
            raise IOError(f'{corpus}: {url} did not return a zip archive')

    def members(self, archive: zipfile.ZipFile) -> Dict[str, str]:
        found = {}
        for suffix in (self.source, self.target, 'ids'):
            names = [n for n in archive.namelist() if n.endswith(f'.{self.conf.pair}.{suffix}')]
            assert len(names) <= 1, f'Ambiguous {suffix} files: {names}'
            if names:
                found[suffix] = names[0]
        assert self.source in found and self.target in found, f'No Moses text files in {archive.namelist()}'
        return found

    def convert(self, corpus: str) -> int:
        archive_path = self.download(corpus)
        folder = paths.stage_dir(self.conf, 'raw', corpus)
        tier = self.conf.registry[corpus].tier

        def lines(archive, name):
            # newline='\n': a stray '\r' inside a sentence must not split it and shift the alignment
            with io.TextIOWrapper(archive.open(name), encoding='utf-8', errors='replace', newline='\n') as f:
                for line in f:
                    yield line.rstrip('\n')

        def flush(buffer, index):
            write_shard(pd.DataFrame(buffer).assign(corpus=corpus, tier=tier),
                        os.path.join(folder, paths.shard_name(index)))

        if os.path.exists(folder):
            for f in paths.shard_files(folder):
                os.remove(f)

        with zipfile.ZipFile(archive_path) as archive:
            m = self.members(archive)
            ids = lines(archive, m['ids']) if 'ids' in m else None
            buffer = {'el': [], 'en': [], 'doc_id': [], 'line_id': []}
            n, shard = 0, 0
            for el, en in zip_longest(lines(archive, m['el']), lines(archive, m['en'])):
                assert el is not None and en is not None, f'{corpus}: el and en files differ in length'
                doc = next(ids, None) if ids else None
                buffer['el'].append(el)
                buffer['en'].append(en)
                buffer['doc_id'].append(doc.split('\t', 1)[0] if doc else None)
                buffer['line_id'].append(n)
                n += 1
                if len(buffer['el']) == self.conf.shard_size:
                    flush(buffer, shard)
                    buffer = {k: [] for k in buffer}
                    shard += 1
            if buffer['el'] or shard == 0:
                flush(buffer, shard)
            else:
                shard -= 1

        with open(os.path.join(paths.download_dir(self.conf, corpus), 'opus.json'), 'r') as f:
            expected = json.load(f)['alignment_pairs']
        if expected is not None and expected != n:
            print(f'[raw] WARNING {corpus}: {n:,} lines, OPUS lists {expected:,} pairs')
        write_json({'in': n, 'out': n, 'removed': {}}, os.path.join(folder, STATS))
        print(f'[raw] {corpus}: {n:,} pairs in {shard + 1} shards')
        return n


def audit(conf: Parser, save_listing: bool = False):
    """Compare config/corpora.yaml with the corpora OPUS lists for this pair right now."""
    source, target = conf.pair.split('-')
    entries = api_entries({'source': source, 'target': target, 'preprocessing': 'moses', 'version': 'latest'})
    live = {}
    for entry in entries:
        live.setdefault(entry['corpus'], entry)
    if save_listing:
        write_json({'fetched': time.strftime('%Y-%m-%d'), 'query': f'{API}?source={source}&target={target}'
                    f'&preprocessing=moses&version=latest', 'corpora': entries}, LISTING)
        print(f'Saved the listing of {len(entries)} entries to {LISTING}')

    def pairs(names):
        return sum(int(live[n]['alignment_pairs'] or 0) for n in names if n in live)

    enabled = [n for n, c in conf.registry.items() if c.enabled]
    selected = conf.get_corpora()
    print(f'OPUS lists {len(live)} {conf.pair} corpora; config/corpora.yaml has {len(conf.registry)}')
    print(f'  enabled: {len(enabled)} corpora, {pairs(enabled):,} pairs')
    print(f'  selected by main_args.tiers {conf.tiers}: {len(selected)} corpora, {pairs(selected):,} pairs')
    for reason in sorted({c.note for c in conf.registry.values() if not c.enabled}):
        names = [n for n, c in conf.registry.items() if not c.enabled and c.note == reason]
        print(f'  disabled, {reason}: {", ".join(names)}')

    problems = [f'on OPUS but not in the registry: {n} {e["version"]} ({int(e["alignment_pairs"] or 0):,} pairs)'
                for n, e in live.items() if n not in conf.registry]
    problems += [f'in the registry but not on OPUS: {n}' for n in conf.registry if n not in live]
    problems += [f'newer version on OPUS: {n} {c.version} -> {live[n]["version"]}'
                 for n, c in conf.registry.items() if n in live and live[n]['version'] != c.version]
    print('\n'.join(['Differences:'] + [f'  {p}' for p in problems]) if problems else 'The registry matches OPUS.')
    return problems


def _convert(args):
    """Download (resuming a partial file) and convert one corpus; returns (corpus, error or None)."""
    conf, corpus, download_only, attempts = args
    builder = opus(conf)
    message = None
    for attempt in range(1, attempts + 1):
        try:
            builder.download(corpus) if download_only else builder.convert(corpus)
            return corpus, None
        except (requests.RequestException, OSError, AssertionError, zipfile.BadZipFile) as error:
            message = f'{type(error).__name__}: {error}'
            print(f'[raw] {corpus}: attempt {attempt}/{attempts} failed: {message}', flush=True)
            if attempt < attempts:
                time.sleep(30 * attempt)
    return corpus, message


def run(conf, corpora: List[str], download_only: bool = False, overwrite: bool = False, workers: int = 4,
        attempts: int = 3) -> List[str]:
    """Fetch and convert every corpus not converted yet. One corpus failing does not stop the others;
    returns the names of the ones that failed (run again to resume them)."""
    todo = [c for c in corpora
            if overwrite or download_only or not os.path.exists(os.path.join(paths.stage_dir(conf, 'raw', c), STATS))]
    print(f'[raw] {len(corpora) - len(todo)} of {len(corpora)} corpora already converted; {len(todo)} to do')
    failed = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for corpus, error in executor.map(_convert, [(conf, c, download_only, attempts) for c in todo]):
            if error:
                failed.append(corpus)
                print(f'[raw] FAILED {corpus}: {error}', flush=True)
    if failed:
        print(f'[raw] {len(failed)} corpora failed: {failed}. Run the same command again to resume them.')
    return failed


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', type=int, default=0)
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--corpora', nargs='+', default=None)
    parser.add_argument('--download_only', action='store_true')
    parser.add_argument('--audit', action='store_true', help='compare the registry with the live OPUS listing')
    parser.add_argument('--save_listing', action='store_true', help=f'with --audit: save the listing to {LISTING}')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--workers', type=int, default=4, help='corpora downloaded/converted in parallel')
    parser.add_argument('--attempts', type=int, default=3, help='tries per corpus on a network or archive error')
    args = parser.parse_args()

    conf = Parser().get_args(args.exp, args.config)
    if args.audit:
        sys.exit(1 if audit(conf, args.save_listing) else 0)
    sys.exit(1 if run(conf, conf.get_corpora(args.corpora), args.download_only, args.overwrite, args.workers,
                    args.attempts) else 0)
