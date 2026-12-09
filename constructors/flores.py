"""FLORES dev (997) and devtest (1,012) for el/en -> eval/flores_{dev,devtest}.jsonl

    python constructors/flores.py                        # FLORES+ from the Hugging Face Hub (gated)
    python constructors/flores.py --source flores200     # FLORES-200 from its public archive, no login
    python constructors/flores.py --source flores200 --tarball /path/to/flores200_dataset.tar.gz

FLORES+ (openlanguagedata/flores_plus) is the maintained continuation of FLORES-200. It is gated: accept the
terms on the Hub and log in (`huggingface-cli login`) first. FLORES-200 is the same set of sentences before
those corrections; it needs no login, so it is the source to use where the Hub is offline (space). Both are
fine for decontamination. For reported scores, pick one release and keep it: the `release` field of every
row records which one a file came from.

Both sides are translations of English Wikimedia text, so for el->en the Greek source is translated text.
"""
import sys
import os
from os.path import dirname
sys.path.insert(0, dirname(dirname(os.path.abspath(__file__))))

import argparse
import csv
import io
import json
import tarfile
from typing import Dict, List, Optional

import requests

from config.parser import Parser
from nmt_utils.environment import set_environment
from preprocessing import paths
from preprocessing.shards import write_jsonl

REPO = 'openlanguagedata/flores_plus'
TARBALL = 'https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz'
CODES = {'el': 'ell_Grek', 'en': 'eng_Latn'}
SPLITS = {'dev': 997, 'devtest': 1012}


class flores:
    def __init__(self, conf: Parser, source: str = 'flores_plus', tarball: Optional[str] = None):
        assert source in ('flores_plus', 'flores200'), source
        self.conf = conf
        self.source = source
        self.tarball = tarball

    ## FLORES+ (Hugging Face Hub)
    def load_side(self, split: str, lang: str) -> Dict:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=REPO, repo_type='dataset', filename=f'{split}/{CODES[lang]}.jsonl')
        with open(path, 'r', encoding='utf-8') as f:
            return {row['id']: row for row in map(json.loads, f)}

    def flores_plus_rows(self, split: str) -> List[Dict]:
        el, en = self.load_side(split, 'el'), self.load_side(split, 'en')
        assert el.keys() == en.keys(), f'FLORES+ {split}: el and en ids differ'
        return [{'id': f'flores-{split}-{i}', 'el': el[i]['text'], 'en': en[i]['text'], 'origin': 'en',
                 'corpus': 'flores', 'release': 'flores_plus', 'domain': en[i].get('domain'),
                 'topic': en[i].get('topic')}
                for i in sorted(el)]

    ## FLORES-200 (public archive)
    def archive(self) -> str:
        if self.tarball:
            return self.tarball
        path = os.path.join(paths.root(self.conf), 'downloads', 'flores200', 'flores200_dataset.tar.gz')
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            response = requests.get(TARBALL, timeout=300)
            response.raise_for_status()
            # A web filter answers with an HTML page instead of failing.
            assert response.content[:2] == b'\x1f\x8b', \
                f'{TARBALL} did not return a gzip archive (blocked?); download it elsewhere and pass --tarball'
            with open(path + '.tmp', 'wb') as f:
                f.write(response.content)
            os.replace(path + '.tmp', path)
        return path

    def flores200_rows(self, split: str) -> List[Dict]:
        with tarfile.open(self.archive(), 'r:gz') as tar:
            members = {m.name.lstrip('./'): m for m in tar.getmembers()}

            def read(name: str) -> str:
                return tar.extractfile(members[f'flores200_dataset/{name}']).read().decode('utf-8')

            el = read(f'{split}/{CODES["el"]}.{split}').rstrip('\n').split('\n')
            en = read(f'{split}/{CODES["en"]}.{split}').rstrip('\n').split('\n')
            meta = list(csv.DictReader(io.StringIO(read(f'metadata_{split}.tsv')), delimiter='\t'))
        assert len(el) == len(en) == len(meta) == SPLITS[split], \
            f'FLORES-200 {split}: {len(el)} el / {len(en)} en / {len(meta)} metadata lines'
        return [{'id': f'flores-{split}-{i + 1}', 'el': a, 'en': b, 'origin': 'en', 'corpus': 'flores',
                 'release': 'flores200', 'domain': m['domain'], 'topic': m['topic']}
                for i, (a, b, m) in enumerate(zip(el, en, meta))]

    def build(self, split: str):
        rows = self.flores_plus_rows(split) if self.source == 'flores_plus' else self.flores200_rows(split)
        out = paths.eval_file(self.conf, f'flores_{split}')
        write_jsonl(rows, out)
        print(f'[flores] {split}: {len(rows)} pairs from {self.source} -> {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', type=int, default=0)
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--source', choices=['flores_plus', 'flores200'], default='flores_plus',
                        help='flores_plus: gated Hub dataset; flores200: public archive, no login')
    parser.add_argument('--tarball', type=str, default=None, help='a local flores200_dataset.tar.gz')
    args = parser.parse_args()

    conf = set_environment(Parser().get_args(args.exp, args.config))
    builder = flores(conf, args.source, args.tarball)
    builder.build('dev')
    builder.build('devtest')
