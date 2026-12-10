"""Word lists for the `oov` rule (step 4): the words that clean, human-translated corpora use.

Broken extraction leaves words that exist in no text: PDF fonts that drop μ, ς or π ("θεροκηπίου",
"Σκο ός"), lost spaces ("Όσοναφοράτηνεκτέλεση"), lost ligatures ("commi ees"). LaBSE still scores such pairs
0.7-0.9, so the rules step counts the share of a side's words that are missing from these lists.

The lists are built from `rules.vocab_corpora` at the `dedup` stage (normalized text, before the rules) and
written to stages/rules/_vocab_{el,en}.txt. Keys ignore case and accents, because upper-cased Greek drops its
accents ("ΠΡΑΞΕΙΣ" = "πράξεις"). Only words of MIN_CHARS letters or more count: short words carry no signal.
"""
import os
import re
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Set, Tuple

import xxhash

from nmt_utils.environment import worker_count
from preprocessing import paths
from preprocessing.normalize import GREEK_LETTERS
from preprocessing.shards import GB_PER_WORKER, read_shard

MIN_CHARS = 4
WORDS = {'el': re.compile(f'[{GREEK_LETTERS}]{{{MIN_CHARS},}}'),
         'en': re.compile(f'[A-Za-z]{{{MIN_CHARS},}}')}
_CACHE: Dict[str, Set[str]] = {}


def key(word: str) -> str:
    """Lower case, no accents, final sigma as σ: "Πράξεις" -> "πραξεισ"."""
    stripped = ''.join(c for c in unicodedata.normalize('NFD', word) if not unicodedata.combining(c))
    return stripped.lower().replace('ς', 'σ')


def words(text: str, lang: str) -> List[str]:
    return WORDS[lang].findall(text)


def vocab_file(conf, lang: str) -> str:
    return os.path.join(paths.root(conf), 'stages', 'rules', f'_vocab_{lang}.txt')


def count_shard(path: str) -> Tuple[Counter, Counter]:
    df = read_shard(path, columns=['el', 'en'])
    el, en = Counter(), Counter()
    for t in df['el']:
        el.update(key(w) for w in words(t, 'el'))
    for t in df['en']:
        en.update(key(w) for w in words(t, 'en'))
    return el, en


def build(conf) -> str:
    """Write the two word lists; returns a hash of both, which goes into the rules step's fingerprint."""
    r = conf.filter_args.rules
    present = [c for c in r.vocab_corpora if paths.shard_files(paths.stage_dir(conf, 'dedup', c))]
    assert present, f'rules.vocab_corpora {r.vocab_corpora}: none has dedup-stage shards to build the word lists from'
    if len(present) < len(r.vocab_corpora):  # a smoke run or a --corpora subset
        print(f'[rules] word lists from {present} only: no dedup output for the other vocab_corpora')
    files = [f for c in present for f in paths.shard_files(paths.stage_dir(conf, 'dedup', c))]

    el, en = Counter(), Counter()
    with ProcessPoolExecutor(max_workers=min(len(files), worker_count(conf.num_workers, GB_PER_WORKER))) as ex:
        for c_el, c_en in ex.map(count_shard, files, chunksize=1):
            el.update(c_el)
            en.update(c_en)

    digest = xxhash.xxh64()
    for lang, counts in (('el', el), ('en', en)):
        kept = sorted(w for w, n in counts.items() if n >= r.vocab_min_count)
        text = '\n'.join(kept) + '\n'
        os.makedirs(os.path.dirname(vocab_file(conf, lang)), exist_ok=True)
        with open(vocab_file(conf, lang), 'w', encoding='utf-8') as f:
            f.write(text)
        digest.update(text.encode('utf-8'))
        print(f'[rules] word list {lang}: {len(kept):,} words seen at least {r.vocab_min_count} times '
              f'in {len(present)} corpora')
    return digest.hexdigest()


def load(path: str) -> Set[str]:
    """Read once per process: the rules step loads the lists in its workers, not through pickling."""
    if path not in _CACHE:
        with open(path, 'r', encoding='utf-8') as f:
            _CACHE[path] = {line.rstrip('\n') for line in f if line.strip()}
    return _CACHE[path]


def oov_share(text: str, lang: str, vocab: Set[str], other: str) -> Tuple[float, int]:
    """(share of the side's long words missing from `vocab`, number of words counted).

    Words that also appear on the other side are names or codes copied as they are ("Fridell", "INCRELEX"),
    and are not counted.
    """
    shared = {key(w) for w in re.findall(r'[^\W\d_]+', other)}
    counted = [key(w) for w in words(text, lang)]
    counted = [w for w in counted if w not in shared]
    if not counted:
        return 0.0, 0
    return sum(w not in vocab for w in counted) / len(counted), len(counted)
