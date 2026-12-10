"""Step 4: rule-based filters. Each removed pair gets the first rule it fails, in the order below.

Word counts are stored as `el_words` / `en_words`; the set builders use them for length windows.

Added after reading the first full run (Dec 2026):
- adult_spam, boilerplate: web junk that LaBSE scores well (casino, porn, cookie notices). Checked only for the
  tiers in `junk_tiers`, so "sexual harassment" in Europarl stays.
- partial: one side has more sentences and is clearly longer, i.e. it carries a sentence the other lacks.
- oov: too many words that clean corpora never use, i.e. text broken by PDF extraction (preprocessing/vocab.py).
- script_el ignores words copied from the English side, so "Σκηνοθέτης: Chuck Sheetz" is Greek enough.
"""
import sys
import os
from os.path import dirname
sys.path.insert(0, dirname(dirname(os.path.abspath(__file__))))

import re
from typing import Dict, Set

import numpy as np
import pandas as pd

from preprocessing import vocab
from preprocessing.normalize import GREEK_LETTERS
from preprocessing.shards import Step, run_stage

LETTER = re.compile(r'[^\W\d_]')
LETTERS = re.compile(r'[^\W\d_]+')
GREEK = re.compile(f'[{GREEK_LETTERS}]')
LATIN = re.compile(r'[A-Za-zÀ-ɏ]')
NON_ALPHA = re.compile(r'[^\w\s]|[\d_]')
# Greek writes 1.234,5 where English writes 1,234.5, so separators are dropped before comparing.
NUMBER = re.compile(r'\d+(?:[.,]\d+)*')
URL = re.compile(r'(?:https?://|www\.)[^\s<>"]+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+', re.IGNORECASE)

# UTF-8 read as Windows-1252 ("donâ€™t", "cafÃ©") or as Windows-1253 ("Ξ•Ξ»Ξ»Ξ¬Ξ΄Ξ±"). The second kind is made
# of Greek letters, so the script rule cannot see it; two hits are required because "ΤΟ…" can be real text.
# Accented capitals are left out of the class: upper-cased text such as "ΜΕΤΑΞΎ" keeps its accents.
MOJIBAKE_LATIN = re.compile('â€|[ÃÂ][\u00a1-\u00bf]|ï¿½')
MOJIBAKE_GREEK = re.compile('[ΞΟ][€‚ƒ„…†‡‰‹•™›΅£¤¥¦§¨©¬®°±²³΄¶½]')

## Web junk, checked on the English side of the tiers in `rules.junk_tiers`
ADULT_SPAM = re.compile(
    r'\b(?:porn\w*|xxx|hentai|milfs?|camgirls?|webcam (?:girls?|models?|sex)|nude (?:girls?|teens?|pics?|photos?)|'
    r'naked (?:girls?|teens?|women)|sex (?:videos?|tubes?|cams?|chat|toys?|dating)|erotic (?:massage|videos?|stories)|'
    r'escort (?:services?|girls?|agency|agencies)|blowjobs?|pussy|horny|anal sex|viagra|cialis|levitra|'
    r'penis enlargement|male enhancement|casinos?|online slots?|slot machines?|poker|roulette|blackjack|'
    r'sports? betting|betting odds|bookmakers?|bitcoin casino|crypto(?:currency)? trading|forex|binary options?|'
    r'payday loans?|weight loss (?:pills?|supplements?)|diet pills?|fat burners?)\b', re.IGNORECASE)
BOILERPLATE = re.compile(
    r'\b(?:cookies?|privacy policy|privacy statement|terms of (?:use|service)|terms (?:and|&) conditions|'
    r'all rights reserved|enable javascript|javascript is disabled|add to (?:cart|basket|wish ?list)|'
    r'shopping (?:cart|bag)|newsletter|click here|read more|learn more|log in to|sign in to|sign up for)\b',
    re.IGNORECASE)

## Sentence ends: a full stop, "!" or a question mark (";" in Greek), then a capital letter
SENTENCE_END = {'el': re.compile(f'[.!;…]["»”’)]*\\s+(?=[Α-ΩΆΈΉΊΌΎΏ])'),
                'en': re.compile(r'[.!?…]["”’)]*\s+(?=[A-Z])')}

## Unaccented Greek ("το ονομα μου ειναι"): every word of two or more syllables carries an accent
GREEK_WORD = re.compile(f"['’]?[{GREEK_LETTERS}]+['’]?")
VOWEL_GROUP = re.compile('[αεηιουωϊϋάέήίόύώΐΰ]+')
ACCENTED = re.compile('[άέήίόύώΐΰἀ-ῼ]')

## Numbers written as words, so that "3" matches "three" / "τρεις" and "5ος" matches "fifth" / "πέμπτος"
EN_NUMBERS = {w: n for n, words in {
    0: 'zero', 1: 'one first once', 2: 'two second twice', 3: 'three third', 4: 'four fourth', 5: 'five fifth',
    6: 'six sixth', 7: 'seven seventh', 8: 'eight eighth', 9: 'nine ninth', 10: 'ten tenth',
    11: 'eleven eleventh', 12: 'twelve twelfth dozen', 13: 'thirteen', 14: 'fourteen', 15: 'fifteen',
    16: 'sixteen', 17: 'seventeen', 18: 'eighteen', 19: 'nineteen', 20: 'twenty twentieth', 30: 'thirty',
    40: 'forty', 50: 'fifty', 60: 'sixty', 70: 'seventy', 80: 'eighty', 90: 'ninety', 100: 'hundred',
    1000: 'thousand', 1000000: 'million',
}.items() for w in words.split()}
EL_NUMBERS = {w: n for n, words in {
    0: 'μηδέν', 1: 'ένα ένας έναν ενός μία μια μίας μιας', 2: 'δύο δυο', 3: 'τρεις τρία τριών',
    4: 'τέσσερις τέσσερα τεσσάρων', 5: 'πέντε', 6: 'έξι', 7: 'επτά εφτά', 8: 'οκτώ οχτώ', 9: 'εννέα εννιά',
    10: 'δέκα', 11: 'έντεκα ένδεκα', 12: 'δώδεκα', 13: 'δεκατρείς δεκατρία', 14: 'δεκατέσσερις δεκατέσσερα',
    15: 'δεκαπέντε', 16: 'δεκαέξι δεκάξι', 17: 'δεκαεπτά δεκαεφτά', 18: 'δεκαοκτώ δεκαοχτώ',
    19: 'δεκαεννέα δεκαεννιά', 20: 'είκοσι', 30: 'τριάντα', 40: 'σαράντα', 50: 'πενήντα', 60: 'εξήντα',
    70: 'εβδομήντα', 80: 'ογδόντα', 90: 'ενενήντα', 100: 'εκατό εκατόν', 1000: 'χίλια χίλιες χίλιοι χιλιάδες',
    1000000: 'εκατομμύριο εκατομμύρια',
}.items() for w in words.split()}
EL_ORDINAL_STEMS = {1: 'πρώτ', 2: 'δεύτερ', 3: 'τρίτ', 4: 'τέταρτ', 5: 'πέμπτ', 6: 'έκτ', 7: 'έβδομ', 8: 'όγδο',
                    9: 'ένατ', 10: 'δέκατ', 11: 'ενδέκατ', 12: 'δωδέκατ', 20: 'εικοστ'}
EL_NUMBERS.update({stem + ending: n for n, stem in EL_ORDINAL_STEMS.items()
                   for ending in 'ος ου ο ον η ης ην α ας οι ων ους ες ός ού ό ή ής ών'.split()})


def numbers(text: str) -> Set[str]:
    return {re.sub(r'[.,]', '', n).lstrip('0') or '0' for n in NUMBER.findall(text)}


def spelled_numbers(text: str, lexicon: Dict[str, int]) -> Set[str]:
    return {str(lexicon[w]) for w in LETTERS.findall(text.lower()) if w in lexicon}


def numbers_match(el: str, en: str) -> bool:
    """Same numbers on both sides; a number missing on one side may be written there as a word."""
    in_el, in_en = numbers(el), numbers(en)
    if in_el == in_en:
        return True
    return in_el - in_en <= spelled_numbers(en, EN_NUMBERS) and in_en - in_el <= spelled_numbers(el, EL_NUMBERS)


def urls(text: str) -> Set[str]:
    return {u.rstrip('.,;:!?)\'"').lower() for u in URL.findall(text)}


def accented_share(el: str) -> float:
    """Share of the Greek words that need an accent and have one. 1.0 when fewer than three such words."""
    words = [w for w in GREEK_WORD.findall(el)
             if w[0] not in "'’" and w[-1] not in "'’" and not w.isupper()  # elided 'κανε, acronym ΟΗΕ
             and len(VOWEL_GROUP.findall(w.lower())) >= 2]
    if len(words) < 3:
        return 1.0
    return sum(bool(ACCENTED.search(w.lower())) for w in words) / len(words)


def sentences(text: str, lang: str) -> int:
    return len(SENTENCE_END[lang].findall(text)) + 1


def without_shared_words(text: str, other: str) -> str:
    """`text` without the words that also appear in `other`: names and codes copied across ("Chuck Sheetz")."""
    shared = {w.casefold() for w in LETTERS.findall(other)}
    return LETTERS.sub(lambda m: '' if m.group(0).casefold() in shared else m.group(0), text)


class RuleFilter(Step):
    version = 4

    def __init__(self, args, vocab_hash: str = '', vocab_files=None):
        self.a = args
        self.repeat = re.compile(r'\b(\w+)\b(?:\s+\1\b){%d,}' % (args.max_repeat - 1), re.IGNORECASE)
        self.long_word = re.compile(r'\w{%d,}' % (args.max_word_chars + 1))
        self.vocab_hash = vocab_hash
        self.vocab_files = vocab_files or {}  # {'el': path, 'en': path}, loaded in the worker

    def state(self):
        return repr(self.a), self.vocab_hash

    def script_share(self, text: str, script: re.Pattern) -> float:
        letters = len(LETTER.findall(text))
        return len(script.findall(text)) / letters if letters else 0.0

    def greek_share(self, el: str, en: str) -> float:
        if self.a.script_ignore_shared:
            rest = without_shared_words(el, en)
            if LETTER.search(rest):
                return self.script_share(rest, GREEK)
        return self.script_share(el, GREEK)

    def partial(self, el: str, en: str) -> bool:
        """One side has more sentences and is longer than `max_partial_ratio` times the usual el/en length."""
        if not self.a.max_partial_ratio:
            return False
        n_el, n_en = sentences(el, 'el'), sentences(en, 'en')
        ratio = len(el) / (1.1 * len(en))  # Greek runs about 10% longer than English
        return (n_el > n_en and ratio > self.a.max_partial_ratio) or \
               (n_en > n_el and ratio < 1 / self.a.max_partial_ratio)

    def oov(self, el: str, en: str) -> bool:
        if not self.a.max_oov or not self.vocab_files:
            return False
        for lang, text, other in (('el', el, en), ('en', en, el)):
            share, n = vocab.oov_share(text, lang, vocab.load(self.vocab_files[lang]), other)
            if n >= self.a.oov_min_words and share > self.a.max_oov:
                return True
        return False

    def non_alpha_share(self, text: str) -> float:
        chars = len(text) - text.count(' ')
        return len(NON_ALPHA.findall(text)) / chars if chars else 1.0

    def reason(self, el: str, en: str, n_el: int, n_en: int, tier: str = '') -> str:
        a = self.a
        if '�' in el or '�' in en:
            return 'replacement_char'
        if MOJIBAKE_LATIN.search(el) or MOJIBAKE_LATIN.search(en) or len(MOJIBAKE_GREEK.findall(el)) >= 2:
            return 'mojibake'
        if tier in a.junk_tiers:
            if ADULT_SPAM.search(en):
                return 'adult_spam'
            if BOILERPLATE.search(en):
                return 'boilerplate'
        if not (a.min_words <= n_el <= a.max_words and a.min_words <= n_en <= a.max_words):
            return 'length'
        if self.long_word.search(el) or self.long_word.search(en):
            return 'long_word'
        if el.casefold() == en.casefold():
            return 'identical'
        if not a.min_char_ratio <= len(el) / len(en) <= a.max_char_ratio:
            return 'char_ratio'
        if self.partial(el, en):
            return 'partial'
        if not LETTER.search(el) or not LETTER.search(en):
            return 'no_letters'
        if max(self.non_alpha_share(el), self.non_alpha_share(en)) > a.max_non_alpha:
            return 'non_alpha'
        if self.greek_share(el, en) < a.min_greek:
            return 'script_el'
        if self.script_share(en, LATIN) < a.min_latin:
            return 'script_en'
        if accented_share(el) < a.min_accented:
            return 'unaccented'
        if self.oov(el, en):
            return 'oov'
        if self.repeat.search(el) or self.repeat.search(en):
            return 'repeated_token'
        if a.match_numbers and not numbers_match(el, en):
            return 'numbers'
        if a.match_urls and urls(el) != urls(en):
            return 'urls'
        return ''

    def __call__(self, df: pd.DataFrame):
        df = df.copy()
        df['el_words'] = np.array([len(t.split()) for t in df['el']], dtype=np.int32)
        df['en_words'] = np.array([len(t.split()) for t in df['en']], dtype=np.int32)
        tiers = df['tier'] if 'tier' in df else [''] * len(df)
        reasons = [self.reason(el, en, n_el, n_en, tier)
                   for el, en, n_el, n_en, tier in zip(df['el'], df['en'], df['el_words'], df['en_words'], tiers)]
        return df, reasons


def run(conf, corpora, overwrite: bool = False):
    r = conf.filter_args.rules
    vocab_hash, vocab_files = '', None
    if r.max_oov:
        vocab_hash = vocab.build(conf)
        vocab_files = {lang: vocab.vocab_file(conf, lang) for lang in ('el', 'en')}
    step = RuleFilter(r, vocab_hash, vocab_files)
    return run_stage(conf, 'rules', 'dedup', corpora, lambda corpus, i, src: step, overwrite=overwrite)


if __name__ == '__main__':
    for el, en in [('Λιγότερο από 1% περιέχει σαλμονέλα.', 'Less than one percent contains salmonella.'),
                   ('Ιδρύθηκε τον πέμπτο αιώνα.', 'It was founded in the 5th century.'),
                   ('Το 50% ζούσε σε πόλεις.', 'Over 54 percent lived in cities.'),
                   ('Έχει 12 κοιτάσματα.', 'It has 12 oil fields.')]:
        print(numbers_match(el, en), '|', el, '|', en)
    for el in ['Γεια σας, το ονομα μου ειναι Νικ και αυτο ειναι το μαθημα.', 'Γεια σας, το όνομά μου είναι Νικ.',
               'ΟΙ ΕΞΕΛΙΞΕΙΣ ΣΤΗΝ ΕΛΛΑΔΑ ΣΗΜΕΡΑ', "Και το 'κανε, και δεν το 'κανε, και τι μ' αυτό"]:
        print(round(accented_share(el), 2), '|', el)
    print(len(MOJIBAKE_GREEK.findall('Ξ"ΞµΞ½ ΞµΞ―Ο€Ξµ Ο„Ξ―Ο€ΞΏΟ„Ξ±')), bool(MOJIBAKE_LATIN.search('donâ€™t')))
    for el, en in [('Το έργο LOC PRO II είναι η συνέχεια του έργου LOC PRO I. Μπορείτε να επισκεφτείτε τη σελίδα του έργου εδώ.',
                    'LOC PRO II project is the continuation of the LOC PRO I project.'),
                   ('Ήρθε. Έφυγε.', 'He came. He left.')]:
        print(sentences(el, 'el'), sentences(en, 'en'), '|', el[:40])
    print(round(RuleFilter.script_share(None, without_shared_words('Σκηνοθέτης: Chuck Sheetz', 'Directed by: Chuck Sheetz'), GREEK), 2))
    print(bool(ADULT_SPAM.search('Mobile Wins Casino follows strict policies')), bool(ADULT_SPAM.search('sexual harassment')),
          bool(BOILERPLATE.search('We may set and use cookies to identify pages')))
