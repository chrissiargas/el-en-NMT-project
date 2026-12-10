"""Step 2: normalization. Keeps casing and punctuation; never lowercases or strips accents.

NFC already maps the Greek question mark (U+037E) to ';', oxia to tonos, and letter + combining acute to
the precomposed letter. The Greek-specific fixes below cover what NFC leaves alone.
"""
import sys
import os
from os.path import dirname
sys.path.insert(0, dirname(dirname(os.path.abspath(__file__))))

import html
import re
import unicodedata
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from preprocessing.shards import Step, run_stage

GREEK_LETTERS = 'ΆΈ-ώἀ-ῼ'
GREEK_LETTER = re.compile(f'[{GREEK_LETTERS}]')
LATIN_LETTER = re.compile(r'[A-Za-zÀ-ɏ]')

HTML_TAG = re.compile(r'</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>')
CONTROL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]')
# soft hyphen, zero-width space/joiners, bidi marks and embeddings, word joiner, BOM
INVISIBLE = re.compile('[­​-‏‪-‮⁠-⁤﻿]')
WHITESPACE = re.compile(r'\s+')
# Footnote markers and Wikipedia maintenance tags: "[12]", "[citation needed]". The two sides of a translated
# article number their references differently, so the markers are noise for translation.
CITATION = re.compile(r'\[\s*(?:\d{1,3}|citation needed|better source needed|clarification needed|'
                      r'εκκρεμεί παραπομπή|χρειάζεται παραπομπή|παραπομπή απαιτείται|απαιτείται παραπομπή)\s*\]',
                      re.IGNORECASE)
SPACE_BEFORE_PUNCT = re.compile(r'\s+([,.;:!?])')
# Tokenized text ("τράπεζες , καθώς", "( 1 )", ECB): no space before closing punctuation or after opening.
SPACE_BEFORE_CLOSING = re.compile(r'(?<=\S)\s+([,.;:!?%)\]}»”])')
SPACE_AFTER_OPENING = re.compile(r'([(\[{«“])\s+(?=\S)')
# A list marker or dialogue dash at the start of a line: "• στοματικά έλκη", "- Come along".
LIST_MARKER = re.compile(r'^\s*(?:[•·▪▫►▸●○◦■□➢➤✓✔*]+|[-–—](?=\s))\s*')

# "΄Αρθρο" -> "Άρθρο": a spacing tonos or acute typed before a word-initial capital vowel.
SPACING_TONOS = re.compile(r'(?<!\w)[΄´]([ΑΕΗΙΟΥΩ])')
TONOS_CAPITALS = dict(zip('ΑΕΗΙΟΥΩ', 'ΆΈΉΊΌΎΏ'))

WORD = re.compile(r'\w+')
LATIN_TO_GREEK = dict(zip('ABEZHIKMNOPTXYovuµ', 'ΑΒΕΖΗΙΚΜΝΟΡΤΧΥονυμ'))
GREEK_TO_LATIN = {g: l for l, g in LATIN_TO_GREEK.items() if l != 'µ'}
# PDF extraction writes Δ, Σ and Π as the math signs ∆, ∑ and ∏: "ΠΕΡΙΟ∆ΟΣ". Fixed next to a Greek letter only.
MATH_SIGN = re.compile(f'(?<=[{GREEK_LETTERS}])[∆∑∏]|[∆∑∏](?=[{GREEK_LETTERS}])')
MATH_TO_GREEK = {'∆': 'Δ', '∑': 'Σ', '∏': 'Π'}
ENUMERATOR = re.compile(r'\(?\d{1,3}[.)]\s+(?=\S)')  # "52. ", "3) ", "(3) " at the start of a sentence
LEADING_DIGIT = re.compile(r'\(?\d')

GREEK_WORD = re.compile(f'[{GREEK_LETTERS}]+')
APOSTROPHES = "'’ʼ"

# PDF extraction with a broken font map writes π as "pi" ("piου", "αpiό") and β as the German ß ("Συμßούλιο").
# Fixed only when touching a Greek letter, so Latin "pi" and German text are left alone.
PDF_PI = re.compile(f'(?<=[{GREEK_LETTERS}])pi|pi(?=[{GREEK_LETTERS}])')
PDF_BETA = re.compile(f'(?<=[{GREEK_LETTERS}])ß|ß(?=[{GREEK_LETTERS}])')
# The Latin question mark on the Greek side, where Greek writes ";". Only at the end of a clause, so a URL
# query ("?id=3") is kept.
LATIN_QUESTION = re.compile(r'(?<=[^\s?])\?(?=$|[\s»"”’)\]])')


def fix_homoglyphs(text: str, lang: Optional[str] = None) -> str:
    """Within a mixed-script word, swap the minority script's look-alike letters into the majority script.

    On a tie ("Tο") the side's own script wins: Greek for lang='el', Latin for lang='en'. Math signs used as
    Greek capitals ("ΠΕΡΙΟ∆ΟΣ") become the letters.
    """

    def fix(match):
        word = match.group(0)
        n_greek = len(GREEK_LETTER.findall(word))
        n_latin = len(LATIN_LETTER.findall(word))
        to_greek = n_greek > n_latin or (n_greek == n_latin and lang == 'el')
        to_latin = n_latin > n_greek or (n_greek == n_latin and lang == 'en')
        if n_greek and n_latin and to_greek:
            latin = [c for c in word if LATIN_LETTER.match(c)]
            if all(c in LATIN_TO_GREEK for c in latin):
                return ''.join(LATIN_TO_GREEK.get(c, c) for c in word)
        elif n_greek and n_latin and to_latin:
            greek = [c for c in word if GREEK_LETTER.match(c)]
            if all(c in GREEK_TO_LATIN for c in greek):
                return ''.join(GREEK_TO_LATIN.get(c, c) for c in word)
        elif n_greek and 'µ' in word:
            return word.replace('µ', 'μ')
        return word

    return WORD.sub(fix, MATH_SIGN.sub(lambda m: MATH_TO_GREEK[m.group(0)], text))


def fix_final_sigma(text: str) -> str:
    """σ at the end of a Greek word becomes ς, and ς inside a word becomes σ.

    Left alone: single letters, elisions such as σ' and abbreviations of up to 3 letters before a period.
    """

    def fix(match):
        word = match.group(0)
        if len(word) < 2:
            return word
        after = text[match.end():match.end() + 1]
        body = word[:-1].replace('ς', 'σ')
        last = word[-1]
        if last == 'σ' and not after.isalnum() and after not in APOSTROPHES and not (after == '.' and len(word) <= 3):
            last = 'ς'
        return body + last

    return GREEK_WORD.sub(fix, text)


def fix_pdf_glyphs(text: str) -> str:
    """Broken PDF fonts: "piου" -> "που", "Συμßούλιο" -> "Συμβούλιο"."""
    if 'pi' in text:
        text = PDF_PI.sub('π', text)
    if 'ß' in text:
        text = PDF_BETA.sub('β', text)
    return text


def fix_punct_spacing(text: str) -> str:
    """Tokenized text: ( επιτόκια , καθώς ( 1 ) . ) -> (επιτόκια, καθώς (1).)"""
    return SPACE_AFTER_OPENING.sub(r'\1', SPACE_BEFORE_CLOSING.sub(r'\1', text))


def strip_list_marker(text: str) -> str:
    """Drop a leading bullet or dialogue dash; keep the text when nothing else is left."""
    stripped = LIST_MARKER.sub('', text, count=1)
    return stripped if stripped else text


def normalize(text: str,
              lang: Optional[str] = None,
              spacing_tonos: bool = True,
              homoglyphs: bool = True,
              final_sigma: bool = True,
              citations: bool = True,
              pdf_glyphs: bool = True,
              punct_spacing: bool = True,
              list_markers: bool = True,
              greek_question_mark: bool = True) -> str:
    if not text:
        return ''

    text = HTML_TAG.sub(' ', html.unescape(text))
    text = unicodedata.normalize('NFC', text)
    text = CONTROL.sub(' ', text)
    text = INVISIBLE.sub('', text)
    if citations and '[' in text:
        stripped = CITATION.sub('', text)
        if stripped != text:  # "team [1], but" -> "team, but"
            text = SPACE_BEFORE_PUNCT.sub(r'\1', stripped)

    if pdf_glyphs:
        text = fix_pdf_glyphs(text)  # before the homoglyph fix, which would turn "pi" into Greek "ρi"
    if spacing_tonos:
        text = SPACING_TONOS.sub(lambda m: TONOS_CAPITALS[m.group(1)], text)
    if homoglyphs:
        text = fix_homoglyphs(text, lang)
    if final_sigma:
        text = fix_final_sigma(text)

    text = WHITESPACE.sub(' ', text).strip()
    if punct_spacing:
        text = fix_punct_spacing(text)
    if list_markers:
        text = strip_list_marker(text)
    if greek_question_mark and lang == 'el' and '?' in text:
        text = LATIN_QUESTION.sub(';', text)
    return text


def strip_one_sided_enumerator(el: str, en: str) -> Tuple[str, str]:
    """Drop a paragraph number that only one side starts with: "52. σημειώνει ότι" against "Notes that".

    EU resolutions and conventions are numbered on one side in several corpora. Left in, the numbers rule
    removes the pair; and a kept pair would teach the model to add or drop the number.
    """
    in_el, in_en = ENUMERATOR.match(el), ENUMERATOR.match(en)
    if in_el and not LEADING_DIGIT.match(en):
        el = el[in_el.end():]
    elif in_en and not LEADING_DIGIT.match(el):
        en = en[in_en.end():]
    return el, en


class Normalizer(Step):
    """Pipeline step: normalize both sides and drop pairs left with an empty side."""
    version = 4

    def __init__(self, args):
        self.kwargs = dict(spacing_tonos=args.fix_spacing_tonos,
                           homoglyphs=args.fix_homoglyphs,
                           final_sigma=args.fix_final_sigma,
                           citations=args.strip_citations,
                           pdf_glyphs=args.fix_pdf_glyphs,
                           punct_spacing=args.fix_punct_spacing,
                           list_markers=args.strip_list_markers,
                           greek_question_mark=args.greek_question_mark)
        self.enumerators = args.fix_enumerators

    def state(self):
        return self.kwargs, self.enumerators

    def text(self, text: str, lang: str) -> str:
        return normalize(text, lang, **self.kwargs)

    def __call__(self, df: pd.DataFrame):
        df = df.copy()
        df['el'] = [self.text(t, 'el') for t in df['el']]
        df['en'] = [self.text(t, 'en') for t in df['en']]
        if self.enumerators:
            pairs = [strip_one_sided_enumerator(el, en) for el, en in zip(df['el'], df['en'])]
            df['el'], df['en'] = [p[0] for p in pairs], [p[1] for p in pairs]
        reasons = np.where((df['el'] == '') | (df['en'] == ''), 'empty', '').astype(object)
        return df, reasons


def run(conf, corpora, overwrite: bool = False):
    step = Normalizer(conf.filter_args.normalize)
    return run_stage(conf, 'normalize', 'raw', corpora, lambda corpus, i, src: step, overwrite=overwrite)


if __name__ == "__main__":
    for sentence in ['΄Αρθρο 5: Η εφαρµογή του κανονισμου', 'Tο κείμενo είναι σωστό;',
                     'Ο αριθμοσ των ατομων σ\' αυτή την πολη', 'βλ. σσ. 12-14 &amp; <b>Πίνακας</b>',
                     'The Οlympic Games​ took place in Athens;',
                     'Έφυγε το 1579 [1], όπως γράφει.[12][citation needed] Μετά γύρισε. [3]',
                     'ΣΥΝ∆ΡΟΜΗ ∆ΙΚΗΓΟΡΟΥ: ∆x = 5',
                     'Σε piοινικέ υpiοθέσει, το Συμßούλιο ενέκρινε ( 1 ) τα επιτόκια , καθώς .',
                     '• στοματικά έλκη', '- Πού πας?', 'Δες το http://a.gr/x?id=3 τώρα', 'Κύπελλο: 2016-[ παραπομπή απαιτείται ]17']:
        print(repr(sentence), '->', repr(normalize(sentence, 'en' if sentence.startswith('The') else 'el')))
    for pair in [('52. σημειώνει ότι', 'Notes that'), ('Κάθε Κράτος μπορεί', '1. Each State may'),
                 ('3. Τρίτο', '3. Third'), ('3. Τρίτο', '4 people'), ('1984. Ο Όργουελ', 'Orwell')]:
        print(pair, '->', strip_one_sided_enumerator(*pair))
