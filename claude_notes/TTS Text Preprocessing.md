# Greek Text Preprocessing for TTS

Corpora: TED2020, SETIMES, QED, wikimedia and WikiMatrix, from OPUS (el-en). Code: `preprocessing/tts.py`, config: `config/my_config_tts.yaml`.

```bash
python preprocessing/tts.py --config config/my_config_tts.yaml
```

The pipeline is separate from the NMT filtering and runs on CPUs only (about 2 minutes). It reads the raw OPUS stage (`stages/raw`) and writes its own stages (`stages/tts_clean`, `stages/tts_dedup`) and the tables in `tts/`, so it never changes the NMT stages. It shares the NMT pipeline's normalizer (steps 3–6).

Steps run in the order shown. Each removed sentence is counted only under the first rule it fails.

| # | Stage | Step | What it does | Example | Sentences removed |
|---|---|---|---|---|---:|
| 1 | Setup | Download | Fetches the 5 OPUS corpora: 2,579,122 pairs | | – |
| 2 | Setup | Greek only | Drops the English side | | – |
| 3 | Fix text | Markup and Unicode | Decodes HTML entities, removes HTML tags, control and invisible characters and footnote markers, applies NFC, collapses extra spaces | `<b>Πίνακας</b>` → `Πίνακας`, `χώρα[12].` → `χώρα.` | – |
| 4 | Fix text | Spacing tonos | Joins a detached accent to its capital | `΄Αρθρο` → `Άρθρο` | – |
| 5 | Fix text | Look-alike letters | Replaces Latin letters inside Greek words, and math signs next to Greek letters | `Tο` (Latin T) → `Το`, `ΠΕΡΙΟ∆ΟΣ` → `ΠΕΡΙΟΔΟΣ` | – |
| 6 | Fix text | Final sigma | Corrects `σ` and `ς` by position in the word | `αριθμοσ` → `αριθμος` | – |
| 7 | Fix text | Punctuation | Unifies apostrophes, quotes and dashes; `…` → `...`; `?` → `;`; removes spaces before punctuation | `εδώ" .` → `εδώ".` | – |
| 8 | Strip | References and credits | Deletes anything else in `[...]` | `[AFP]` | – |
| 9 | Strip | Stage directions | Deletes known non-speech notes | `(Γέλια)`, `(Χειροκρότημα)` | – |
| 10 | Strip | Leading marks and speakers | Deletes opening dashes, `>>` and speaker labels | `- `, `ΚΑ: ` | – |
| 11 | Remove | `empty` | Nothing left after cleaning | `(Γέλια)` alone | 11,622 |
| 12 | Remove | `latin` | Any Latin letter | `με την Enix` | 574,860 |
| 13 | Remove | `polytonic` | Polytonic Greek accents | `Ἐν ἀρχῇ` | 1,011 |
| 14 | Remove | `parentheses` | Any parentheses left | `Ρασόν (πρώην Ρατζίν)` | 127,807 |
| 15 | Remove | `other_chars` | Symbols outside the allowed set | `=`, `♪`, `↑` | 5,255 |
| 16 | Remove | `length` | Fewer than 5 words; no upper limit | `Τι;` | 275,044 |
| 17 | Remove | `fragment` | No opening capital or closing `.`, `;`, `!`, or ends in `...` | `και τότε πήγαμε` | 77,773 |
| 18 | Remove | `unbalanced_quotes` | A quote opened but not closed, or the reverse | `Μου λέει: "Έλα εδώ.` | 30,990 |
| 19 | Remove | `all_caps` | Mostly capitals, which usually have no accents | `ΑΡΘΡΟ ΠΕΜΠΤΟ` | 133 |
| 20 | Remove | `boilerplate` | Wikipedia notices and hatnotes, SETIMES bylines | `Κύριο λήμμα:` | 740 |
| 21 | Remove | `semicolon` | `;` followed by a lowercase word, which is usually an English semicolon | `χρόνια; μια κατάσταση` | 817 |
| 22 | Remove | `repeated_word` | Same word three or more times in a row | `Όχι όχι όχι` | 167 |
| 23 | Remove | `stress` | A multi-syllable word without an accent, or with two (allowed before an enclitic) | `ειναι`, `απο` | 18,582 |
| 24 | Flag | `needs_tn` | Sets aside sentences with digits, symbols, abbreviations or acronyms, without removing them | `το 1985`, `π.χ.`, `ΟΗΕ` | – |
| 25 | Deduplicate | `duplicate` | Keeps one copy per sentence, ignoring case and punctuation | `Ναι, αυτό.` = `ναι αυτό` | 123,966 |
| 26 | Export | CSV tables | Writes `tts/{corpus}/clean.csv` and `needs_tn.csv`, plus the reports | | – |

## Totals

2,579,122 raw pairs → 1,454,321 after the rules → 1,330,355 after deduplication, split into **916,581 clean** and **413,774 `needs_tn`**.

| Corpus | Raw | After rules | After dedup | `clean` | `needs_tn` |
|---|---:|---:|---:|---:|---:|
| wikimedia | 911,307 | 421,701 | 416,504 | 234,511 | 181,993 |
| WikiMatrix | 620,802 | 373,540 | 358,080 | 223,163 | 134,917 |
| QED | 550,438 | 304,433 | 202,595 | 187,509 | 15,086 |
| TED2020 | 269,407 | 208,311 | 208,022 | 185,468 | 22,554 |
| SETIMES | 227,168 | 146,336 | 145,154 | 85,930 | 59,224 |
| **Total** | **2,579,122** | **1,454,321** | **1,330,355** | **916,581** | **413,774** |

In `needs_tn`, 354,460 sentences have digits, 72,324 abbreviations, 53,453 acronyms and 21,925 symbols. These overlap, because one sentence can have several.

QED loses a third of its sentences to deduplication: lecture subtitles repeat the same short lines across videos.

These counts come from the current code (December 2026). The CSV files in `tts/` were written on 6 November 2026 by an earlier version and differ by a few sentences: wikimedia has 234,510 `clean` and 181,995 `needs_tn` there, WikiMatrix 223,162 and 134,916. The command above regenerates them.

## Not done

- Grammar checking, so fluent-looking but wrong sentences remain, especially in QED.
- Language ID.
- Expanding numbers or abbreviations.
- Splitting multi-sentence lines, so some long entries are whole paragraphs, mostly in wikimedia.
