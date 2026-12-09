# Greek Text Preprocessing for TTS

Corpora: TED2020, SETIMES, QED, wikimedia and WikiMatrix, from OPUS (el-en). Code: `preprocessing/tts.py`, config: `config/my_config_tts.yaml`.

Steps run in the order shown. Each removed sentence is counted only under the first rule it fails.

| # | Stage | Step | What it does | Example | Sentences removed |
|---|---|---|---|---|---:|
| 1 | Setup | Download | Fetches the 5 OPUS corpora: 2,579,122 pairs | | – |
| 2 | Setup | Greek only | Drops the English side | | – |
| 3 | Fix text | Markup and Unicode | Removes HTML and control or invisible characters, applies NFC, collapses extra spaces | `<b>Πίνακας</b>` → `Πίνακας` | – |
| 4 | Fix text | Spacing tonos | Joins a detached accent to its capital | `΄Αρθρο` → `Άρθρο` | – |
| 5 | Fix text | Look-alike letters | Replaces Latin letters inside Greek words | `Tο` (Latin T) → `Το` | – |
| 6 | Fix text | Final sigma | Corrects `σ` and `ς` by position in the word | `αριθμοσ` → `αριθμος` | – |
| 7 | Fix text | Punctuation | Unifies apostrophes, quotes and dashes; `…` → `...`; `?` → `;`; removes spaces before punctuation | `εδώ" .` → `εδώ".` | – |
| 8 | Strip | References and credits | Deletes anything in `[...]` | `χώρα.[1]`, `[AFP]` | – |
| 9 | Strip | Stage directions | Deletes known non-speech notes | `(Γέλια)`, `(Χειροκρότημα)` | – |
| 10 | Strip | Leading marks and speakers | Deletes opening dashes, `>>` and speaker labels | `- `, `ΚΑ: ` | – |
| 11 | Remove | `empty` | Nothing left after cleaning | `(Γέλια)` alone | 11,622 |
| 12 | Remove | `latin` | Any Latin letter | `με την Enix` | 574,861 |
| 13 | Remove | `polytonic` | Polytonic Greek accents | `Ἐν ἀρχῇ` | 1,011 |
| 14 | Remove | `parentheses` | Any parentheses left | `Ρασόν (πρώην Ρατζίν)` | 127,807 |
| 15 | Remove | `other_chars` | Symbols outside the allowed set | `=`, `♪`, `↑` | 5,258 |
| 16 | Remove | `length` | Fewer than 5 words; no upper limit | `Τι;` | 275,044 |
| 17 | Remove | `fragment` | No opening capital or closing `.`, `;`, `!`, or ends in `...` | `και τότε πήγαμε` | 77,775 |
| 18 | Remove | `unbalanced_quotes` | A quote opened but not closed, or the reverse | `Μου λέει: "Έλα εδώ.` | 30,989 |
| 19 | Remove | `all_caps` | Mostly capitals, which usually have no accents | `ΑΡΘΡΟ ΠΕΜΠΤΟ` | 133 |
| 20 | Remove | `boilerplate` | Wikipedia notices and hatnotes, SETIMES bylines | `Κύριο λήμμα:` | 740 |
| 21 | Remove | `semicolon` | `;` followed by a lowercase word, which is usually an English semicolon | `χρόνια; μια κατάσταση` | 817 |
| 22 | Remove | `repeated_word` | Same word three or more times in a row | `Όχι όχι όχι` | 167 |
| 23 | Remove | `stress` | A multi-syllable word without an accent, or with two (allowed before an enclitic) | `ειναι`, `απο` | 18,578 |
| 24 | Flag | `needs_tn` | Sets aside sentences with digits, symbols, abbreviations or acronyms, without removing them | `το 1985`, `π.χ.`, `ΟΗΕ` | – |
| 25 | Deduplicate | `duplicate` | Keeps one copy per sentence, ignoring case and punctuation | `Ναι, αυτό.` = `ναι αυτό` | 123,966 |
| 26 | Export | CSV tables | Writes `tts/{corpus}/clean.csv` and `needs_tn.csv`, plus the reports | | – |

## Totals

2,579,122 raw pairs → 1,454,320 after the rules → 1,330,354 after deduplication, split into **916,579 clean** and **413,775 `needs_tn`**.

| Corpus | `clean` | `needs_tn` |
|---|---:|---:|
| wikimedia | 234,510 | 181,995 |
| WikiMatrix | 223,162 | 134,916 |
| QED | 187,509 | 15,086 |
| TED2020 | 185,468 | 22,554 |
| SETIMES | 85,930 | 59,224 |
| **Total** | **916,579** | **413,775** |

In `needs_tn`, 354,461 sentences have digits, 72,324 abbreviations, 53,453 acronyms and 21,925 symbols. These overlap, because one sentence can have several.

## Not done

- Grammar checking, so fluent-looking but wrong sentences remain, especially in QED.
- Language ID.
- Expanding numbers or abbreviations.
- Splitting multi-sentence lines, so some long entries are whole paragraphs, mostly in wikimedia.
