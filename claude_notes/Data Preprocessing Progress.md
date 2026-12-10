# Greek–English NMT: Data Preprocessing Progress

Progress report for the data phase of the project (plan sections 2–4), December 2026.

## Summary

- **Data chosen.** OPUS lists 113 el–en corpora (about 361.5M pairs). We use 75 of them, 233.1M pairs, in four quality tiers: 16.7M curated pairs (Tier A), 4.3M curated-crawl pairs (Tier A−), 135.2M web-mined pairs (Tier B) and 76.8M subtitle pairs (Tier B′, capped at 2M). Mirrors, broken entries and non-sentence data are excluded before any processing.
- **Evaluation data fixed first.** FLORES-200 (dev and devtest), NTREX-128, and four in-domain held-out sets of about 2,000 pairs each, taken from Europarl, EMEA, TED2020 and SETIMES before any processing.
- **Full run done.** All ten steps ran end to end on every corpus, on the lab server `kronos`, in 9 hours: download, hold-out, normalization, decontamination, deduplication, rule filters, language ID, LaBSE scoring, the quality cut and set building. **233.1M raw pairs → 88.3M kept (37.9%)**. Every step records how many pairs it removed and why, and keeps samples of kept and removed pairs for reading by eye.
- **Training sets built.** Bridge (4.0M pairs, half Tier A), SFT (150K of the cleanest human-translated pairs) and a preference pool (20K).
- **Not done yet.** Thresholds are still the untuned starting values; Bicleaner-AI was not run (LaBSE only); the OpenSubtitles cap selects mostly very short lines (section 4.3).

## 1. Datasets and why we chose them

### 1.1 Source: OPUS

[OPUS](https://opus.nlpl.eu/corpora-search/el&en) collects public parallel corpora in one format, with version numbers and line-level alignments. For el–en it lists 113 corpora. All 113 are in `config/corpora.yaml`, with the version, tier and domain of each; `python constructors/opus.py --audit` compares the registry with the live OPUS listing (they match).

### 1.2 Quality tiers

The corpora differ greatly in quality, size and domain, so each one goes into a tier, and each tier gets its own score threshold.

| Tier | What it contains | Corpora | Raw pairs | Treatment |
| --- | --- | --- | --- | --- |
| **A** | Human-translated or curated | 67 | 16.7M | All filters; kept if LaBSE ≥ 0.6 |
| **A−** | Curated web crawl, mined Wikipedia | 3 | 4.3M | All filters; kept if LaBSE ≥ 0.7 |
| **B** | Web-mined at large scale | 4 | 135.2M | All filters; kept if LaBSE ≥ 0.7 |
| **B′** | Film subtitles | 1 | 76.8M | All filters; LaBSE ≥ 0.7, then the 2M best-scoring pairs |

**Main corpora**, with what the full run kept:

| Corpus | Tier | Domain | Raw | Kept | Kept % | Why it is included |
| --- | --- | --- | ---: | ---: | ---: | --- |
| DGT | A | EU legal | 5.8M | 2.8M | 49% | Large, professionally translated |
| EUbookshop | A | EU publications | 4.0M | 1.1M | 27% | Large, but noisy from PDF extraction |
| Europarl | A | Parliament | 1.3M | 1.2M | 92% | Human-translated speech; a standard MT corpus |
| EMEA, ELRC-2711-EMEA | A | Medical | 1.1M, 0.8M | 145K, 529K | 13%, 68% | Medical domain; EMEA repeats the same leaflet text |
| wikimedia | A | Wikipedia | 911K | 645K | 71% | General domain, human-translated |
| ELRC-5067-SciPar | A | Scientific abstracts | 743K | 617K | 83% | Scientific register |
| QED | A | Lecture subtitles | 550K | 299K | 54% | Spoken, educational |
| TED2020, NeuLab-TedTalks | A | Talks | 269K, 153K | 248K, 18K | 92%, 12% | Spoken, general topics; NeuLab mostly repeats TED2020 |
| SETIMES | A | News | 227K | 211K | 93% | News domain |
| 56 small corpora (ELRC, ECB, JRC-Acquis, GlobalVoices, Tatoeba, Books, ...) | A | Government, legal, news, everyday | 898K | 583K | 65% | Small but clean; the ELRC sets add Greek and Cypriot government text |
| MaCoCu | A− | Greek web | 3.6M | 3.0M | 84% | Curated crawl of Greek websites |
| WikiMatrix, Wikipedia | A− | Wikipedia, mined | 621K, 104K | 476K, 27K | 77%, 26% | General domain |
| HPLT, CCMatrix, ParaCrawl | B | Web | 55.6M, 49.3M, 21.4M | 31.0M, 27.8M, 13.5M | 56%, 56%, 63% | The only source of broad general-domain text at scale |
| CCAligned | B | Web | 8.9M | 2.0M | 23% | Very noisy, but the filters keep its good part |
| OpenSubtitles | B′ | Subtitles | 76.8M | 2.0M | 3% | Conversational text; capped at 2M |

**Why not just the clean data?** Tier A is mostly EU legal and institutional text: DGT and EUbookshop alone are 59% of it. Our target is general-domain translation, so we also need web data (Tier B), even though it is much noisier. The training sets then rebalance the tiers (section 4.4).

### 1.3 Excluded before processing (38 corpora)

| Problem | Corpora | Why excluded |
| --- | --- | --- |
| Mirrors (same data under two names) | MultiHPLT (= HPLT), NLLB (≈ CCMatrix), MultiMaCoCu (= MaCoCu), 17 ELRA-W0xxx sets (= their ELRC twins), 12 unnumbered ELRC sets, ELRC_2682, ELRC_2922 | Pure duplicates; downloading them only costs time. ELRC_2682 is a copy of ELRC-2711-EMEA that the plan had missed. ELRA-W0xxx sets without an ELRC twin are kept. |
| Broken metadata | ELRC-EMEA (13.7M "pairs" but only 14.9M tokens) and similar unnumbered ELRC sets | Sentence segmentation is broken; clean numbered versions exist |
| Not sentences | XLEnt (named entities), LinguaTools-WikiTitles (titles) | Not translation pairs |
| Software interface strings | KDE4, GNOME, translatewiki, tldr-pages | Menus and commands, not running text |
| Other | bible-uedin (archaic register), Ubuntu (empty for el–en) | Low value for our target domain |

CCAligned, excluded in the first plan as too noisy, is now included in Tier B: the filters remove 77% of it, and what remains scores as well as the rest of Tier B.

### 1.4 Evaluation data

| Set | Pairs | Use |
| --- | ---: | --- |
| FLORES-200 dev | 997 | Checkpoint selection, threshold tuning |
| FLORES-200 devtest | 1,012 | Main test set (general domain) |
| NTREX-128 | 1,997 | Second general-domain test set (news) |
| Held-out Europarl, EMEA, TED2020, SETIMES | 2,061, 2,002, 2,066, 2,066 | Domain robustness (parliament, medical, talks, news) |

The run took FLORES-200 from its public archive (`dl.fbaipublicfiles.com`), which needs no account. The code also supports FLORES+, the maintained continuation with corrected translations (`constructors/flores.py --source flores_plus`), but it is a gated Hugging Face dataset. Each eval row records its `release`, so scores are only compared within one release.

## 2. Possible issues and what we did

| # | Issue | Where | What we did | Status |
| --- | --- | --- | --- | --- |
| 1 | **Duplicates across corpora.** Web crawls overlap heavily, and corpora are re-released under new names. | All tiers, mostly B and B′ | Mirrors are excluded up front. A global dedup across all corpora keeps the copy from the most trusted corpus (Tier A first). Pairs that differ only in case or punctuation count as duplicates. | Done: 37.5M duplicate pairs removed |
| 2 | **Test-set contamination.** FLORES comes from Wikimedia projects, so it may also appear in the wikimedia and WikiMatrix training corpora. | Training data vs. all eval sets | Any training pair is removed if either side matches an eval sentence (after normalization) or shares a 13-word sequence with one. The step refuses to run if an eval file is missing. | Done: 118K pairs removed |
| 3 | **Held-out sets must be split by document**, or sentences from the same document leak into training. But OPUS rarely gives usable document boundaries: SETIMES and TED2020 are one "document" each, and a Europarl session is about 1,800 lines. | Held-out sets | Held-out sets are drawn as whole blocks of 100 consecutive lines that never cross a document boundary. The same pairs, and any copies, are then removed from training. | Done |
| 4 | **Greek text encoding problems.** Accent marks typed as separate characters before capitals ("΄Αρθρο"), Latin letters that look like Greek ones inside Greek words, math signs from PDF extraction (∆ for Δ), final-sigma errors, the micro sign µ used for μ. | Mainly Tier A legal text and web text | A normalization step fixes these. Casing, accents and punctuation are kept. | Done |
| 5 | **Footnote markers and paragraph numbers.** Wikipedia's two sides number their references differently ("[12]"), and EU texts start some sentences with a paragraph number on one side only ("52. σημειώνει" ↔ "Notes that"). Both made the numbers rule remove good pairs. | wikimedia, ELRC, EU texts | Normalization strips footnote markers and drops a paragraph number that only one side starts with. | Done |
| 6 | **Misaligned and non-parallel pairs**: a sentence matched with the wrong translation, or a translation with extra content. | Mostly Tier B, also Tier A | Rule filters: length, length ratio, numbers and URLs must match, script share, unaccented Greek, garbled encoding (mojibake), over-long words, repeated words. Number matching ignores separators (Greek writes 1.234,5 where English writes 1,234.5) and accepts number words. | Done: 26.7M pairs removed; `numbers` (10.5M) and Greek-script share (7.6M) remove the most |
| 7 | **Wrong language** on one side. | Web data | Language ID on both sides with GlotLID. A pair is removed only when another language is the top label with probability ≥ 0.8. Requiring high confidence in the expected language removed good English, because GlotLID has 2,060 labels. Sides under 4 words are not checked. | Done: 116K pairs removed |
| 8 | **Fluent but inadequate translations**, which rules cannot catch. | All tiers | LaBSE similarity on every pair, kept as a column for set selection and ablations. Bicleaner-AI is supported but was not run (section 5.2). | Done with LaBSE: 23.6M pairs below threshold |
| 9 | **Many translations of the same sentence.** For example, Tatoeba often has several Greek versions of one English sentence, and web crawls pair "Click here" with dozens of translations. | Tatoeba, web data | At most 3 translations per identical sentence, applied to both the Greek and the English side, because each set serves both directions. | Done: 24.7M pairs removed |
| 10 | **One crawl dominating the data.** The filtered corpus is 88% web text, HPLT alone 31M pairs. | Tier B | The training sets draw corpora by temperature sampling (T = 1.2), and the Bridge set takes half its pairs from Tier A. A budget for Tiers A−/B together exists (`quality.max_pairs`) but is off. | Done in the sets |
| 11 | **Domain imbalance**: Tier A is mostly EU legal text. | Tier A | Temperature sampling over corpora when the sets are built; web data adds general-domain coverage. | Done |
| 12 | **Short subtitle lines.** LaBSE gives its highest scores to very short lines, so the 2M best OpenSubtitles pairs are mostly one-liners (median 5 words). | OpenSubtitles | Choose the 2M at random above the threshold, or rank within length bands. | **Open** (section 4.3) |
| 13 | **Contamination we cannot remove.** Krikri was pretrained on 5.5B tokens of Greek–English parallel data, and its translation instruction data comes mainly from ELRC-SHARE. These probably include Europarl, EMEA, SETIMES and ELRC, so the held-out sets may not be clean for Krikri. | Krikri-based models | Cannot be fixed on our side. We will state it as a caveat and look for a test set published after Krikri's release. | Open |
| 14 | **Translated test source.** FLORES and NTREX were both written in English, so for el→en the Greek source is a translation, which is usually easier to translate. | el→en evaluation | Report it. Our held-out sets do not avoid it either: SETIMES, EMEA and TED were also written in English first. A test set written in Greek would have to be found. | Open |
| 15 | **Scale**: 233M pairs before filtering. | All | Parallel shards; dedup on 64-bit hashes (about 14 GB of memory); LaBSE only after the cheap filters; every step resumes after an interruption and only redoes work whose input or settings changed. | Done: 9 hours on `kronos` |
| 16 | **Licences.** Several ELRC sets and OpenSubtitles have restrictive terms. | ELRC, OpenSubtitles | OpenSubtitles is now included (capped at 2M). | Needs a decision |

## 3. The pipeline

### 3.1 Steps

One command runs everything: `python preprocessing/run_all.py --config <config>`. It checks the machine first (`preprocessing/check_env.py`) and logs every run to `reports/logs/`. Runbooks: `LOCAL.md` (lab servers), `SPACE.md` (the space GPU notebooks).

| Order | Step | What it does | Time on `kronos` |
| --- | --- | --- | ---: |
| 0 | Download | Fetches each OPUS corpus and stores it unchanged, keeping each pair's origin (corpus, document, line) so it can be traced back | 11 min |
| 1 | Hold-out | Draws the in-domain test sets from the raw corpora | 8 min |
| 2 | Normalize | Unicode and Greek-specific cleanup, footnote markers, one-sided paragraph numbers (issues 4, 5) | 13 min |
| 3 | Decontaminate | Removes overlap with every evaluation set (issues 2, 3) | 5 min |
| 4 | Deduplicate | Global dedup, plus the cap on repeated sentences (issues 1, 9) | 5 min |
| 5 | Rule filters | Length, length ratio, script, numbers, URLs, encoding, repetition (issue 6) | 12 min |
| 6 | Language ID | GlotLID on both sides (issue 7) | 35 min |
| 7 | Scoring | LaBSE similarity of every remaining pair, on 2 GPUs (issue 8) | 7.6 h |
| 8 | Quality cut | Keeps pairs at or above their tier's LaBSE threshold; caps OpenSubtitles at 2M | 2 min |
| 9 | Build training sets | Bridge, SFT and preference pool (section 4.4) | 8 min |

After every step we record the number of pairs removed per reason and per corpus, and keep 100 kept and 100 removed pairs for reading by eye. `preprocessing/report.py` prints the removal-rate table and shows samples; `preprocessing/results.py` writes summary tables and figures (section 4.5).

### 3.2 Changes from the original plan

- **Decontamination runs after normalization, not first.** Matching against test sentences only works reliably on normalized text.
- **Held-out sets are drawn as blocks within documents**, because OPUS document boundaries are missing or too coarse (issue 3).
- **The cap on repeated sentences applies to both sides**, because each training set is used for both translation directions.
- **Every tier is scored, Tier A included.** Human-translated corpora have misaligned pairs too: LaBSE puts 9% of Tier A below 0.6, with a visible cluster of clearly wrong pairs at 0.2–0.4.
- **LaBSE only, no Bicleaner-AI.** Bicleaner needs TensorFlow and its own model; it is supported (`scoring.bicleaner_cmd`) but was not set up. Without it the quality cut and the OpenSubtitles cap use LaBSE alone.
- **No budget for the web tiers.** Every pair above the threshold is kept; the training sets choose from them.
- **Language ID removes only confident other languages** (issue 7), instead of requiring confidence in the expected one.
- **FLORES-200 instead of FLORES+** for this run (section 1.4).
- **The run moved from the space GPU notebooks to the lab server.** Space's web filter blocks OPUS and Hugging Face for its notebooks, so neither the corpora nor the models could be downloaded there.

## 4. Full run

### 4.1 Setup

The run used `kronos` (32 CPUs, 220 GB of memory, two RTX 3090 GPUs for scoring) and wrote everything to the shared disk, `/data-sinno/c.siargkas/datasets/el-en-nmt/el-en/`. Its settings, git commit and package versions are in `reports/logs/run-20261209-155650/`. The filtered corpus is `stages/quality/{corpus}/`, one parquet folder per corpus, with the cleaned text, its origin, word counts and scores.

### 4.2 Where the pairs went

| Tier | Corpora | Raw | Duplicates | Rules | Below LaBSE | Size cap | Other steps | **Kept** | Kept % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 67 | 16.7M | 4.7M | 2.7M | 0.8M | – | 0.1M | **8.4M** | 50% |
| A− | 3 | 4.3M | 0.1M | 0.4M | 0.2M | – | 0.0M | **3.5M** | 82% |
| B | 4 | 135.2M | 26.8M | 20.4M | 13.5M | – | 0.1M | **74.4M** | 55% |
| B′ | 1 | 76.8M | 30.6M | 3.2M | 9.1M | 32.0M | 0.0M | **2.0M** | 3% |
| **All** | **75** | **233.1M** | **62.2M** | **26.7M** | **23.6M** | **32.0M** | **0.3M** | **88.3M** | **38%** |

"Other steps" are normalization (empty lines), decontamination and language ID.

| Kept pairs | Median LaBSE | Median length (Greek words) |
| --- | ---: | ---: |
| Tier A | 0.90 | 21 |
| Tier A− | 0.89 | 19 |
| Tier B | 0.88 | 15 |
| Tier B′ | 0.95 | 5 |

The reasons that removed the most pairs: duplicate pairs (37.5M), the OpenSubtitles cap (32.0M), LaBSE below threshold (23.6M), repeated Greek sentences over the cap of 3 (19.0M), mismatched numbers (10.5M), too little Greek script (7.6M), repeated English sentences (5.7M), length ratio (4.2M), too many non-letters (3.1M).

### 4.3 Findings

- **Duplicates are the largest loss**, as expected for web data: NeuLab-TedTalks is 80% copies of TED2020, EMEA 67% repeated leaflet text, DGT 43%.
- **The filtered corpus is 88% web text** (77.4M of 88.3M pairs). The training sets rebalance it.
- **LaBSE separates the tiers as expected**: medians of all scored pairs 0.89 (A), 0.88 (A−), 0.86 (B), 0.82 (B′); 15% of Tier B and 21% of Tier B′ fall below 0.7.
- **The OpenSubtitles cap keeps the wrong pairs.** It keeps the 2M pairs with the highest LaBSE score, and LaBSE scores short lines highest, so the cap kept almost only one-liners: median 5 words, almost none over 15 ("Thank you.", "Where are you going?"). Picking the 2M at random above the threshold, or ranking within length bands, would keep the normal length spread of subtitles. Re-running the quality cut and the sets takes minutes, because the scores are kept.
- **The numbers rule is the largest rule** (10.5M pairs). Its samples should be read on the web corpora before trusting it there.

### 4.4 Training sets

| Set | Pairs | Tier A | Tier A− | Tier B | Tier B′ | Largest sources |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Bridge | 4,000K | 2,000K | 127K | 1,801K | 73K | HPLT 715K, CCMatrix 653K, DGT 549K, ParaCrawl 359K, Europarl 265K |
| SFT | 150K | 128K | 1.7K | 20K | – | Europarl 51K, wikimedia 31K, SETIMES 13K, TED2020 12K, QED 12K |
| Preference pool | 20K | 17K | 0.2K | 2.6K | – | Europarl 6.9K, wikimedia 4.2K, SETIMES 1.8K |

### 4.5 Reports and figures

`python preprocessing/results.py` writes `reports/results/`: `summary.md` with the tables above, CSV tables per corpus, tier and domain, and figures of where the pairs went per tier and corpus, what each corpus and domain contributes, the LaBSE scores per tier with the thresholds, the sentence lengths, and the main removal reasons.

## 5. How to proceed

### 5.1 Next steps

1. **Fix the OpenSubtitles selection** (section 4.3), then re-run the quality cut and the sets.
2. **Tune the thresholds.** Read the kept and removed samples per corpus and step (`report.py inspect`), and the pairs in each LaBSE score band (`report.py bands`), starting with the web corpora and the `numbers` rule. Re-running the quality cut takes minutes.
3. **Decide on Bicleaner-AI.** It would add a second adequacy score that fails on different pairs than LaBSE. It needs a TensorFlow environment and re-scoring every pair (several hours on 2 GPUs).
4. **Start the baselines** (plan section 5) with the SFT set, B2 (Krikri + LoRA) first.

### 5.2 Points to discuss

1. **Scope of the target domain.** Is conversational text in scope? This decides whether OpenSubtitles stays in, and how its 2M pairs are chosen.
2. **Directions.** Both directions, or el→en first?
3. **Licences.** Do the restrictive terms of some ELRC sets and of OpenSubtitles matter for the intended use?
4. **FLORES+ or FLORES-200?** FLORES+ has corrected translations; FLORES-200 is directly comparable with older papers. The run used FLORES-200.
5. **Bicleaner-AI or LaBSE alone?** (5.1, step 3)
6. **An inconsistency in the training plan** that affects the data budget. The plan has stage 1 run 40–60K steps of 64K target tokens and calls that 1–2 epochs. But a 4M-pair Bridge set is only about 120M target tokens, so 40–60K steps would be 20–30 epochs. Either stage 1 needs far fewer steps (~2–4K), or a smaller batch, or a larger Bridge set. A 1K-step pilot will settle the step time.
