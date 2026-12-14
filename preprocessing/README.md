# preprocessing

Filters the raw OPUS corpora (from `constructors/`) down to the good pairs: clean, deduplicated, in the right languages and scored for adequacy (plan section 3). It then builds the training sets (section 4) and loads them for training.

```bash
python preprocessing/pipeline.py --steps all
python preprocessing/pipeline.py --steps rules langid --corpora Europarl SETIMES
python preprocessing/report.py table
python preprocessing/report.py inspect --stage rules --corpus HPLT --reason numbers -n 20
python preprocessing/report.py bands --corpus QED --column labse --edges 0.5 0.6 0.7 0.8
```

Run from the repo root after the three constructors. Every script takes `--exp N` or `--config path`; all thresholds live in `config/my_config.yaml` (see `config/README.md`).

**The filtered corpus is `stages/quality/{corpus}/part-*.parquet`**: every pair that passed all steps, with its scores, corpus and tier.

`results.py` summarizes a finished run in `reports/results/`: `summary.md`, CSV tables per corpus, tier and domain, and figures (where the pairs went, pairs kept per corpus and domain, LaBSE and Bicleaner scores per tier with the thresholds, sentence lengths, top removal reasons). It needs matplotlib.

`lengths.py` compares sentence lengths before filtering (`raw`) and after (`quality`), per corpus and tier, in `reports/lengths/`: word-count percentiles, the share of pairs and of all words in each length band, the share of one-word and very short pairs, and figures. It shows whether the filters favour short lines.

## The whole run in one command

`run_all.py` runs, each as its own process: `check_env.py` (machine, network, packages, models, disk), `constructors/opus.py`, the eval sets (NTREX, FLORES-200), `pipeline.py --steps all` and `export.py`. A failed phase stops it; running it again resumes. `SPACE.md` is the runbook for the space notebooks.

```bash
python preprocessing/check_env.py                 # pre-flight only, changes nothing
python preprocessing/run_all.py --smoke           # 4 small corpora into {dataset_path}-smoke
python preprocessing/run_all.py                   # everything
python preprocessing/run_all.py --from pipeline --steps quality sets report   # new thresholds
python preprocessing/export.py --stages quality score
```

Each run gets `reports/logs/run-{time}/` with `run.log` (all output; progress bars one line per minute), `status.json` (phases, exit codes, minutes), `provenance.txt` (git commit and changes, package versions, CPUs, memory, `nvidia-smi`) and copies of the config and corpus registry. `reports/logs/LATEST` names the newest one.

`export.py` writes `{root}/export/` for download:

| File | Content |
| --- | --- |
| `{pair}-summary.tar.gz` | `reports/` (including the run logs), `eval/`, every stage's `_stats.json` and kept/removed samples, set compositions, OPUS metadata, and two summaries of the scores: `reports/score_distribution.csv` (pairs per 0.01 bin, per corpus and score) and `reports/score_band_samples.parquet` (25 pairs per 0.1 band) |
| `{stage}/{corpus}.tar` | the shards of one stage and corpus (default stage: `quality`). Rewritten only when the shards change |
| `SHA256SUMS`, `MANIFEST.md` | checksums; pairs and size per file, and the commands to unpack |

Paths inside the archives start with `{pair}/`, so unpacking into another machine's `dataset_path` rebuilds the layout. `report.py bands` falls back to the two score summaries when the score shards are not there.

## Steps

`pipeline.py` runs the steps in this order. Each step reads the previous stage and writes its own folder under `stages/`.

| Step | Module | Plan | What it does | Removal reasons |
| --- | --- | --- | --- | --- |
| `holdout` | `holdout.py` | 3.1, 4.4 | Draws the in-domain test sets (`eval/heldout_{corpus}.jsonl`) from the raw corpora, in whole blocks of consecutive lines that never cross an OPUS document. Only pairs that pass the rule filters and do not repeat an earlier pair are used. Writes no stage. | none |
| `normalize` | `normalize.py` | 3.2 | Removes HTML and footnote markers (`[12]`, `[citation needed]`), applies Unicode NFC, drops control and zero-width characters, collapses whitespace. Greek fixes: spacing tonos before capitals, Latin/Greek look-alike letters inside a word, math signs used as capitals (`∆` for `Δ`), final sigma, π and β lost by broken PDF fonts ("piου", "Συμßούλιο"), "?" closing a Greek clause becomes ";". Removes the spaces of tokenized text ("επιτόκια , καθώς ( 1 )"), a leading bullet or dialogue dash, and a paragraph number that only one side starts with. Keeps casing and punctuation otherwise. | `empty` |
| `decontaminate` | `decontaminate.py` | 3.1, 4.3 | Removes pairs that match an eval sentence (after normalizing, lowercasing and dropping punctuation) or share a 13-word sequence with one. This also removes the held-out pairs from their own corpus. | `exact_match`, `ngram_overlap` |
| `dedup` | `dedup.py` | 3.3 | Dedup across all corpora, keeping the copy from the highest-priority corpus. With `dedup.loose`, pairs that differ only in case or punctuation are duplicates, and with `ignore_accents` also those that differ only in Greek accents. Then at most `max_translations` per identical Greek sentence and per identical English sentence, and at most `max_per_template` per Greek template (the line with accents and every token holding a digit or Latin letter masked: "Αριθμό μοντέλου: HN-CT005"). | `duplicate_pair`, `el_over_cap`, `en_over_cap`, `template_over_cap` |
| `rules` | `rules.py` | 3.4 | Rule filters, applied in the order of the reasons on the right; a pair gets the first rule it fails. Adds `el_words` / `en_words`. | `replacement_char`, `mojibake`, `adult_spam`, `boilerplate`, `length`, `long_word`, `identical`, `char_ratio`, `partial`, `no_letters`, `non_alpha`, `script_el`, `script_en`, `unaccented`, `oov`, `repeated_token`, `numbers`, `urls` |
| `langid` | `lid.py` | 3.5 | Language ID on both sides with fastText (GlotLID by default). Removes a pair when another language is the top label with probability ≥ `reject_confidence`. Sides shorter than `min_words` are not checked. Adds `lid_el` / `lid_en`. | `lid_el`, `lid_en` |
| `score` | `scoring.py` | 3.6 | Adds `bicleaner` and `labse` scores to every tier, one worker per GPU. Removes nothing. | none |
| `quality` | `quality.py` | 3.7 | Keeps a pair when both scores reach the thresholds of its tier. Optional size limits, both off now: a per-corpus `cap` and a budget for the non-A tiers (`max_pairs`). | `below_bicleaner`, `below_labse`, `over_cap`, `over_budget` |
| `sets` | `build_sets.py` | 4 | Builds `sets/bridge`, `sets/sft` and `sets/preference_pool` from the `quality` stage. | none |
| `report` | `report.py` | 3 | Writes the removal-rate tables to `reports/`. | none |

Notes on the steps:

- **Decontamination runs after normalization.** The plan puts it first, but matching only works on normalized text.
- **Held-out pairs stay in the corpora until `decontaminate`.** `holdout` only writes the test files; `decontaminate` then removes those sentences, and any copies in other corpora, from training. It refuses to run if any eval file is missing.
- **Footnote markers are stripped.** The two sides of a translated Wikipedia article number their references differently (`[1]` against `[7]`), so the numbers rule removed 20% of wikimedia before this.
- **One-sided paragraph numbers are dropped.** EU resolutions and conventions often number only one side ("52. σημειώνει ότι" against "Notes that"). The numbers rule removed 23% of one small ELRC corpus for this before the fix.
- **Number matching ignores separators and accepts number words.** Greek writes 1.234,5 where English writes 1,234.5. A number missing on one side passes when that side spells it: "3" matches "three" and "τρεις", "5ος" matches "fifth". Other mismatches ("50%" against "54 percent") are removed.
- **`unaccented`** removes Greek typed without accents ("το ονομα μου ειναι"), common in volunteer subtitles and bad as a translation target. It needs at least three words of two or more syllables, and ignores capitals and elided words.
- **`mojibake`** catches UTF-8 read as Windows-1252 ("donâ€™t") and as Windows-1253 ("Ξ•Ξ»Ξ»Ξ¬Ξ΄Ξ±"). The second kind is made of Greek letters, so the script rule cannot see it.
- **Language ID asks "is this another language?", not "is this surely English?".** GlotLID has 2,060 labels. A good English sentence with foreign names rarely reaches 0.8, and plain short ones often come out as Scots or Cameroon Pidgin. Requiring 0.8 for English removed 5.8% of wikimedia, almost all of it good text; the current rule removes 0.1%, mostly Ancient Greek and lines in a third language. `lid_el` / `lid_en` are positive when the top label is accepted and negative when it is another language.
- **Every tier is scored.** The rule filters cannot see a fluent sentence paired with the wrong translation, and the human-translated corpora have those too: on a LaBSE sample, 6.5% of QED and 2.1% of TED2020 scored below 0.6, and nearly all of those pairs are misaligned.
- **The dedup cap applies to both sides**, because each set serves both directions.

Added after the audit of the first full run (December 2026), where these problems survived every step:

- **`adult_spam`, `boilerplate`**: casino, porn and pill spam, and website text (cookies, privacy policy, "read more"), on the English side. About 1% of the kept web pairs each. Checked only for `rules.junk_tiers` (A-, B, B'), so "sexual harassment" in Europarl stays.
- **`partial`**: one side has more sentences than the other and is more than `max_partial_ratio` times longer than usual (Greek runs about 10% longer than English). Catches a translation with an extra "Read more" or a whole missing sentence, which LaBSE scores well.
- **`oov`**: more than `max_oov` of a side's words (4+ letters, at least `oov_min_words`) are missing from word lists built from clean corpora (`vocab_corpora`; `preprocessing/vocab.py`). Catches text broken by PDF extraction: EUbookshop lost μ, ς and π in about 10% of its sentences ("θεροκηπίου", "Σκο ός"), ECB writes ß for β. Matching ignores case and accents, and words that also appear on the other side (names, codes). The lists are rebuilt from the `dedup` stage on every run of `rules` and saved as `stages/rules/_vocab_{el,en}.txt`; their hash is part of the step's fingerprint.
- **`script_el` ignores words copied from the English side** (`script_ignore_shared`): "Σκηνοθέτης: Chuck Sheetz" is Greek enough. Before this, 61% of a sample of its removals were good pairs.
- **Templates**: web shops and EU texts repeat one line thousands of times with another number or code. `dedup.max_per_template` keeps 10 per template, the first ones in corpus priority order.

## Final sets

All sets store both languages, so one build serves el→en and en→el.

| Set | Selection | Extra column |
| --- | --- | --- |
| `bridge` | `tier_a_share` random Tier A pairs plus the best-scoring A-/B pairs. Both parts are spread over corpora by temperature. | `is_clean`: Tier A, or Bicleaner ≥ `clean_bicleaner`. Used for the clean-only end of stage 1. |
| `sft` | Pairs from the human-translated `sft.corpora` plus the top `web_top_fraction` of each A-/B corpus. Both Bicleaner and LaBSE must pass, and both sides must be within the length window. Best Bicleaner first. | none |
| `preference_pool` | The next-best SFT candidates, never overlapping `sft`. CPO sources; the candidate translations come later. | none |

Each set folder has `_composition.json`, with the pairs and mean scores per corpus.

Without Bicleaner (`scoring.bicleaner_cmd: null`) the sets rank by LaBSE, skip the Bicleaner conditions, and `is_clean` marks Tier A only.

## Loading for training

```python
from nmt_utils.environment import set_environment
from preprocessing.prepare import make_data_module

conf = set_environment()
data = make_data_module(conf)                                   # train_args from the config
data = make_data_module(conf, set_name='sft', direction='en-el', eval_set='flores_devtest')
data = make_data_module(conf, clean_only=True)                  # is_clean rows of the bridge set
```

Returns a `DatasetDict` with `train` and `eval`, where the `el` / `en` columns are renamed to `source` / `target` for the direction. Eval sources get the same normalization as training data; references are never changed.

## Output layout

Under `{dataset_path}/{pair}/` (defined in `paths.py`):

```
stages/{stage}/{corpus}/part-NNNNN.parquet    kept pairs
stages/{stage}/{corpus}/_stats.json           rows in and out, removals per reason
stages/{stage}/{corpus}/_samples_kept.parquet     up to `samples` kept pairs
stages/{stage}/{corpus}/_samples_removed.parquet  up to `samples` removed pairs per reason
stages/{stage}/{corpus}/_shards/              per-shard stats, samples and fingerprint (used to resume)
stages/quality/{corpus}/                      the filtered corpus
eval/{name}.jsonl                             FLORES, NTREX, held-out sets
eval/_decontamination_index.pkl
sets/{bridge,sft,preference_pool}/
reports/counts.csv, removal_rates.{csv,md}, removal_reasons.csv
```

Every row keeps `corpus`, `tier` and `line_id`, so any pair can be traced back to its OPUS archive. Columns of the `quality` stage: `el`, `en`, `doc_id`, `line_id`, `corpus`, `tier`, `el_words`, `en_words`, `lid_el`, `lid_en`, `labse`, `bicleaner`.

```python
import pandas as pd
from preprocessing import paths
pairs = pd.concat(pd.read_parquet(f) for f in paths.shard_files(paths.stage_dir(conf, 'quality', 'TED2020')))
```

## Checking the data

The plan asks you to read samples of kept and removed pairs at every step:

```bash
python preprocessing/report.py table                     # pairs and % removed per step and corpus
python preprocessing/report.py inspect --stage dedup --corpus HPLT --kind removed -n 20
python preprocessing/report.py inspect --stage langid --corpus Europarl --kind kept
python preprocessing/report.py bands --corpus HPLT --column bicleaner --edges 0.5 0.6 0.7 0.8 0.9
```

`reports/removal_rates.md` is the removal-rate table for the report.

`bands` reads the `score` stage and prints, for each band of a score, the share of the corpus in it and a few random pairs. Use it to set `filter_args.quality`: raise a threshold until the band just below it reads as mostly bad pairs. The thresholds in the config are starting values and have not been tuned on the web-mined tiers.

## The filtered corpus as JSON lines

`export_jsonl.py` writes `{root}/jsonl/{corpus}.jsonl`, one file per corpus and one pair per line, with every column of
the quality stage (text, origin, tier, word counts, language-ID and quality scores), and a `README.md` with the fields
and the pairs per file. Line counts are checked against the stage's statistics; complete files are skipped on a
re-run unless `--overwrite` is given.

```bash
python preprocessing/export_jsonl.py --config config/my_config_local.yaml
```

## Packages of aligned text

`package.py` packs the corpora listed in `config/package_list.txt` as line-aligned Greek and English text
files, for people who don't use this code:

```bash
python preprocessing/package.py --config config/my_config_local.yaml --kind original   # the OPUS archives, unchanged
python preprocessing/package.py --config config/my_config_local.yaml --kind cleaned    # the quality stage
```

Each writes `{dataset_path}/{pair}/packages/el-en_{kind}_{date}.zip`, with one folder per corpus and a
`MANIFEST.md` (also written beside the zip) that lists the pairs per corpus and the listed corpora left out,
with the reason.
- **original:** the corpus's OPUS files: `{corpus}.el-en.el`, `{corpus}.el-en.en`, the alignment ids when
  OPUS has them, README and LICENSE.
- **cleaned:** `{corpus}.el`, `{corpus}.en` and `{corpus}.meta.tsv` (OPUS document and line, tier,
  language-ID and quality scores, one row per line), plus the OPUS README and LICENSE.

A corpus's cleaned file is not that corpus filtered on its own: the pipeline deduplicates across all corpora
and removes the test sets. Corpora the pipeline excludes (mirrors, software strings) have no download and no
cleaned output, so they are listed as missing.

## Resuming and re-running

Every output shard records a fingerprint: a hash of the step (its class, its `version` and its settings) and of the fingerprint of its input shard. A shard is skipped when that hash is unchanged.

- **A changed threshold or eval set re-runs what it affects**, and the stages after it. `--overwrite` is only needed to force a re-run.
- **A changed step re-runs only if you bump its `version`** (a class attribute of the step). Do this whenever you change what a step writes.
- **Global steps** (`dedup`, `quality`, `sets`) look at all corpora at once, so they recompute their decisions on every run, but rewrite only the shards whose decisions changed. Running `--steps all` again therefore does not redo the GPU scoring. Run them on the full corpus selection: with `--corpora`, they only see the corpora you list.
- **Settings that do not change the output are not in the fingerprint**: the number of workers, the LaBSE batch size, the Bicleaner command.

## Writing a new step

A step subclasses `shards.Step` and is picklable:

```python
class MyFilter(Step):
    version = 1                      # bump when the code changes what the step writes

    def __init__(self, args):
        self.a = args

    def state(self):                 # the settings that change the output
        return repr(self.a)

    def __call__(self, df):          # one shard as a pandas DataFrame; may add columns
        return df, reasons           # one string per row: '' keeps the row, anything else is the removal reason
```

Pass it to `shards.run_stage(conf, stage, src_stage, corpora, make_fn)`, which runs it over every shard in parallel and writes the stats and samples. Add the stage name to `paths.STAGES` and the step to `pipeline.STEPS`.

## Greek text for TTS

`tts.py` is a separate, CPU-only pipeline that takes Greek sentences from `tts_args.corpora` for a text-to-speech task. It does not touch the NMT stages; it reads `stages/raw` and writes `stages/tts_clean`, `stages/tts_dedup` and `tts/`. `config/my_config_lab.yaml` points it at its own data folder.

```bash
python constructors/opus.py --config config/my_config_lab.yaml --corpora TED2020 SETIMES QED wikimedia WikiMatrix
python preprocessing/tts.py --config config/my_config_lab.yaml --steps all
python preprocessing/report.py inspect --config config/my_config_lab.yaml --stage tts_clean --corpus QED --reason stress
```

| Step | What it does | Removal reasons |
| --- | --- | --- |
| `clean` | Runs `normalize()` on the Greek side and drops the English. Unifies punctuation (`?` becomes `;`). Strips references and credits in `[...]`, stage directions such as `(Γέλια)`, leading dashes and speaker labels. Then applies the rules on the right, in order. | `empty`, `latin`, `polytonic`, `parentheses`, `other_chars`, `length`, `fragment`, `unbalanced_quotes`, `all_caps`, `boilerplate`, `semicolon`, `repeated_word`, `stress` |
| `dedup` | Keeps one copy of each sentence, ignoring case and punctuation. | `duplicate` |
| `export` | Writes one folder per corpus, `tts/{corpus}/`, with `clean.csv` (ready to read aloud) and `needs_tn.csv`, plus `tts/_composition.json`. | none |
| `report` | Writes the removal-rate tables to `tts/reports/`. | none |

- **`needs_tn.csv`** holds sentences with digits, symbols, abbreviations or acronyms. They need text normalization first, which is ambiguous in Greek ("3" is "τρεις" or "τρία" depending on the noun). The `needs_tn` column says why.
- **`stress`** requires one accent on every word of two or more syllables, and allows a second one only before an enclitic. Consecutive vowels count as one syllable, so it misses some errors but does not reject "για" or "ποιος".
- **Limit:** the rules see characters, not grammar. Fluent-looking but wrong sentences (for example machine-translated subtitles in QED) get through.

The CSV columns are `line_id` and `el` (plus `needs_tn` in `needs_tn.csv`). The folder and `line_id` trace every sentence back to its OPUS archive.

## Requirements and pitfalls

- **Hugging Face imports.** Call `set_environment` before importing Hugging Face libraries. The modules here import them inside functions for that reason. `set_environment` keeps the login token of `huggingface-cli login` visible after it moves `HF_HOME`.
- **Offline machines.** With `HF_HUB_OFFLINE=1` the models must already be in `{hf_cache}/hub`: `models--cis-lmu--glotlid`, `models--sentence-transformers--LaBSE` and the Bicleaner model. Copy those folders from a machine that has run the steps. `check_env.py` loads each one offline and runs it on a sentence pair.
- **Two machines, same output.** Python 3.10 with numpy 1 and xxhash 3 (local) and Python 3.12 with numpy 2, pandas 2.3 and xxhash 4 (`requirements-space.txt`) give identical shards from normalize to langid. xxhash 4 hashes only bytes, so the code encodes text before hashing.
- **Language ID.** It needs `fasttext-wheel`. The code only calls `predict` on lists, which works with numpy 1 and 2 (tested with Python 3.12 and numpy 2.5); fastText's single-string `predict` fails under numpy 2.
- **Bicleaner-AI.** It needs TensorFlow and numpy < 2, so it lives in an env of its own (install: `LOCAL.md`, step 2b) and `scoring.bicleaner_cmd` names its `bicleaner-ai-classify`. The en-el model reads English in column 1 and Greek in column 2. The command line matches the Bicleaner-AI README, but the real tool hasn't been run with this code yet; `check_env.py` scores two pairs with it. If TensorFlow cannot use the GPUs of a machine, set `bicleaner_cmd: null`: the pipeline then scores and cuts on LaBSE alone. Switching Bicleaner on after a LaBSE-only run of the same input reuses the stored LaBSE column and runs only Bicleaner.
- **Memory.** `dedup` holds 25 bytes per pair and needs about 65 per pair while sorting: about 10 GB for the 156M pairs of tiers A, A- and B.
- **Module names.** Don't name a module here after a standard-library module (`io.py`, for example). Running `python preprocessing/x.py` puts this folder first on the import path, so it would shadow the real one.

