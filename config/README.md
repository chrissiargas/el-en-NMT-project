# config

Every setting of the project lives here, as in hung-asr-aws.

| File | Content |
| --- | --- |
| `my_config.yaml` | Paths, filtering thresholds, set sizes and training-data options |
| `my_config_exp{N}.yaml` | Optional experiment variants, selected with `--exp N` |
| `corpora.yaml` | Registry of the OPUS corpora: version, tier and per-corpus overrides |
| `opus_listing.json` | Saved OPUS API listing for el-en (URLs, pair counts, sizes), used when the API is unreachable. Written by `constructors/opus.py --audit --save_listing` |
| `parser.py` | Loads both files into one object and checks every key |

## Loading

```python
from config.parser import Parser

conf = Parser().get_args()                      # my_config.yaml
conf = Parser().get_args(exp=2)                 # my_config_exp2.yaml
conf = Parser().get_args(config_path='x.yaml')  # any file

conf.dataset_path                    # top-level keys become attributes
conf.filter_args.rules.max_words     # nested sections become Args objects
conf.registry['Europarl'].tier       # corpus registry
conf.get_corpora()                   # selected corpora in dedup priority order
```

Every script takes `--exp N` or `--config path` and passes it on. Call `nmt_utils.environment.set_environment(conf)` before importing any Hugging Face library; it sets `HF_HOME`, `HF_DATASETS_CACHE` and `TMPDIR` from the config.

## Strict keys

The parser accepts exactly the keys it knows:

- An unknown top-level section fails with `WRONG ARG`.
- A nested section fails on a missing **or** an unknown key, for example `filter_args.rules: missing keys [...], unknown keys [...]`. A typo stops the run instead of being silently ignored.
- Every key in `train_args` is checked the same way, and `direction` must be `el-en` or `en-el`.

To add an option, add it to `parser.py` (the key list of its section) **and** to every `my_config*.yaml`.

## Paths

Relative paths are joined under your home directory, and absolute paths are kept as they are. This applies to `tmpdir`, `hf_cache`, `dataset_path`, `results_path` and `checkpoint_path`. `my_config.yaml` points to the space notebooks (`/data/sdp-asr-segr/common/csiargka/...`, see `SPACE.md`). `my_config_lab.yaml` has the same settings with local paths: use it for the TTS pipeline and for the results copied back from space.

All data lives under `{dataset_path}/{pair}/`; `preprocessing/paths.py` describes the layout.

## `my_config.yaml` sections

### `data_args`: paths and machine

| Key | Meaning |
| --- | --- |
| `tmpdir`, `hf_cache`, `dataset_path` | Temporary files, Hugging Face cache, data root |
| `pair` | OPUS pair code (`el-en`); also the name of the data folder |
| `num_workers` | CPU processes for the per-shard pipeline steps. `null`: one per CPU, limited to 1.5 GB of memory each (cgroup limits included) |
| `gpus` | Devices for the scoring step, one worker each. `null`: every visible GPU (`CUDA_VISIBLE_DEVICES`, else `nvidia-smi -L`); a list picks visible devices by index |
| `shard_size` | Rows per parquet shard |
| `seed` | Seed for every random choice: held-out units, samples, set selection, shuffling |

### `main_args`: what to process

| Key | Meaning |
| --- | --- |
| `tiers` | Tiers of `corpora.yaml` to process. Both configs take all four; drop `B'` to leave out OpenSubtitles (77M pairs). |
| `eval_sets` | Eval files (`eval/{name}.jsonl`) removed from training by `decontaminate`. The held-out sets are added automatically. |
| `results_path`, `checkpoint_path` | Not used yet; reserved for training and evaluation |

### `filter_args`: the filtering pipeline (plan section 3)

`samples` is the number of kept and removed pairs saved per step, corpus and reason, for reading by eye. The other keys are grouped by step:

| Subsection | Step | Keys |
| --- | --- | --- |
| `holdout` | 1. In-domain test sets | `corpora` to hold out from, `size` pairs each, `block_size` consecutive lines per held-out unit (a unit never crosses an OPUS document) |
| `normalize` | 2. Normalization | Fixes that can be switched off: `fix_spacing_tonos`, `fix_homoglyphs`, `fix_final_sigma`, `strip_citations` (footnote markers such as `[12]`) `fix_enumerators` (a paragraph number that only one side starts with), `fix_pdf_glyphs` ("piου" -> "που", "Συμßούλιο" -> "Συμβούλιο"), `fix_punct_spacing` (tokenized text), `strip_list_markers` (a leading bullet or dialogue dash) and `greek_question_mark` ("?" closing a Greek clause -> ";"). NFC, HTML, control-character and whitespace cleanup always run. |
| `decontaminate` | 1b. Remove eval overlap | `ngram` size for overlap matching; `min_words` below which eval sentences are not exact-matched |
| `dedup` | 3. Deduplication | `loose`: pairs that differ only in case or punctuation are duplicates; `ignore_accents`: also those that differ only in Greek accents; `max_translations` per identical Greek sentence and per identical English sentence; `max_per_template`: pairs per Greek line with accents and every token holding a digit or Latin letter masked (`null`: off) |
| `rules` | 4. Rule filters | Word-count range, `max_word_chars`, character-length ratio (el/en), minimum Greek/Latin letter share, `min_accented` (share of the Greek words needing an accent that have one), `max_non_alpha` share, `max_repeat` for repeated tokens, whether numbers and URLs must match; `script_ignore_shared` (the Greek share ignores words copied from the English side); `junk_tiers` (tiers checked for adult/spam and website boilerplate); `max_partial_ratio` (`null`: off); `max_oov`, `oov_min_words`, `vocab_corpora`, `vocab_min_count` for the word-list rule (`max_oov: null`: off) |
| `langid` | 5. Language ID | `model` (`glotlid`, `openlid` or `lid176`); `reject_confidence`: a pair is removed when another language is the top label with at least this probability; `min_words` below which a side is not checked; `num_workers` (each holds a copy of the model; `null`: one per 3 GB of memory, at most one per CPU) |
| `scoring` | 6. Adequacy scores | `tiers` to score (all four by default); Bicleaner model, command and arguments; LaBSE model, batch size and `labse_fp16` |
| `quality` | 7. Quality cut | `min_bicleaner` and `min_labse`: one value per tier, `null` to skip a check; `max_pairs`: optional budget for the non-A tiers together; `temperature` for spreading that budget over corpora |

The thresholds are starting values. Tune the rule thresholds by reading the samples (`python preprocessing/report.py inspect`) and the quality thresholds by reading the score bands (`python preprocessing/report.py bands`).

A pair survives the quality cut when both scores reach the thresholds of its tier. A corpus can replace its tier's Bicleaner threshold with `min_bicleaner` in `corpora.yaml`.

`bicleaner_cmd` points to Bicleaner-AI in an env of its own, since it needs TensorFlow and numpy < 2 (install: `LOCAL.md`, step 2b). `my_config_lab.yaml` (and the `my_config_local.yaml` written from it) use `/data-sinno/c.siargkas/envs/bicleaner/bin/bicleaner-ai-classify`; `my_config.yaml` (space) keeps `null`, because space cannot download the model. With `null`, scoring uses LaBSE only and the quality cut skips the Bicleaner thresholds.

### `set_args`: final data sets (plan section 4)

| Key | Meaning |
| --- | --- |
| `temperature` | How sets spread over corpora: 1 is proportional to corpus size; higher values move towards equal shares |
| `bridge.size`, `bridge.tier_a_share` | Bridge set size and the share drawn at random from Tier A; the rest is the best-scoring A-/B pairs |
| `bridge.clean_bicleaner` | Rows at or above this score (and all Tier A rows) are marked `is_clean`, for the clean-only end of stage 1 |
| `sft.size`, `sft.corpora` | SFT set size and the human-translated corpora it draws from |
| `sft.web_top_fraction` | Share of each A-/B corpus, by Bicleaner score, that may also enter the SFT set |
| `sft.min_bicleaner`, `sft.min_labse` | Both scores must pass |
| `sft.min_words`, `sft.max_words` | Length window, on both sides |
| `preference_size` | Next-best SFT candidates kept apart as CPO sources, never overlapping the SFT set |

### `train_args`: training data

| Key | Meaning |
| --- | --- |
| `direction` | `el-en` (Greek to English) or `en-el` |
| `train_set` | Set to train on: `bridge` or `sft` |
| `eval_set` | Eval file used for validation (`flores_dev`) |
| `micro_data`, `micro_size` | Train on a small subset, for debugging |
| `randomize` | Shuffle the training set |

### `tts_args`: Greek text for TTS

| Key | Meaning |
| --- | --- |
| `corpora` | OPUS corpora to take Greek sentences from |
| `min_words` | Shortest sentence to keep, counting words and numbers. There is no upper limit. |

The TTS side task reads its `tts_args` from `my_config_lab.yaml`; pass it with `--config`. See "Greek text for TTS" in `preprocessing/README.md`.

## `corpora.yaml`: corpus registry

One entry per OPUS corpus, keyed by its exact OPUS name:

```yaml
EUbookshop: {version: v2, tier: A, domain: eu_publications, min_bicleaner: 0.5}
```

| Field | Required | Meaning |
| --- | --- | --- |
| `version` | yes | OPUS release to download |
| `tier` | yes | `A` (curated or human-translated), `A-` (curated crawl, mined Wikipedia), `B` (web-mined), `B'` (subtitles) |
| `domain` | yes | Label for reports and set composition |
| `enabled` | no, default `True` | `False` keeps the entry but skips the corpus |
| `note` | when disabled | Why the corpus is skipped |
| `min_bicleaner` | no | Replaces the tier's `quality.min_bicleaner` for this corpus |
| `cap` | no | Maximum pairs kept by the quality cut, best Bicleaner first (no corpus sets one now) |

**Order matters.** When the same pair appears in several corpora, dedup keeps the copy from the corpus listed first: by tier (A, A-, B, B'), then by position in the file. Human-translated corpora are therefore listed first.

The file lists all 113 corpora OPUS has for el-en. 75 are enabled (233M pairs; 74 and 156M without OpenSubtitles, tier `B'`). The other 38 have `enabled: False` and a note:

- **30 mirrors** of an enabled corpus (MultiHPLT, NLLB, MultiMaCoCu, each ELRA-W0xxx with an ELRC twin, the unnumbered ELRC sets). Filtering them would add nothing, since dedup removes the copies.
- **8 that are not sentence pairs or not text to imitate**: XLEnt, LinguaTools-WikiTitles, KDE4, GNOME, translatewiki, tldr-pages, bible-uedin, Ubuntu (empty). Set `enabled: True` to filter one like the others.

Some OPUS listing rows have shifted columns (ELRC-EMEA shows 13.7M pairs, which is its Greek token count). Those archives are fine; they are mirrors of numbered sets.

`python constructors/opus.py --audit` compares the file with the live OPUS listing and exits with an error when a corpus is new, gone or has a newer version. The pair count after each entry comes from the OPUS API on 2026-12-09.
