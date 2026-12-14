# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Greek↔English MT research code. The plan (`claude_notes/Greek–English NMT Project Guide.md`) composes two frozen LLMs (Llama-Krikri-8B and an English-strong LLM) through a learned cross-attention bridge, following the Dual-Fusion ASR project (`~/PycharmProjects/hung-asr-aws`), whose layout and conventions this repo copies. So far only the **data side** exists: config, OPUS/eval-set constructors, the filtering pipeline (plan section 3) and the set builders (section 4). `nmt_utils/` (model, training), `baselines/` and `evaluations/` are still placeholders.

The immediate goal is to filter every OPUS el-en corpus and keep only the good pairs. That output is `stages/quality/`.

Code is developed locally in PyCharm. The data run happens on the lab servers (kronos), whose data disk `/data-sinno` is shared with the workstation; `LOCAL.md` is its runbook. `config/my_config_lab.yaml` is the lab config (paths on `/data-sinno`), and `config/my_config_local.yaml` is written from it per machine (the GPUs to use). The space GPU notebooks (`space-instructions.md`, `SPACE.md`, `config/my_config.yaml`) cannot download OPUS or Hugging Face models, so they are not used for the data run. There is no test suite or linter.

## Running things

Run everything from the repo root. Each entrypoint does `sys.path.insert` on the repo root and imports packages as `config.*`, `preprocessing.*`, `nmt_utils.*`. All take `--exp N` (`config/my_config_exp{N}.yaml`) or `--config path`.

```bash
python constructors/opus.py [--corpora Europarl SETIMES] [--download_only]   # OPUS -> stages/raw
python constructors/opus.py --audit   # registry vs the live OPUS listing
python constructors/flores.py      # FLORES+ dev/devtest (gated: accept terms, huggingface-cli login)
python constructors/ntrex.py       # NTREX-128

python preprocessing/pipeline.py --steps all
python preprocessing/pipeline.py --steps rules langid --corpora Europarl --overwrite
python preprocessing/report.py table
python preprocessing/report.py inspect --stage rules --corpus HPLT --reason numbers -n 20
python preprocessing/report.py bands --corpus QED --column labse   # pairs per score band, to set thresholds
python preprocessing/results.py    # summary.md, CSV tables and figures of a finished run -> reports/results/
python preprocessing/lengths.py    # sentence lengths, raw against kept -> reports/lengths/
python preprocessing/export_jsonl.py   # the filtered corpus as JSON lines, one file per corpus -> jsonl/
python preprocessing/package.py --kind original|cleaned   # aligned .el/.en text of config/package_list.txt -> packages/
```

On space the whole run is one command, `python preprocessing/run_all.py` (`--smoke` for 4 small corpora): `check_env.py`, `constructors/opus.py`, NTREX and FLORES-200, `pipeline.py --steps all`, then `export.py`, which packs a summary bundle and `stages/quality` as one tar per corpus into `{root}/export/`. Each run logs to `reports/logs/run-{time}/` (`run.log`, `status.json`, `provenance.txt`, config copies).

Steps, in order: `holdout` (1), `normalize` (2), `decontaminate` (1b), `dedup` (3), `rules` (4), `langid` (5), `score` (6, GPUs), `quality` (7), `sets` (section 4), `report`.

## Architecture

### Config
- `config/parser.py::Parser.get_args(exp)` loads `my_config.yaml` (sections `data_args`, `main_args`, `filter_args`, `set_args`, `train_args`) and `config/corpora.yaml` (the OPUS corpus registry). Nested sections go through `section()`, which fails on **missing and unknown** keys. To add an option, add it to `parser.py` and to every `my_config*.yaml`.
- `get_corpora()` returns corpus names in dedup priority order (tier A, A-, B, B', then file order). Order in `corpora.yaml` therefore decides which duplicate survives.
- `corpora.yaml` lists every OPUS el-en corpus. Mirrors and non-sentence corpora have `enabled: False` and a `note`.
- Relative paths are joined under `~`; absolute paths are kept as they are.
- `nmt_utils/environment.py::set_environment(conf)` must run before any Hugging Face import (sets `HF_HOME`, `HF_DATASETS_CACHE`, `TMPDIR`). Preprocessing modules import HF libraries lazily inside functions for this reason.

### Data layout (`preprocessing/paths.py`)
Everything is under `{dataset_path}/{pair}/`: `downloads/`, `stages/{stage}/{corpus}/part-NNNNN.parquet`, `eval/{name}.jsonl`, `sets/{name}/`, `reports/`. Each stage folder also holds `_stats.json` (rows in/out, removals per reason) and `_samples_{kept,removed}.parquet` (for the plan's "read 100 kept and 100 removed").

### Pipeline mechanics (`preprocessing/shards.py`)
- A step is a picklable `shards.Step`: `fn(df) -> (df, reasons)`; `''` keeps a row, any other string removes it and becomes the reason label. `run_stage` maps it over shards with a process pool.
- Resume is by fingerprint, not file time: each output shard stores a hash of the step (class, `version`, `state()`) and of its input shard's fingerprint. **Bump a step's `version` when you change what it writes**, or finished shards will not re-run.
- Global steps (`dedup`, `quality`) compute one code array per shard in the main process, then apply it through `MaskFn`. They recompute the decisions on every run but rewrite only shards whose decisions changed, so later stages (GPU scoring) stay valid. `sets` reads the `quality` stage directly.
- `langid` removes a pair only when another language is the top label with high probability. Requiring high confidence in the expected language removes good English (GlotLID has 2,060 labels).
- Held-out pairs are not cut out of the corpora by `holdout`; `decontaminate` removes them (and any copies elsewhere) by matching normalized text against every eval set. It refuses to run if an eval file is missing.
- `score` scores every tier and runs one spawned worker per GPU. Bicleaner-AI is a subprocess (`bicleaner_cmd`), so it lives in a TensorFlow env of its own (`/data-sinno/c.siargkas/envs/bicleaner`, `LOCAL.md` step 2b); `bicleaner_cmd: null` scores with LaBSE only. The en-el model reads English in column 1 and Greek in column 2. The real Bicleaner-AI has not been run with this code yet.
- `quality` keeps a pair when both scores reach the thresholds of its tier (`filter_args.quality`). `min_labse` was set from the first full run's score bands (Dec 2026). `min_bicleaner` is 0.1 for tier A (EUbookshop 0.3), a veto on clear non-translations, because Bicleaner rejected many correct but free human translations; the other tiers' values are still starting values. No corpus has a `cap` (OpenSubtitles keeps every pair that passes).
- The `rules` step's `oov` rule builds word lists from `rules.vocab_corpora` at the `dedup` stage on each run (`preprocessing/vocab.py`, written to `stages/rules/_vocab_*.txt`); workers load them from disk, and their hash is in the step's fingerprint.
- Sets keep both languages. `preprocessing/prepare.py::make_data_module` maps them to `source`/`target` for `train_args.direction` and normalizes eval sources (never references).

### Greek text for TTS (`preprocessing/tts.py`)
A separate CPU pipeline run with `--config config/my_config_lab.yaml`. It reads `stages/raw` and writes `stages/tts_*` and `tts/{corpus}/{clean,needs_tn}.csv`. Don't use `pipeline.py --corpora` for this: `dedup` would overwrite the NMT stage with a subset of the corpora.

## Gotchas
- Don't name a module after a stdlib one (`io.py`, `parser`-like names in new packages). Scripts run as `python preprocessing/x.py` put `preprocessing/` first on `sys.path`.
- `Parser` drops its argparse object when pickled (`__getstate__`), so `conf` can be sent to worker processes.
- fastText's single-string `predict` fails under numpy 2. `lid.py` passes lists, which works with numpy 1 and 2.
- xxhash 4 (space) only hashes bytes: encode text first. Encoded bytes give the same digests xxhash 3 gave for `str`, so dedup decisions match across machines.
- `num_workers`, `gpus` and `langid.num_workers` are `null`: counts come from `nmt_utils/environment.py` (CPU affinity and cgroup limits, visible GPUs).
