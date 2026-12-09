# Filtering every OPUS el-en corpus on space (2 × B300 per notebook)

How to run the whole data pipeline on the space notebooks and bring the results back to the local machine.
`space-instructions.md` describes the machine; this file only covers this project. Run each command on one
line (long pasted lines get split).

One command does the whole run (`preprocessing/run_all.py`):

1. checks the machine (`preprocessing/check_env.py`);
2. downloads and converts the 75 enabled OPUS corpora: 233M pairs, about 19 GB of archives;
3. builds NTREX and FLORES-200;
4. runs every filtering step;
5. packs the results for download (`preprocessing/export.py`).

Every phase resumes, so after a crash or a notebook restart the same command continues where it stopped.

| What | Where |
| --- | --- |
| this repo | `$B/projects/el-en-NMT-project` (`$NREPO`) |
| Python env | `$B/venvs/el-en-nmt` (`$V`), uv venv, Python 3.12, `requirements-space.txt` |
| data, every stage, reports, logs of each run | `$B/cache/datasets/el-en-nmt/el-en/` (`dataset_path` in `config/my_config.yaml`) |
| results to download | `$B/cache/datasets/el-en-nmt/el-en/export/` |
| GlotLID and LaBSE weights | `$B/hf/hub` (`hf_cache`) |
| console log of the background job | `$B/logs/el-en-filter.log` |

`B=/data/sdp-asr-segr/common/csiargka`. Everything above is on `/data`, so it is shared by all notebooks and
survives restarts.

## 0. Before the first run: push the code

This repo reaches space through GitHub. Commit and push locally; on space, `git pull` (step 1). If an error
repeats with the same line numbers after a fix, space is still running the old code.

## 1. Once on space (any notebook)

Repo (same GitHub token procedure as for the other projects):
```bash
cd /data/sdp-asr-segr/common/csiargka/projects && git clone https://github.com/chrissiargas/el-en-NMT-project.git el-en-NMT-project
```
Env file, written in one line:
```bash
printf '%s\n' 'source /data/sdp-asr-segr/common/csiargka/asr-judge.env' 'export B=/data/sdp-asr-segr/common/csiargka' 'export NREPO=$B/projects/el-en-NMT-project V=$B/venvs/el-en-nmt' 'export PATH=$V/bin:$PATH' 'export WANDB_MODE=offline' > /data/sdp-asr-segr/common/csiargka/el-en-nmt.env
```
```bash
source /data/sdp-asr-segr/common/csiargka/el-en-nmt.env && mkdir -p $B/logs
```
Python env. torch 2.14.0 (CUDA 13), numpy, transformers and datasets are the versions of the hung-asr-aws
venv, so they come from the shared uv cache:
```bash
uv venv --python 3.12.12 --python-preference only-managed $V
```
```bash
uv pip install --python $V/bin/python -r $NREPO/requirements-space.txt
```

### Models

Language ID needs GlotLID (`cis-lmu/glotlid`, 750 MB) and scoring needs LaBSE
(`sentence-transformers/LaBSE`, 1.8 GB). Both must be in `$B/hf/hub`, because the Hub is offline on space.
Check:
```bash
ls $B/hf/hub | grep -i "glotlid\|labse"
```
If they are missing, either way works:

- **The Hub may be reachable through the proxy.** Try a download with the offline flag lifted for one command:
  ```bash
  HF_HOME=$B/hf HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download as s; print(s('cis-lmu/glotlid', allow_patterns=['model.bin'])); print(s('sentence-transformers/LaBSE', allow_patterns=['*.json', '*.txt', 'model.safetensors', '1_Pooling/*', '2_Dense/config.json', '2_Dense/model.safetensors']))"
  ```
  An error that mentions an HTML page, or `WebKeeper`, means the filter blocks it.
- **Copy them from the local machine**, where both are in the cache. Pack them locally (2.5 GB):
  ```bash
  tar -cf ~/hf-models-for-space.tar -C /data-sinno/c.siargkas/datasets/el-en-nmt/huggingface/hub models--cis-lmu--glotlid models--sentence-transformers--LaBSE
  ```
  Then copy the tar to space and unpack it into the cache there:
  ```bash
  tar -xf <the tar> -C $B/hf/hub && ls $B/hf/hub | grep -i "glotlid\|labse"
  ```

## 2. Every new notebook (and after every restart)

```bash
source /data/sdp-asr-segr/common/csiargka/el-en-nmt.env && echo "source $B/el-en-nmt.env" >> ~/.bashrc && cd $NREPO && git pull
```
Pre-flight check. It takes about a minute and changes nothing. It loads both models offline and runs them on
one sentence pair, and it tests every web service the run needs (a web filter answers with an HTML page, so
it checks what comes back):
```bash
cd $NREPO && python preprocessing/check_env.py
```
It must end with `all checks passed`. The `FAIL` lines say what is missing (see Troubleshooting). Also read
the `machine:` and `disk:` lines: the run uses about 280 GB, and dedup needs about 15 GB of memory at its peak.

GPUs left busy by another job (vLLM servers, for example) show as `GPU n ...: ... in use by another job`. Ask
before stopping anything that is not yours:
```bash
nvidia-smi; pgrep -af "vllm|torchrun|python"
```

## 3. Smoke run (about 10 minutes)

Four small corpora (TED2020, Wikipedia, Books and one ELRC set) go through every phase, into a separate folder:
```bash
cd $NREPO && python preprocessing/run_all.py --smoke
```
The output must end with `run_all: done` and `export ok`. Then delete it:
```bash
rm -rf $B/cache/datasets/el-en-nmt-smoke
```

## 4. Full run

```bash
cd $NREPO && nohup python preprocessing/run_all.py > $B/logs/el-en-filter.log 2>&1 &
```
How long it takes depends on the download speed, which has not been measured on space. Local throughputs:
- language ID: 1,700 pairs/s per CPU process;
- LaBSE: 1,600 pairs/s on one RTX 2080 Ti; the two B300s should be well over ten times that.

Expect it to take most of a day. The phases, in order:

| Phase | What | Notes |
| --- | --- | --- |
| check | `check_env.py` | stops the run on a `FAIL` (`--ignore_check` to go on) |
| download | `constructors/opus.py`, 4 corpora at a time | each corpus is tried 3 times; a failed one stops the run before filtering, because dedup is global |
| eval | NTREX from GitHub, FLORES-200 from its public archive | built once; FLORES+ needs a Hub login, so space uses FLORES-200 (`--flores_source`) |
| pipeline | `pipeline.py --steps all` | holdout, normalize, decontaminate, dedup, rules, langid, score (both GPUs), quality, sets, report |
| export | `export.py` | summary bundle + `stages/quality` as one tar per corpus |

Bicleaner-AI is off (`scoring.bicleaner_cmd: null`): it needs TensorFlow on the B300s and its own model,
neither of which is set up on space. The quality step then keeps a pair when its LaBSE score reaches its
tier's threshold. Adding Bicleaner later re-scores every pair.

## 5. Monitor (any notebook)

```bash
tail -f $B/logs/el-en-filter.log
```
(Ctrl-C stops only `tail`.) Which phase is running, and how each finished one ended:
```bash
cat $(cat $B/cache/datasets/el-en-nmt/el-en/reports/logs/LATEST)/status.json
```
The cause of a failure:
```bash
grep -n -m5 -B2 -A25 "Traceback\|FAIL\|FAILED" $B/logs/el-en-filter.log
```
Pairs kept and removed so far, per step and corpus:
```bash
cd $NREPO && python preprocessing/report.py table
```

Each run also gets its own folder, `reports/logs/run-<date>-<time>/`. It holds `run.log` (the same output as
the console log), `status.json`, `config.yaml` and `corpora.yaml` as they were, and `provenance.txt` (git
commit, uncommitted changes, package versions, CPUs, memory, `nvidia-smi`).

## 6. Stop and resume

```bash
pkill -f preprocessing/run_all.py
```
This also stops the phase it was running, with its worker processes. Check with
`pgrep -af "run_all|pipeline.py|opus.py"`. To resume, run the same command again. Finished downloads,
converted corpora and finished shards are kept:
```bash
cd $NREPO && nohup python preprocessing/run_all.py >> $B/logs/el-en-filter.log 2>&1 &
```
Other entry points (all of them resume):
```bash
cd $NREPO && nohup python preprocessing/run_all.py --from pipeline >> $B/logs/el-en-filter.log 2>&1 &
```
```bash
cd $NREPO && python preprocessing/run_all.py --from pipeline --steps quality sets report
```
The second one is how to apply new `filter_args.quality` thresholds: it takes minutes, because the scores are
kept.

## 7. Download the results

```bash
ls -la $B/cache/datasets/el-en-nmt/el-en/export && cat $B/cache/datasets/el-en-nmt/el-en/export/MANIFEST.md
```

| File | What | Size |
| --- | --- | --- |
| `el-en-summary.tar.gz` | everything needed to read the run: removal tables, removals per reason, kept/removed samples of every step and corpus, score distributions and band samples, eval sets, logs, config | tens of MB |
| `quality/<corpus>.tar` | the filtered corpus: every pair that passed all steps, with its scores | about 15–20 GB in all |
| `SHA256SUMS`, `MANIFEST.md` | checksums; pairs and size of every file | small |

Download the summary first: it is enough to judge the run and to choose thresholds. To re-tune the quality
thresholds locally without the GPUs, also pack the score stage (every pair before the quality cut, about
25 GB):
```bash
cd $NREPO && python preprocessing/run_all.py --from export --export_stages quality score
```

## 8. Use the results locally

`config/my_config_tts.yaml` is the local config: same settings, local paths. Unpack everything into its
`dataset_path`. Paths inside the archives start with `el-en/`, so this rebuilds the layout the code reads:
```bash
cd <folder with the downloaded files> && sha256sum -c SHA256SUMS && D=/data-sinno/c.siargkas/datasets/el-en-nmt && tar -xzf el-en-summary.tar.gz -C $D && for f in */*.tar; do tar -xf $f -C $D; done
```
```bash
python preprocessing/report.py table --config config/my_config_tts.yaml
```
```bash
python preprocessing/report.py inspect --config config/my_config_tts.yaml --stage rules --corpus HPLT --reason numbers -n 20
```
```bash
python preprocessing/report.py bands --config config/my_config_tts.yaml --corpus HPLT --edges 0.6 0.7 0.8
```
`bands` works from the summary alone: without the score shards it reads `reports/score_distribution.csv` and
`reports/score_band_samples.parquet`. With the score tars unpacked, new thresholds can be applied locally:
```bash
python preprocessing/pipeline.py --config config/my_config_tts.yaml --steps quality sets report
```
Read the filtered pairs with pandas:
```python
import pandas as pd, glob
pairs = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob('/data-sinno/c.siargkas/datasets/el-en-nmt/el-en/stages/quality/HPLT/part-*.parquet')))
```
Columns: `el`, `en`, `doc_id`, `line_id` (position in the OPUS archive), `corpus`, `tier`, `el_words`,
`en_words`, `lid_el`, `lid_en`, `labse`, `bicleaner` (empty while Bicleaner is off).

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| check: `language ID model glotlid: ... LocalEntryNotFoundError` or `OfflineModeIsEnabled` | GlotLID is not in `$B/hf/hub`: see Models (step 1) |
| check: `LaBSE ...: ... couldn't connect` / `not found` | same, for `models--sentence-transformers--LaBSE` |
| check: `note  OPUS API ...: ... not JSON` | the API is blocked (it is on space as of 2026-12-09). Harmless while the archive store line is `ok`: downloads take their URLs from `config/opus_listing.json` |
| check: `note  archive host refused ...` | the filter blocks that name of the archive store (`object.pouta.csc.fi` is blocked on space as of 2026-12-09). Harmless while the `OPUS archive store` line is `ok`: downloads use the other name, `a3s.fi`, which serves the same files |
| check: `FAIL  OPUS archive store ...` | the filter blocks both names of the archive store. The archives (19 GB) then have to be downloaded elsewhere and copied to `$B/cache/datasets/el-en-nmt/el-en/downloads/`; `opus.py` skips any corpus whose zip is already there |
| check: `FLORES-200 archive` FAIL | download `https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz` elsewhere (25 MB), copy it to space, and add `--flores_tarball <path>` to the run_all command |
| check: `NTREX on GitHub` FAIL | copy `eval/ntrex.jsonl` from a machine where `python constructors/ntrex.py` works to `$B/cache/datasets/el-en-nmt/el-en/eval/` |
| check: `GPU n ...: in use by another job` | see step 2; the score step needs memory on both GPUs |
| check: `disk:` FAIL | free space on `/data`, or leave OpenSubtitles out: `main_args.tiers: ['A', 'A-', 'B']` (77M pairs fewer) |
| `[raw] FAILED <corpus>` and the run stops after download | a network error survived 3 tries. Run the same command again: partial downloads resume |
| `[raw] WARNING <corpus>: n lines, OPUS lists m pairs` | the OPUS listing is wrong for some corpora (shifted columns); harmless |
| a Python traceback in a phase | send me the traceback with the 20 lines above it (`grep` in step 5) |
| `Bus error` or killed workers | memory: set `data_args.num_workers` (e.g. 16) and `filter_args.langid.num_workers` (e.g. 8) in `config/my_config.yaml`, push, pull, resume |
