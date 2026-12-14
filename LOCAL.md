# Filtering every OPUS el-en corpus on a local machine

The whole run, from `git clone` to the filtered corpus, on any Linux machine with internet access and an
NVIDIA GPU. (Space cannot download OPUS or Hugging Face models: see `SPACE.md`, "Network".)

What the machine needs:

| | Needed | Why |
| --- | --- | --- |
| disk | about 300 GB free in one folder (`$D` below) | 19 GB of OPUS archives, then every stage of 233M pairs |
| memory | 20 GB free | dedup holds every pair's hashes: about 14 GB at its peak |
| GPU | one or more free NVIDIA GPUs, 8 GB or more | LaBSE and Bicleaner-AI scoring, one worker per GPU |
| CPUs | as many as possible | used automatically, limited to one process per 1.5 GB of memory |
| network | opus.nlpl.eu, object.pouta.csc.fi, huggingface.co, github.com, dl.fbaipublicfiles.com | downloads |

It takes under an hour of downloads, several hours of CPU steps, then scoring: LaBSE took 7.6 hours on two
RTX 3090s; Bicleaner-AI's speed has not been measured yet and will add to that. Each command below is one line.

## 1. Code

```bash
mkdir -p ~/PycharmProjects && cd ~/PycharmProjects && git clone https://github.com/chrissiargas/el-en-NMT-project.git && cd el-en-NMT-project
```
(The repo is private: git asks for your GitHub user name and a token as the password.) Every later command
runs from this folder.

## 2. Python env

Python 3.12 in its own conda env:
```bash
conda create -n el-en-nmt python=3.12 -y && conda activate el-en-nmt
```
(Without conda: `python3.12 -m venv ~/venvs/el-en-nmt && source ~/venvs/el-en-nmt/bin/activate`.)

Which torch build to install depends on the NVIDIA driver:
```bash
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
```
- **Driver 580 or newer:** the pinned versions, as on space (torch 2.14.0 for CUDA 13):
  ```bash
  pip install -r requirements-space.txt
  ```
- **Driver 570 to 579:** torch for CUDA 12.8 (the local workstation runs torch 2.9.1+cu128), then the rest:
  ```bash
  pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128 && grep -v "^torch" requirements-space.txt | pip install -r /dev/stdin
  ```
- **Older driver:** pick the matching CUDA build at https://pytorch.org/get-started/locally/, install torch
  from it, then run the second half of the line above.

## 2b. Bicleaner-AI env (once per machine family)

Bicleaner-AI, the second quality score, needs TensorFlow and numpy < 2, so it lives in an env of its own; the
pipeline calls its command as a subprocess (`filter_args.scoring.bicleaner_cmd`). On the lab servers put it on
the shared disk, where every machine finds it at the path the config names:
```bash
conda create -p /data-sinno/c.siargkas/envs/bicleaner python=3.11 -y
```
```bash
/data-sinno/c.siargkas/envs/bicleaner/bin/pip install --no-cache-dir "bicleaner-ai==3.6" "tensorflow[and-cuda]>=2.16,<2.21"
```
(TensorFlow's CUDA libraries need driver 525 or newer.) Test it on two pairs; the first run downloads the en-el
model (about 1 GB) into the shared Hugging Face cache. TensorFlow takes every GPU it can see, so give it one
free GPU (here 2), as the score step does:
```bash
printf 'The cat sleeps on the sofa.\tΗ γάτα κοιμάται στον καναπέ.\nThe cat sleeps on the sofa.\tΗ Επιτροπή ενέκρινε τον προϋπολογισμό.\n' | CUDA_VISIBLE_DEVICES=2 TF_FORCE_GPU_ALLOW_GROWTH=true HF_HOME=/data-sinno/c.siargkas/datasets/el-en-nmt/huggingface /data-sinno/c.siargkas/envs/bicleaner/bin/bicleaner-ai-classify --scol 1 --tcol 2 --disable_hardrules - - bitextor/bicleaner-ai-full-en-el
```
It prints both lines with a score added: high (near 1) for the first, low for the second. To run without
Bicleaner, set `filter_args.scoring.bicleaner_cmd: null`: the quality cut then uses LaBSE alone.

Licenses: Bicleaner-AI is GPL-3.0 and its en-el model CC BY-SA 4.0. Both allow research and commercial use;
the model is only used to filter.

## 3. Config for this machine

The data folder, `$D`, needs about 300 GB free. On the lab server use the shared disk: GlotLID and LaBSE are
already in its cache there, and anything already downloaded is reused.
```bash
export D=/data-sinno/c.siargkas/datasets/el-en-nmt && mkdir -p $D && df -h $D
```
Write `config/my_config_local.yaml`: the local config with every path under `$D`, CPU workers detected
automatically, and the GPUs to score on. Check `nvidia-smi` first and list only GPUs nobody else is using
(here only 2; leave the last argument out to use every GPU):
```bash
python -c "import yaml, sys; D = sys.argv[1].rstrip('/'); assert D.startswith('/'), 'the data folder must be an absolute path, got ' + D; G = yaml.safe_load(sys.argv[2]) if len(sys.argv) > 2 else None; c = yaml.safe_load(open('config/my_config_lab.yaml')); c['data_args'].update(tmpdir=D + '/tmp', hf_cache=D + '/huggingface', dataset_path=D, num_workers=None, gpus=G); c['main_args'].update(results_path=D + '/results', checkpoint_path=D + '/checkpoints'); c['filter_args']['langid']['num_workers'] = None; yaml.safe_dump(c, open('config/my_config_local.yaml', 'w'), sort_keys=False, allow_unicode=True); print('wrote config/my_config_local.yaml: data in', D, '- GPUs', G or 'all visible')" /data-sinno/c.siargkas/datasets/el-en-nmt "[2]"
```
The first value is the data folder (`$D`), the second the GPU numbers, as `nvidia-smi` numbers them. The folder
is written out because `$D` is empty in a new terminal: the GPU list would then be taken for the folder.
Every other setting is the same as on the other machines: all 75 enabled corpora (OpenSubtitles included,
with no cap), LaBSE and Bicleaner-AI (`bicleaner_cmd` points at the env of step 2b), the same thresholds. The file holds this machine's paths and GPUs, so git ignores
it. If the free GPUs change, edit `data_args.gpus` in it, then resume (step 6).

Run one job per data folder at a time: two machines writing the same `$D` would overwrite each other's
shards.

## 4. Pre-flight check (a few minutes)

```bash
python preprocessing/check_env.py --config config/my_config_local.yaml
```
If GlotLID and LaBSE are not in `$D/huggingface` yet, it downloads them (2.7 GB). It must end with
`all checks passed`. A `FAIL` line names the problem (see Troubleshooting).

## 5. Smoke run (about 10 minutes)

Four small corpora through every step, into a separate folder (`$D-smoke`):
```bash
python preprocessing/run_all.py --config config/my_config_local.yaml --smoke --until pipeline
```
It must end with `run_all: done`. Then delete it:
```bash
rm -rf /data-sinno/c.siargkas/datasets/el-en-nmt-smoke
```

## 6. Full run

```bash
nohup python preprocessing/run_all.py --config config/my_config_local.yaml --until pipeline > /data-sinno/c.siargkas/datasets/el-en-nmt/el-en-filter.log 2>&1 &
```
- It downloads every corpus, builds the test sets (NTREX, FLORES-200), runs every filtering step, and writes
  a log folder per run under `$D/el-en/reports/logs/`. `--until pipeline` skips the export step, which packs
  results for moving them to another machine.
- Closing the terminal does not stop it. A reboot or suspend does: run the same command again, with `>>` in
  place of `>`, and it continues where it stopped.
- Leave the GPU to it while it scores.

**Re-filtering after the rules change.** Run the same command. The downloads, test sets and held-out sets are
reused; every step whose code or settings changed runs again, with all the steps after it (each shard
records a fingerprint of the step that wrote it). After the December 2026 changes to normalize, dedup, rules,
scoring and the sets, that is every step from normalize on, including scoring. Nothing needs deleting first:
the old outputs are overwritten.

## 7. Monitor

```bash
tail -f /data-sinno/c.siargkas/datasets/el-en-nmt/el-en-filter.log
```
(Ctrl-C stops only `tail`.) Which phase is running, and how each finished one ended:
```bash
cat $(cat /data-sinno/c.siargkas/datasets/el-en-nmt/el-en/reports/logs/LATEST)/status.json
```
The cause of a failure:
```bash
grep -n -m5 -B2 -A25 "Traceback\|FAIL\|FAILED" /data-sinno/c.siargkas/datasets/el-en-nmt/el-en-filter.log
```
Pairs kept and removed so far, per step and corpus:
```bash
python preprocessing/report.py table --config config/my_config_local.yaml
```
Stop it (this also stops the step it is running):
```bash
pkill -f preprocessing/run_all.py
```

## 8. Results

The filtered corpus is `$D/el-en/stages/quality/{corpus}/part-*.parquet`: every pair that passed all steps,
with columns `el`, `en`, `corpus`, `tier`, `doc_id`, `line_id` (position in the OPUS archive), `el_words`,
`en_words`, `lid_el`, `lid_en`, `labse`, `bicleaner`.

Statistics and figures of the whole run, written to `.../el-en/reports/results/` (a few minutes; needs
`pip install matplotlib`): `summary.md` with the headline numbers and tables per tier, domain and corpus, CSV
tables, and figures of where the pairs went, what was kept per corpus and domain, the LaBSE scores per tier
with their thresholds, sentence lengths, and the main removal reasons:
```bash
python preprocessing/results.py --config config/my_config_local.yaml
```
Sentence lengths before filtering and after, to check the filtered corpus is not made of short lines (written to
`.../el-en/reports/lengths/`; percentiles, length bands, the share of words per band, figures):
```bash
python preprocessing/lengths.py --config config/my_config_local.yaml
```
What each step removed, and why:
```bash
python preprocessing/report.py table --config config/my_config_local.yaml
```
```bash
python preprocessing/report.py inspect --config config/my_config_local.yaml --stage rules --corpus HPLT --reason numbers -n 20
```
How many pairs fall in each score band, with examples (`--column bicleaner` for Bicleaner):
```bash
python preprocessing/report.py bands --config config/my_config_local.yaml --corpus HPLT --column labse --edges 0.6 0.7 0.8
```
A pair is kept when both scores reach its tier's thresholds. `filter_args.quality.min_labse` was set from the
first run's score bands (A 0.7, A- 0.75, B 0.75, B' 0.7). `min_bicleaner` is A 0.1 (EUbookshop 0.3), others 0.7
(OpenSubtitles 0.8): on Tier A, Bicleaner rejected many correct but freely worded translations at 0.5, so there it
only vetoes clear non-translations (Dec 2026). The other tiers' values are still starting values. Change them in
`config/my_config_local.yaml`, then apply them. This takes minutes, because the scores are kept:
```bash
python preprocessing/run_all.py --config config/my_config_local.yaml --from pipeline --until pipeline --steps quality sets report
```

To copy the results to another machine, `python preprocessing/export.py --config config/my_config_local.yaml`
packs them into `$D/el-en/export/` (`MANIFEST.md` there says how to unpack).

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| check: `FAIL  OPUS ...`, `NTREX ...` or `FLORES ...` with "an HTML page" | a web filter or proxy blocks the site; this machine cannot run it either |
| check: `FAIL  language ID model` / `LaBSE` | the Hugging Face download failed. Run the check again; behind a proxy, set `HTTPS_PROXY` |
| check: `FAIL  disk` | choose a bigger `$D` (step 3), or leave OpenSubtitles out: `main_args.tiers: ['A', 'A-', 'B']` in the config (77M pairs fewer) |
| check: `FAIL  torch ... CUDA: False` | the torch build does not match the driver: step 2 |
| check: `GPU n ...: in use by another job` | another job holds that GPU: leave it out of `data_args.gpus` (step 3). Ask before stopping anything that is not yours |
| `Killed`, `Bus error` or a dead worker in dedup or langid | memory: close other programs, or set `data_args.num_workers: 6` and `filter_args.langid.num_workers: 3`, then resume. If dedup itself runs out, leave OpenSubtitles out (see above) |
| `CUDA out of memory` in score | lower `filter_args.scoring.labse_batch_size` (512 -> 256), then resume |
| check: `FAIL  Bicleaner command found` | the env of step 2b is missing on this machine, or `bicleaner_cmd` names another path |
| check: `FAIL  Bicleaner ...`, or score stops with `CalledProcessError` | run the test command of step 2b by hand to see Bicleaner's own error. Out of GPU memory: lower `--batch_size` in `bicleaner_args` (128 -> 64) |
| `[raw] FAILED <corpus>` and the run stops after download | a network error survived 3 tries: run the same command again |
| a Python traceback | send me the traceback with the 20 lines above it |
