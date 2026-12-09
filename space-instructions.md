# Running a project on "space" (B300 notebooks): brief for an agent

This is a hand-over brief for an agent that has to get another project running on the space GPU notebooks.
It records what was learned while running `hung-asr-aws` there in December 2026. Items marked
**(verify)** were not observed directly and must be checked on the machine before relying on them.

## 1. How you work with this machine

- **You have no direct access to space.** Code is written locally (PyCharm), pushed to GitHub, and pulled
  on space. The user pastes commands into a notebook terminal and pastes the output back.
- **Give every command on one line.** Long pasted lines get split by the terminal, so avoid `\`
  continuations and multi-line heredocs. Chain with `&&` or `;` instead.
- **Use full paths or the variables below** in commands; the user's shell may be a fresh one.
- **Never assume a fix has reached space.** After a code change the user must commit, push and
  `git pull` there. If an error repeats with the same line numbers, the old code is still running.
- **Make pre-flight checks cheap and explicit.** A script that resolves all paths and prints `ok`/`FAIL`
  per item (as `whisper_ft/check_data.py` does) saves several round trips.
- **Ask for the part of a log that holds the cause.** `torchrun` prints a long wrapper traceback at the
  end; the real error is earlier. `grep -n -m5 -A25 "Traceback\|Error:" <log>` usually finds it.

## 2. The machine

| Item | Value |
| --- | --- |
| Type | container notebooks, shell runs as `root`; hostnames like `run105978-hu-asr-large-3` |
| GPUs | 2 × NVIDIA B300 per notebook, about 275 GB memory each |
| Driver / CUDA | NVIDIA driver 580.126.16, CUDA 13.0 |
| Persistent storage | `/data` (shared by all notebooks, survives restarts) |
| Everything else | lost when a notebook restarts, including `~/.bashrc` and anything under `~` **(verify per case)** |

The GPUs of a notebook may already be in use. In this project both were filled by vLLM servers left over
from another job (`VLLM::EngineCore`, 190–245 GB each), and training failed with an out-of-memory error at
start-up. Always check first, and ask the user before stopping anything:

```bash
nvidia-smi; pgrep -af "vllm|torchrun|python"
```

## 3. The user's paths

`B=/data/sdp-asr-segr/common/csiargka` is the user's root on the shared disk. Keep everything there.

| What | Where |
| --- | --- |
| git checkouts | `$B/projects/<repo>` (e.g. `$B/projects/hung-asr-aws`) |
| Python venvs | `$B/venvs/<name>` (the one in use: `$B/venvs/hung-asr-aws`) |
| Hugging Face cache (model weights) | `$B/hf`, also reachable as `$B/cache/huggingface` (symlink) |
| datasets | `$B/cache/datasets/<language>/<dataset>/{data,manifests}` |
| data-quality blacklists | `$B/cache/datasets/<language>/bad_folder/<dataset>/<split>/` |
| checkpoints | `$B/cache/checkpoints/...` |
| logs of background jobs | `$B/logs/` |
| env files | `$B/asr-judge.env` (base), `$B/hung-asr.env` (project) |

Hungarian data present on space (copied in November 2026): `common_voice`, `fleurs`, `speech_massive`,
`voxpopuli`, `yodas`, `dataocean_asr_657`, `dataocean_asr_659`, `datatang_asr_1`, `datatang_asr_2`.
Whether data for another language or project is there is unknown **(verify)**.

**Paths inside data files point at the old machine.** Manifests and blacklists were written on an older
Kubeflow box and hold absolute paths under `/home/jovyan/asr-shared/csiargka/...`. That prefix corresponds
to `$B` on space. Do not rewrite those files (blacklists match paths as exact strings, test manifests are
checksummed). Translate the prefix when a path is opened; `hung-asr-aws` does this with an env var:

```bash
export ASR_PATH_MAP=/home/jovyan/asr-shared/csiargka=/data/sdp-asr-segr/common/csiargka
```

## 4. Environment files

A project gets one env file on `/data` that is sourced in every new shell. It starts by sourcing the base
file, which sets the certificates, the proxy, `HF_HUB_OFFLINE` and the `uv` directories. The exact
contents of `asr-judge.env` were not seen; read it before changing anything it sets **(verify)**.

Pattern (from `$B/hung-asr.env`):

```bash
source /data/sdp-asr-segr/common/csiargka/asr-judge.env
export B=/data/sdp-asr-segr/common/csiargka
export HREPO=$B/projects/<repo> V=$B/venvs/<name>
export PATH=$V/bin:$PATH
export WANDB_MODE=offline
```

In every new notebook, and after every restart:

```bash
source /data/sdp-asr-segr/common/csiargka/<project>.env && echo "source /data/sdp-asr-segr/common/csiargka/<project>.env" >> ~/.bashrc
```

Shell variables set by hand (for example an argument string like `A="--exp 1 ..."`) are lost in a new
terminal. Put anything a later command depends on into the env file.

## 5. Network restrictions

Outbound traffic goes through a proxy (`HTTPS_PROXY` and friends, set by the base env file) with a web
filter (WebKeeper). A blocked request does not time out: it returns HTTP 403 with an HTML "site not
accessible" page (in Korean). Libraries then report a confusing error: W&B prints the HTML,
`huggingface_hub` shows only `403 Forbidden: None` and suggests checking the token. The page names the
reason: the notebook's IP (e.g. 10.30.65.229) is an "unregistered IP" (`미등록 아이피`) under a
"block-all policy" (`전체차단 정책`), and each site has a category (W&B: IT, Hugging Face: generative AI).
Registering the notebook's IP or allowing a site is up to the network admins.

To see who answered a failing request:

```bash
curl -sS -m 20 -o /tmp/probe.txt -w "HTTP %{http_code}\n" <url>; head -c 600 /tmp/probe.txt
```

| Service | Status |
| --- | --- |
| Weights & Biases API | **blocked.** `wandb.init` fails. Use `WANDB_MODE=offline` (or `disabled`); `wandb sync` must be run from a machine that can reach W&B |
| Hugging Face Hub | **blocked** (confirmed with curl, Dec 2026); the base env file sets `HF_HUB_OFFLINE=1`. Every model must already be in `$B/hf`; `openai/whisper-large-v3` is there. To add one: download it on a machine with internet into a scratch `HF_HOME` (`snapshot_download`), copy the whole `hub/models--<org>--<name>/` folder (`blobs/`, `refs/`, `snapshots/`; keep the symlinks, e.g. `rsync -a` or `tar`) into `$B/hf/hub/`, then load it on space with `HF_HUB_OFFLINE=1` |
| GitHub | `git clone` / `git pull` over HTTPS work, using a token procedure the user already has for `asr-judge-aws` |
| PyPI | `uv pip install` worked for this project's requirements; whether it reaches PyPI directly or a mirror was not checked **(verify)** |

Design code so that a blocked optional service cannot kill a long job (for example fall back to offline
logging instead of raising).

## 6. Python environment

- Use `uv` with a managed Python; conda is not what was used on space.
- Python 3.12.12, `torch==2.14.0` (the CUDA 13 build that supports the B300s). That torch build is in the
  shared `uv` cache, so installing it does not download it again.
- The Hungarian project's pinned list is `whisper_ft/requirements-space.txt` (transformers 4.53.3,
  datasets 3.6.0, accelerate 1.12.0, peft 0.18.0, numpy 2.3.5). It ran training and evaluation without
  library errors.

```bash
uv venv --python 3.12.12 --python-preference only-managed $V
```
```bash
uv pip install --python $V/bin/python -r $HREPO/<requirements file>
```

Local development uses a different stack (conda env `nemo2`, Python 3.10, torch 2.9.1), so code must run
on both. Keep tests CPU-only so they can be run in both places.

## 7. Running jobs

- Launch long jobs in the background with a log on `/data`, then follow the log:

```bash
cd $HREPO && nohup torchrun --standalone --nproc_per_node=2 <script> <args> > $B/logs/<name>.log 2>&1 &
```
```bash
tail -f $B/logs/<name>.log
```

- `--nproc_per_node=2`: one process per GPU. If a recipe was tuned on 4 GPUs, rescale batch size or
  gradient accumulation so the effective batch stays the same.
- `torchrun` sets `OMP_NUM_THREADS=1` per process; CPU-side preprocessing is slow unless it runs in
  dataloader workers.
- Write checkpoints and outputs under `$B`, with a run name that does not depend on the notebook's
  hostname, so a job can be resumed from any notebook.
- Stop a job with `pkill -f <script name>`; confirm with `pgrep -af <script name>` and `nvidia-smi`.
- With 275 GB per GPU, memory is rarely the limit; a larger per-device batch is usually the faster choice.
- `/dev/shm` size was not checked. If dataloader workers die with `Bus error`, look at `df -h /dev/shm`
  and reduce the number of workers **(verify)**.

## 8. Checklist for a new project

1. Confirm what the project needs that is not on space yet: data, model weights, configs that are not
   in git, earlier results. Ask the user where each lives and how it can be copied.
2. Clone the repo into `$B/projects/`, create `$B/<project>.env` and a venv in `$B/venvs/`.
3. Make sure every model the code loads is already in `$B/hf`, and that the code's cache setting points
   there. Space cannot download from the Hub: list the missing models early and copy them in (§5).
4. Handle old-machine paths with a prefix map rather than editing data files.
5. Set `WANDB_MODE=offline` and check that no other online service is required at start-up.
6. Run a pre-flight check, then a short smoke run (a few steps, one evaluation, one checkpoint) before
   the full job.
7. Check `nvidia-smi` for other processes before launching.
