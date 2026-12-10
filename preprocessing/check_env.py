"""Pre-flight check for a full run (preprocessing/run_all.py) on a new machine, space in particular.

    python preprocessing/check_env.py                  # everything, about a minute
    python preprocessing/check_env.py --quick          # skip loading the models

It resolves the config exactly as the pipeline will, then checks, printing one `ok` / `FAIL` / `note` line each:
paths and free disk, CPUs and memory, the GPUs (and other jobs on them), the Python packages, the models
(GlotLID and LaBSE are loaded and run on one sentence pair, offline), and the web services the run needs
(the OPUS API and archive store, NTREX on GitHub, the FLORES-200 archive). A web filter answers a blocked
request with an HTML page instead of an error, so every download is checked for what it returns.

Exit code 0: the run can start. 1: something is marked FAIL.
"""
import sys
import os
from os.path import dirname
sys.path.insert(0, dirname(dirname(os.path.abspath(__file__))))

import argparse
import importlib
import shlex
import shutil
import subprocess
from typing import List, Optional

from config.parser import Parser
from nmt_utils.environment import available_cpus, available_memory_gb, set_environment, visible_gpus, worker_count
from preprocessing import paths

API = 'https://opus.nlpl.eu/opusapi'
NTREX = 'https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/main/NTREX-128/newstest2019-src.eng.txt'
FLORES200 = 'https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz'
# module name -> distribution name, for the version
PACKAGES = {'numpy': 'numpy', 'pandas': 'pandas', 'pyarrow': 'pyarrow', 'xxhash': 'xxhash', 'requests': 'requests',
            'yaml': 'pyyaml', 'tqdm': 'tqdm', 'tabulate': 'tabulate', 'fasttext': 'fasttext-wheel', 'torch': 'torch',
            'transformers': 'transformers', 'sentence_transformers': 'sentence-transformers',
            'huggingface_hub': 'huggingface-hub'}

## Measured on the local runs: about 100-160 bytes per pair in each stage, and 8 stages are kept on disk.
BYTES_PER_PAIR_ALL_STAGES = 1100
DEDUP_BYTES_PER_PAIR = 73  # 65 measured, plus 8 for the template hashes (dedup.max_per_template)
GPU_BUSY_GB = 10


class Checks:
    def __init__(self):
        self.failed: List[str] = []

    def report(self, ok: bool, message: str):
        print(f'{"ok  " if ok else "FAIL"}  {message}', flush=True)
        if not ok:
            self.failed.append(message)

    @staticmethod
    def note(message: str):
        print(f'note  {message}', flush=True)


def first_bytes(url: str, n: int = 512):
    """(status, content type, the first n bytes) of a GET, without downloading the whole file."""
    import requests
    with requests.get(url, headers={'Range': f'bytes=0-{n - 1}'}, stream=True, timeout=60) as response:
        return response.status_code, response.headers.get('Content-Type', ''), next(response.iter_content(n), b'')


def looks_like_html(head: bytes) -> bool:
    start = head.lstrip()[:200].lower()
    return start.startswith(b'<!doctype html') or start.startswith(b'<html') or b'<head' in start


def folder_size(path: str) -> int:
    total = 0
    for folder, _, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(folder, name)).st_size
            except OSError:
                pass
    return total


def check_paths(conf, c: Checks):
    print(f'config: {conf.config_path}')
    print(f'  dataset_path={conf.dataset_path}  hf_cache={conf.hf_cache}  tmpdir={conf.tmpdir}')
    root = paths.root(conf)
    for folder in (root, conf.tmpdir):
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError:
            pass
        c.report(os.access(folder, os.W_OK), f'writable: {folder}')
    hub = os.path.join(conf.hf_cache, 'hub')
    if os.path.isdir(hub):
        c.report(True, f'HF cache has a hub/ folder: {hub}')
    elif os.environ.get('HF_HUB_OFFLINE', '0').lower() in ('1', 'true', 'yes'):
        c.report(False, f'HF cache has a hub/ folder: {hub} (HF_HUB_OFFLINE is set, so the models must be there)')
    else:
        c.note(f'HF cache {hub} is empty: GlotLID and LaBSE will be downloaded there (2.7 GB)')


def check_disk(conf, c: Checks, listed_pairs: Optional[int], zip_bytes: Optional[int]):
    root = paths.root(conf)
    if not os.path.isdir(root):
        return
    free = shutil.disk_usage(root).free
    used = folder_size(root)
    if listed_pairs is None:
        c.note(f'disk: {free / 1e9:,.0f} GB free, {used / 1e9:,.1f} GB already used by {root} (no OPUS listing to '
               f'estimate the need)')
        return
    need = listed_pairs * BYTES_PER_PAIR_ALL_STAGES + (zip_bytes or 0)
    c.report(free + used >= need,
             f'disk: {free / 1e9:,.0f} GB free + {used / 1e9:,.1f} GB already used here; a full run needs about '
             f'{need / 1e9:,.0f} GB ({listed_pairs / 1e6:,.0f}M pairs in 8 stages + {(zip_bytes or 0) / 1e9:,.0f} GB '
             f'of archives)')


def check_machine(conf, c: Checks, listed_pairs: Optional[int]):
    cpus, memory = available_cpus(), available_memory_gb()
    from preprocessing.shards import GB_PER_WORKER
    print(f'machine: {cpus} CPUs and {memory:,.0f} GB memory available to this process')
    print(f'  workers: {worker_count(conf.num_workers, GB_PER_WORKER)} per-shard processes (data_args.num_workers='
          f'{conf.num_workers}), {worker_count(conf.filter_args.langid.num_workers, 3.0)} for language ID')
    if listed_pairs:
        peak = listed_pairs * DEDUP_BYTES_PER_PAIR / 1024 ** 3
        c.report(memory >= peak * 1.3, f'memory for dedup: about {peak:,.0f} GB at its peak, {memory:,.0f} GB available')


def check_gpus(conf, c: Checks, quick: bool) -> List[str]:
    """Returns the devices the score step will use ([] if none)."""
    from nmt_utils.environment import gpu_devices
    devices = visible_gpus()
    c.report(bool(devices), f'GPUs visible: {devices or "none"} (the score step needs at least one)')
    if not devices:
        return []
    if conf.gpus is not None and not all(i < len(devices) for i in conf.gpus):
        c.report(False, f'data_args.gpus {conf.gpus} are visible (only {len(devices)} are)')
        return []
    used = gpu_devices(conf)  # the devices the score step will take: data_args.gpus, or every visible one
    print(f'  the score step uses GPUs {used} (data_args.gpus={conf.gpus})')
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=60).stdout
        for line in out.strip().splitlines():
            index, name, mib_used, mib_total = [x.strip() for x in line.split(',')]
            message = f'GPU {index} {name}: {float(mib_used) / 1024:,.1f} of {float(mib_total) / 1024:,.0f} GB in use'
            if index not in used:
                c.note(message + ' (not used by this run)')
            elif float(mib_used) < GPU_BUSY_GB * 1024:
                c.report(True, message)
            else:
                c.report(False, message + ' by another job: see `nvidia-smi`; ask before stopping anything, or '
                                          'leave this GPU out with data_args.gpus')
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        c.note(f'nvidia-smi query failed: {error}')
    return used


def check_packages(c: Checks):
    from importlib import metadata
    for name, distribution in PACKAGES.items():
        try:
            module = importlib.import_module(name)
            try:
                version = metadata.version(distribution)
            except metadata.PackageNotFoundError:
                version = getattr(module, '__version__', '')
            c.report(True, f'import {name} {version}')
        except Exception as error:  # noqa: BLE001 - any import failure is what we want to see
            c.report(False, f'import {name}: {type(error).__name__}: {error}')
    try:
        import torch
        ok = torch.cuda.is_available()
        c.report(ok, f'torch {torch.__version__} sees CUDA {torch.version.cuda}: {ok}, '
                     f'{torch.cuda.device_count()} device(s)')
        if ok:
            capability = 'sm_%d%d' % torch.cuda.get_device_capability(0)
            x = torch.ones(256, 256, device='cuda', dtype=torch.float16)
            c.report(float((x @ x)[0, 0]) == 256.0,
                     f'a half-precision matmul runs on {torch.cuda.get_device_name(0)} ({capability}; torch was '
                     f'built for {" ".join(torch.cuda.get_arch_list())})')
    except Exception as error:  # noqa: BLE001
        c.report(False, f'torch on the GPU: {type(error).__name__}: {error}')


def check_models(conf, c: Checks):
    print(f'models: HF_HUB_OFFLINE={os.environ.get("HF_HUB_OFFLINE", "unset")}, HF_HOME={os.environ.get("HF_HOME")}')
    lid_args = conf.filter_args.langid
    try:
        from preprocessing import lid
        model = lid.load_model(lid.model_path(lid_args.model))
        labels, probs = model.predict(['Η Επιτροπή εγκρίνει την πρόταση για τον προϋπολογισμό.',
                                       'The Commission approves the proposal for the budget.'], k=1)
        _, _, el_labels, en_labels = lid.MODELS[lid_args.model]
        got = [labels[0][0].replace('__label__', ''), labels[1][0].replace('__label__', '')]
        c.report(got[0] in el_labels and got[1] in en_labels,
                 f'language ID model {lid_args.model} loads and labels a Greek and an English sentence: {got}')
    except Exception as error:  # noqa: BLE001
        c.report(False, f'language ID model {lid_args.model}: {type(error).__name__}: {error}. It must be in '
                        f'{conf.hf_cache}/hub (copy models--cis-lmu--glotlid there; see SPACE.md)')

    s = conf.filter_args.scoring
    try:
        import numpy as np
        from preprocessing.scoring import labse
        scores = labse(['The Commission approves the proposal for the budget.', 'The cat sleeps on the sofa.'],
                       ['Η Επιτροπή εγκρίνει την πρόταση για τον προϋπολογισμό.',
                        'Η Επιτροπή εγκρίνει την πρόταση για τον προϋπολογισμό.'], s.labse_model, 8, s.labse_fp16)
        c.report(bool(np.isfinite(scores).all() and scores[0] > 0.8 and scores[1] < 0.5),
                 f'LaBSE {s.labse_model} runs on the GPU: translation {scores[0]:.2f}, unrelated pair {scores[1]:.2f}')
    except Exception as error:  # noqa: BLE001
        missing = 'memory' not in str(error).lower()
        c.report(False, f'LaBSE {s.labse_model}: {type(error).__name__}: {error}' + (
            f'. It must be in {conf.hf_cache}/hub (copy models--sentence-transformers--LaBSE there; see SPACE.md)'
            if missing else ''))

    if s.bicleaner_cmd:
        program = shlex.split(s.bicleaner_cmd)[0]
        found = shutil.which(program) is not None
        c.report(found, f'Bicleaner command found: {program}' + ('' if found else ' (install it: see LOCAL.md)'))
        if found:
            saved = os.environ.get('CUDA_VISIBLE_DEVICES')
            try:
                from nmt_utils.environment import gpu_devices
                from preprocessing.scoring import bicleaner
                # As in the score step: one GPU of data_args.gpus, so TensorFlow leaves the others alone.
                os.environ['CUDA_VISIBLE_DEVICES'] = (gpu_devices(conf) or [''])[0]
                scores = bicleaner(['The Commission approves the proposal for the budget.', 'The cat sleeps on the sofa.'],
                                   ['Η Επιτροπή εγκρίνει την πρόταση για τον προϋπολογισμό.',
                                    'Η Επιτροπή εγκρίνει την πρόταση για τον προϋπολογισμό.'], s)
                c.report(bool(scores[0] > 0.5 and scores[1] < 0.5),
                         f'Bicleaner {s.bicleaner_model} scores: translation {scores[0]:.2f}, unrelated pair {scores[1]:.2f}')
            except Exception as error:  # noqa: BLE001
                c.report(False, f'Bicleaner {s.bicleaner_model}: {type(error).__name__}: {error}. Run the command by '
                                f'hand to see its output (LOCAL.md)')
            finally:
                if saved is None:
                    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
                else:
                    os.environ['CUDA_VISIBLE_DEVICES'] = saved
    else:
        c.note('Bicleaner is off (scoring.bicleaner_cmd: null): the quality step cuts on LaBSE alone')


def check_network(conf, c: Checks, corpora: List[str]):
    """Returns (pairs listed by OPUS for the selected corpora, their archive bytes), or (None, None).

    The downloads need the archive store; the API only gives their URLs, which constructors/opus.py can also
    take from config/opus_listing.json. So a blocked API is a note, a blocked archive store a FAIL."""
    from constructors.opus import api_entries, saved_listing, offline_entry, archive_urls, LISTING
    source, target = conf.pair.split('-')
    live = {}
    try:
        for entry in api_entries({'source': source, 'target': target, 'preprocessing': 'moses',
                                  'version': 'latest'}):
            live.setdefault(entry['corpus'], entry)
        c.report(True, f'OPUS API answers: {len(live)} {conf.pair} corpora listed')
        missing = [n for n in corpora if n not in live]
        newer = [n for n in corpora if n in live and live[n]['version'] != conf.registry[n].version]
        if missing or newer:
            c.note(f'registry vs OPUS: not listed {missing}, newer version on OPUS {newer} '
                   f'(python constructors/opus.py --audit)')
    except Exception as error:  # noqa: BLE001
        live = saved_listing(conf.pair)
        c.note(f'OPUS API {API}: {type(error).__name__}: {error}')
        c.note(f'downloads will take their URLs from {LISTING} ({len(live)} corpora) or the URL pattern')

    listed = zip_bytes = None
    if live:
        listed = sum(int(live[n]['alignment_pairs'] or 0) for n in corpora if n in live)
        zip_bytes = sum(int(float(live[n].get('size') or 0) * 1024) for n in corpora if n in live)
        print(f'  selected: {len(corpora)} corpora, {listed:,} pairs, {zip_bytes / 1e9:,.1f} GB of archives')

    sample = 'Books' if 'Books' in conf.registry else corpora[0]
    url = (live[sample]['url'] if sample in live and live[sample]['version'] == conf.registry[sample].version
           else offline_entry(conf, sample)['url'])
    results = []  # (works, message) per host name of the archive store; downloads use the first that works
    for candidate in archive_urls(url):
        try:
            status, kind, head = first_bytes(candidate)
            results.append((status in (200, 206) and head[:2] == b'PK',
                            f'{candidate} -> HTTP {status}, {kind or "?"}'
                            + (', an HTML page (blocked by the web filter?)' if looks_like_html(head) else '')
                            + ('' if head[:2] == b'PK' else f', starts with {head[:80]!r}')))
        except Exception as error:  # noqa: BLE001
            results.append((False, f'{candidate}: {type(error).__name__}: {error}'))
    works = [m for ok, m in results if ok]
    c.report(bool(works), 'OPUS archive store returns zip files: '
             + (works[0] if works else '; '.join(m for _, m in results)))
    for ok, message in results:
        if works and not ok:
            c.note(f'archive host refused, the downloads will skip it: {message}')

    have_ntrex = os.path.exists(paths.eval_file(conf, 'ntrex'))
    try:
        status, kind, head = first_bytes(NTREX)
        ok = status in (200, 206) and not looks_like_html(head)
        (c.note if have_ntrex and not ok else c.report)(*(
            (f'NTREX on GitHub unreachable (HTTP {status}), but eval/ntrex.jsonl is already there',)
            if have_ntrex and not ok else (ok, f'NTREX on GitHub: HTTP {status}, {kind or "?"}')))
    except Exception as error:  # noqa: BLE001
        (c.note if have_ntrex else lambda m: c.report(False, m))(f'NTREX on GitHub: {type(error).__name__}: {error}')

    have_flores = all(os.path.exists(paths.eval_file(conf, f'flores_{s}')) for s in ('dev', 'devtest'))
    try:
        status, kind, head = first_bytes(FLORES200, 2)
        ok = status in (200, 206) and head[:2] == b'\x1f\x8b'
        message = f'FLORES-200 archive: HTTP {status}, {kind or "?"}'
        if have_flores:
            c.note(message + ' (eval/flores_*.jsonl already there)')
        else:
            c.report(ok, message + ('' if ok else '. Download it elsewhere and pass --flores_tarball (SPACE.md)'))
    except Exception as error:  # noqa: BLE001
        if have_flores:
            c.note(f'FLORES-200 archive unreachable, but eval/flores_*.jsonl is already there')
        else:
            c.report(False, f'FLORES-200 archive: {type(error).__name__}: {error}')
    return listed, zip_bytes


def check_progress(conf, corpora: List[str]):
    from preprocessing.shards import read_stats
    for stage in ['raw'] + paths.STAGES[1:]:
        done = [c for c in corpora if read_stats(paths.stage_dir(conf, stage, c))]
        if done:
            print(f'progress: {stage}: {len(done)} of {len(corpora)} corpora have output')
    for name in list(conf.eval_sets) + paths.heldout_names(conf):
        if os.path.exists(paths.eval_file(conf, name)):
            print(f'progress: eval/{name}.jsonl present')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--exp', type=int, default=0)
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--corpora', nargs='+', default=None, help='default: corpora of main_args.tiers')
    parser.add_argument('--quick', action='store_true', help='do not load the models')
    args = parser.parse_args(argv)

    conf = set_environment(Parser().get_args(args.exp, args.config))
    corpora = conf.get_corpora(args.corpora)
    c = Checks()

    check_paths(conf, c)
    listed, zip_bytes = check_network(conf, c, corpora)
    check_disk(conf, c, listed, zip_bytes)
    check_machine(conf, c, listed)
    used = check_gpus(conf, c, args.quick)
    if used:
        # Test torch and LaBSE on a GPU the run will use, as each score worker does: never on a busy GPU 0.
        os.environ['CUDA_VISIBLE_DEVICES'] = used[0]
        print(f'  GPU tests below run on GPU {used[0]}')
    check_packages(c)
    if not args.quick:
        check_models(conf, c)
    check_progress(conf, corpora)

    print()
    print('all checks passed' if not c.failed else f'{len(c.failed)} check(s) failed:\n  ' + '\n  '.join(c.failed))
    return 1 if c.failed else 0


if __name__ == '__main__':
    sys.exit(main())
