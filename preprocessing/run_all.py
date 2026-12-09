"""One command for the whole data run: check the machine, download every OPUS corpus, build the eval sets,
filter, and pack the results for download. Written for the space notebooks (SPACE.md), runs anywhere.

    python preprocessing/run_all.py                      # the full run with config/my_config.yaml
    python preprocessing/run_all.py --smoke              # 4 small corpora into {dataset_path}-smoke, ~10 minutes
    python preprocessing/run_all.py --from pipeline      # skip the check, the downloads and the eval sets
    python preprocessing/run_all.py --from pipeline --steps quality sets report     # only these steps, then export
    python preprocessing/run_all.py --export_stages quality score                   # also pack every scored pair

Phases, in order: check (preprocessing/check_env.py), download (constructors/opus.py), eval (NTREX and
FLORES-200, built once), pipeline (preprocessing/pipeline.py), export (preprocessing/export.py). Each runs as
its own process. Its output goes to the console and to {dataset_path}/{pair}/reports/logs/run-{time}/run.log,
next to a copy of the config, the git commit and package versions (provenance.txt) and status.json (which
phase is running, and how each one ended). reports/logs/LATEST names the newest run folder.

Every phase resumes, so after a crash or a notebook restart the same command continues where it stopped. A
phase that fails stops the run: no point filtering with corpora missing, because dedup is global.
Stopping this script (Ctrl-C, or `pkill -f preprocessing/run_all.py`) also stops the phase it is running.
"""
import sys
import os
from os.path import dirname
REPO = dirname(dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import argparse
import json
import platform
import shutil
import signal
import subprocess
import time
from importlib import metadata
from typing import Dict, List, Optional

import yaml

from config.parser import Parser
from nmt_utils.environment import available_cpus, available_memory_gb
from preprocessing import paths

PHASES = ['check', 'download', 'eval', 'pipeline', 'export']
SMOKE_CORPORA = ['TED2020', 'Wikipedia', 'Books', 'ELRC-403-Rights_Arrested']
PACKAGES = ['numpy', 'pandas', 'pyarrow', 'xxhash', 'fasttext-wheel', 'torch', 'transformers',
            'sentence-transformers', 'huggingface-hub', 'requests', 'tqdm']

_child: Optional[subprocess.Popen] = None


def stop_child(signum, frame):
    """Stop the running phase with all its worker processes, then exit."""
    if _child and _child.poll() is None:
        try:
            os.killpg(_child.pid, signal.SIGTERM)
            _child.wait(timeout=60)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(_child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    print(f'\nrun_all: stopped by signal {signum}', flush=True)
    sys.exit(128 + signum)


class Run:
    def __init__(self, conf, config_path: str, corpora: Optional[List[str]], smoke: bool):
        self.conf, self.config_path, self.corpora, self.smoke = conf, config_path, corpora, smoke
        stamp = time.strftime('%Y%m%d-%H%M%S')
        self.folder = os.path.join(paths.report_dir(conf), 'logs', f'run-{stamp}' + ('-smoke' if smoke else ''))
        os.makedirs(self.folder, exist_ok=True)
        self.log = open(os.path.join(self.folder, 'run.log'), 'ab')
        self.status: Dict = {'started': time.strftime('%Y-%m-%d %H:%M:%S %Z'), 'host': platform.node(),
                             'command': ' '.join(sys.argv), 'config': config_path, 'smoke': smoke,
                             'log': os.path.join(self.folder, 'run.log'), 'phases': {}}
        with open(os.path.join(dirname(self.folder), 'LATEST'), 'w') as f:
            f.write(self.folder + '\n')

    def say(self, text: str):
        data = (text + '\n').encode('utf-8')
        sys.stdout.buffer.write(data)
        sys.stdout.flush()
        self.log.write(data)
        self.log.flush()

    def save_status(self):
        tmp = os.path.join(self.folder, 'status.json.tmp')
        with open(tmp, 'w') as f:
            json.dump(self.status, f, indent=2)
        os.replace(tmp, os.path.join(self.folder, 'status.json'))

    def provenance(self):
        shutil.copy(self.config_path, os.path.join(self.folder, 'config.yaml'))
        shutil.copy(os.path.join(REPO, 'config', 'corpora.yaml'), os.path.join(self.folder, 'corpora.yaml'))

        def run(cmd: List[str]) -> str:
            try:
                return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO, timeout=60).stdout.strip()
            except (OSError, subprocess.SubprocessError) as error:
                return f'({error})'

        versions = []
        for name in PACKAGES:
            try:
                versions.append(f'{name}=={metadata.version(name)}')
            except metadata.PackageNotFoundError:
                versions.append(f'{name}: not installed')
        lines = [f'command: {self.status["command"]}', f'host: {self.status["host"]}',
                 f'started: {self.status["started"]}', f'python: {sys.version.split()[0]} ({sys.executable})',
                 f'cpus: {available_cpus()}, memory available: {available_memory_gb():.0f} GB',
                 f'HF_HUB_OFFLINE={os.environ.get("HF_HUB_OFFLINE", "unset")}', '',
                 'git: ' + run(['git', 'log', '-1', '--format=%H %cd %s']),
                 'uncommitted changes:', run(['git', 'status', '--short']) or '(none)', '',
                 'packages:'] + versions + ['', run(['nvidia-smi'])]
        with open(os.path.join(self.folder, 'provenance.txt'), 'w') as f:
            f.write('\n'.join(lines) + '\n')

    def phase(self, name: str, cmd: List[str]) -> int:
        """Run one phase as a child process, copying its output to the console and run.log."""
        global _child
        entry = {'status': 'running', 'start': time.strftime('%Y-%m-%d %H:%M:%S'), 'command': ' '.join(cmd)}
        self.status['phases'][name] = entry
        self.save_status()
        self.say(f'\n########## {name}: {" ".join(cmd)}  [{entry["start"]}]')
        start = time.time()

        env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'TQDM_MININTERVAL': os.environ.get('TQDM_MININTERVAL', '60')}
        _child = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  start_new_session=True)  # own process group, so a stop reaches its workers
        while True:
            chunk = os.read(_child.stdout.fileno(), 1 << 16)
            if not chunk:
                break
            chunk = chunk.replace(b'\r\n', b'\n').replace(b'\r', b'\n')  # progress bars: a line per update
            sys.stdout.buffer.write(chunk)
            sys.stdout.flush()
            self.log.write(chunk)
            self.log.flush()
        code = _child.wait()
        _child = None

        minutes = (time.time() - start) / 60
        entry.update({'status': 'ok' if code == 0 else 'failed', 'exit_code': code, 'minutes': round(minutes, 1),
                      'end': time.strftime('%Y-%m-%d %H:%M:%S')})
        self.save_status()
        self.say(f'########## {name}: {"ok" if code == 0 else f"FAILED (exit code {code})"} in {minutes:.1f} min')
        return code


def smoke_config(conf, config_path: str, folder: str) -> str:
    """The main config with dataset_path -> {dataset_path}-smoke and a small held-out set from TED2020."""
    with open(config_path) as f:
        values = yaml.safe_load(f)
    values['data_args']['dataset_path'] = conf.dataset_path.rstrip('/') + '-smoke'
    values['main_args']['tiers'] = ['A', 'A-', 'B', "B'"]
    values['filter_args']['holdout'] = {'corpora': ['TED2020'], 'size': 500, 'block_size': 50}
    path = os.path.join(folder, 'smoke_config.yaml')
    with open(path, 'w') as f:
        yaml.safe_dump(values, f, sort_keys=False, allow_unicode=True)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--exp', type=int, default=0)
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--smoke', action='store_true', help=f'only {SMOKE_CORPORA}, into {{dataset_path}}-smoke')
    parser.add_argument('--corpora', nargs='+', default=None, help='default: corpora of main_args.tiers')
    parser.add_argument('--from', dest='start', choices=PHASES, default='check', help='first phase to run')
    parser.add_argument('--until', choices=PHASES, default='export', help='last phase to run')
    parser.add_argument('--steps', nargs='+', default=['all'], help='pipeline steps (default: all)')
    parser.add_argument('--export_stages', nargs='+', default=['quality'], help='stages packed one tar per corpus')
    parser.add_argument('--download_workers', type=int, default=4, help='corpora downloaded in parallel')
    parser.add_argument('--flores_source', choices=['flores200', 'flores_plus'], default='flores200',
                        help='flores200: public archive, no login (default); flores_plus: gated Hub dataset')
    parser.add_argument('--flores_tarball', type=str, default=None, help='a local flores200_dataset.tar.gz')
    parser.add_argument('--ignore_check', action='store_true', help='go on when the check reports FAIL')
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, stop_child)
    signal.signal(signal.SIGINT, stop_child)

    conf = Parser().get_args(args.exp, args.config)
    config_path = os.path.abspath(conf.config_path)
    corpora = args.corpora
    if args.smoke:
        staging = os.path.join(conf.tmpdir, 'smoke')
        os.makedirs(staging, exist_ok=True)
        config_path = smoke_config(conf, config_path, staging)
        conf = Parser().get_args(config_path=config_path)
        corpora = corpora or SMOKE_CORPORA
    if corpora:
        conf.get_corpora(corpora)  # fails early on a name that is not in config/corpora.yaml

    run = Run(conf, config_path, corpora, args.smoke)
    if args.smoke:
        shutil.copy(config_path, os.path.join(run.folder, 'smoke_config.yaml'))
    run.provenance()
    selected = conf.get_corpora(corpora)
    run.say(f'run_all: {len(selected)} corpora, config {config_path}\n'
            f'run_all: data in {paths.root(conf)}\nrun_all: log and status in {run.folder}')

    python, base = sys.executable, ['--config', config_path]
    pick = ['--corpora'] + corpora if corpora else []
    phases = PHASES[PHASES.index(args.start):PHASES.index(args.until) + 1]
    code = 0
    for name in phases:
        if name == 'check':
            code = run.phase(name, [python, 'preprocessing/check_env.py'] + base + pick)
            if code and args.ignore_check:
                run.say('run_all: the check failed; going on because of --ignore_check')
                code = 0
        elif name == 'download':
            code = run.phase(name, [python, 'constructors/opus.py'] + base + pick
                             + ['--workers', str(args.download_workers)])
        elif name == 'eval':
            if not os.path.exists(paths.eval_file(conf, 'ntrex')):
                code = run.phase('eval ntrex', [python, 'constructors/ntrex.py'] + base)
            if not code and not all(os.path.exists(paths.eval_file(conf, f'flores_{s}')) for s in ('dev', 'devtest')):
                code = run.phase('eval flores', [python, 'constructors/flores.py'] + base
                                 + ['--source', args.flores_source]
                                 + (['--tarball', args.flores_tarball] if args.flores_tarball else []))
            if not code:
                run.say('########## eval: NTREX and FLORES files are in place')
        elif name == 'pipeline':
            code = run.phase(name, [python, 'preprocessing/pipeline.py'] + base + pick + ['--steps'] + args.steps)
        elif name == 'export':
            code = run.phase(name, [python, 'preprocessing/export.py'] + base + pick
                             + ['--stages'] + args.export_stages)
        if code:
            run.say(f'run_all: stopped at {name}. Fix the cause (see above), then run the same command again: '
                    f'finished work is kept.')
            break

    run.status['finished'] = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    run.status['result'] = 'ok' if not code else 'failed'
    run.save_status()
    run.say(f'\nrun_all: {"done" if not code else "FAILED"}. Phases: '
            + ', '.join(f'{n} {p["status"]} ({p.get("minutes", "?")} min)' for n, p in run.status['phases'].items()))
    if not code and 'export' in phases:
        run.say(f'run_all: download {os.path.join(paths.root(conf), "export")} (MANIFEST.md lists the files)')
    return code


if __name__ == '__main__':
    sys.exit(main())
