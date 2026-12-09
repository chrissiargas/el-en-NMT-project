import sys
import os
from os.path import dirname
sys.path.insert(0, dirname(dirname(os.path.abspath(__file__))))

import subprocess
from typing import List, Optional
from config.parser import Parser


def available_cpus() -> int:
    """CPUs this process may use: its affinity mask, limited by a cgroup CPU quota (notebook containers)."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    quota = None
    try:  # cgroup v2: "max 100000" or "<quota> <period>"
        with open('/sys/fs/cgroup/cpu.max') as f:
            value, period = f.read().split()
        if value != 'max':
            quota = int(value) / int(period)
    except (OSError, ValueError):
        try:  # cgroup v1
            with open('/sys/fs/cgroup/cpu/cpu.cfs_quota_us') as f:
                value = int(f.read())
            with open('/sys/fs/cgroup/cpu/cpu.cfs_period_us') as f:
                period = int(f.read())
            if value > 0:
                quota = value / period
        except (OSError, ValueError):
            pass
    if quota:
        n = min(n, max(1, int(quota)))
    return max(1, n)


def available_memory_gb() -> float:
    """Memory that can still be allocated: MemAvailable, limited by a cgroup memory limit."""
    found = []
    try:
        with open('/proc/meminfo') as f:
            info = dict(line.split(':', 1) for line in f)
        found.append(int(info['MemAvailable'].split()[0]) * 1024)
    except (OSError, KeyError, ValueError):
        pass
    for limit_file, usage_file in (('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.current'),
                                   ('/sys/fs/cgroup/memory/memory.limit_in_bytes',
                                    '/sys/fs/cgroup/memory/memory.usage_in_bytes')):
        try:
            with open(limit_file) as f:
                limit = f.read().strip()
            with open(usage_file) as f:
                usage = int(f.read())
            if limit != 'max' and int(limit) < 1 << 60:  # v1 reports "no limit" as a huge number
                found.append(int(limit) - usage)
                break
        except (OSError, ValueError):
            continue
    return min(found) / 1024 ** 3 if found else 8.0


def worker_count(configured: Optional[int], gb_per_worker: float) -> int:
    """`configured` if set, else as many processes as the CPUs and the free memory allow."""
    if configured:
        return configured
    return max(1, min(available_cpus(), int(available_memory_gb() / gb_per_worker)))


def visible_gpus() -> List[str]:
    """Device ids a child process can put in CUDA_VISIBLE_DEVICES, in the order the parent sees them."""
    restricted = os.environ.get('CUDA_VISIBLE_DEVICES')
    if restricted is not None:
        return [d.strip() for d in restricted.split(',') if d.strip() and d.strip() != '-1']
    try:
        listing = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [str(i) for i, _ in enumerate(line for line in listing.splitlines() if line.startswith('GPU '))]


def gpu_devices(conf) -> List[str]:
    """data_args.gpus: null means every visible GPU; a list picks among the visible ones by position."""
    visible = visible_gpus()
    if conf.gpus is None:
        return visible
    missing = [i for i in conf.gpus if i >= len(visible)]
    assert not missing, f'data_args.gpus asks for {conf.gpus} but only {len(visible)} GPUs are visible'
    return [visible[i] for i in conf.gpus]


def set_environment(conf: Optional[Parser] = None):
    """Point the Hugging Face caches and TMPDIR at the config paths. Call before any HF import."""
    if conf is None:
        conf = Parser().get_args()

    # `huggingface-cli login` stores the token under the default HF_HOME. Keep pointing at it, or the gated
    # FLORES+ download fails with "please log in" once HF_HOME moves to the config path.
    default_home = os.environ.get('HF_HOME', os.path.join(os.path.expanduser('~'), '.cache', 'huggingface'))
    token = os.path.join(default_home, 'token')
    if 'HF_TOKEN' not in os.environ and 'HF_TOKEN_PATH' not in os.environ and os.path.exists(token):
        os.environ['HF_TOKEN_PATH'] = token

    os.environ['HF_HOME'] = conf.hf_cache
    os.environ['HF_DATASETS_CACHE'] = os.path.join(os.environ['HF_HOME'], 'datasets')
    os.environ['TMPDIR'] = conf.tmpdir
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.makedirs(conf.tmpdir, exist_ok=True)

    # W&B reads WANDB_API_KEY from the shell or from `wandb login`; never hard-code it here.

    return conf


if __name__ == '__main__':
    set_environment()

    from datasets import config

    print(f'Cache Dir: {config.HF_DATASETS_CACHE}')
    from huggingface_hub import constants

    print(f'Hub Dir: {constants.HF_HUB_CACHE}')
