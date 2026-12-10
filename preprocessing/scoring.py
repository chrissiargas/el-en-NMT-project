"""Step 6: adequacy scores as columns, `bicleaner` and `labse`; no rows are removed here.

Every tier is scored by default: the rule filters cannot see a fluent sentence paired with the wrong
translation, and the human-translated corpora have those too (a few percent of QED and TED2020). A tier left
out of `scoring.tiers` passes through with NaN scores, unless a corpus sets `min_bicleaner` or is one of the
SFT corpora. One worker per GPU.

Bicleaner-AI needs TensorFlow, so it runs as a subprocess and may live in another env
(`bicleaner_cmd: 'conda run -n bicleaner bicleaner-ai-classify'`). The en-el model takes English in the
first column and Greek in the second. With `bicleaner_cmd: null` only LaBSE runs and `bicleaner` stays NaN,
for machines where TensorFlow cannot use the GPUs; the quality step then cuts on LaBSE alone.

Switching Bicleaner on after a LaBSE-only run keeps the LaBSE column: a shard whose old output was written by
the LaBSE-only scorer from the same input shard reuses that column, and only Bicleaner runs on it.
"""
import copy
import multiprocessing as mp
import os
import shlex
import subprocess
import tempfile
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from nmt_utils.environment import gpu_devices
from preprocessing import paths
from preprocessing.shards import Step, fingerprint, keep_all, read_shard, run_stage, shard_fingerprint, written_with

_MODEL_CACHE: Dict[str, object] = {}


def init_gpu(queue):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(queue.get())


def scored_corpora(conf, corpora: List[str]) -> List[str]:
    sft = set(conf.set_args.sft.corpora)
    return [c for c in corpora if conf.registry[c].tier in conf.filter_args.scoring.tiers
            or conf.registry[c].min_bicleaner is not None or c in sft]


def labse(en: List[str], el: List[str], model_name: str, batch_size: int, fp16: bool = True) -> np.ndarray:
    if model_name not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name, device='cuda')
        _MODEL_CACHE[model_name] = model.half() if fp16 else model  # half precision: about twice as fast
    model = _MODEL_CACHE[model_name]
    kwargs = dict(batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    en_vectors = model.encode(en, **kwargs).astype(np.float32)
    el_vectors = model.encode(el, **kwargs).astype(np.float32)
    return (en_vectors * el_vectors).sum(axis=1)


def bicleaner(en: List[str], el: List[str], args) -> np.ndarray:
    assert not any('\t' in t or '\n' in t for t in en + el), 'normalized text must not contain tabs or newlines'
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
        src, out = os.path.join(tmp, 'input.tsv'), os.path.join(tmp, 'output.tsv')
        with open(src, 'w', encoding='utf-8') as f:
            f.writelines(f'{a}\t{b}\n' for a, b in zip(en, el))

        env = {**os.environ, 'TF_FORCE_GPU_ALLOW_GROWTH': 'true'}
        cmd = shlex.split(args.bicleaner_cmd) + list(args.bicleaner_args) + [src, out, args.bicleaner_model]
        subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL)

        with open(out, 'r', encoding='utf-8') as f:
            scores = np.array([float(line.rstrip('\n').rsplit('\t', 1)[-1]) for line in f], dtype=np.float32)

    assert len(scores) == len(en), f'Bicleaner returned {len(scores)} scores for {len(en)} pairs'
    return scores


class Scorer(Step):
    def __init__(self, args, active: bool, labse_from: Optional[str] = None):
        self.a = args
        self.active = active
        self.labse_from = labse_from  # an old output shard with valid LaBSE scores for this input; not in state()

    def state(self):
        # Only what changes the scores: a new batch size or Bicleaner env must not throw away GPU hours.
        return self.active, bool(self.a.bicleaner_cmd), self.a.bicleaner_model, self.a.labse_model, self.a.labse_fp16

    def __call__(self, df: pd.DataFrame):
        df = df.copy()
        if not self.active or not len(df):
            df['bicleaner'] = np.full(len(df), np.nan, dtype=np.float32)
            df['labse'] = np.full(len(df), np.nan, dtype=np.float32)
            return df, keep_all(len(df))

        en, el = df['en'].tolist(), df['el'].tolist()
        old = read_shard(self.labse_from, columns=['el', 'labse']) if self.labse_from else None
        if old is not None and len(old) == len(df) and old['el'].tolist() == el:
            df['labse'] = old['labse'].to_numpy()
        else:
            df['labse'] = labse(en, el, self.a.labse_model, self.a.labse_batch_size, self.a.labse_fp16)

        if self.a.bicleaner_cmd:
            import torch
            torch.cuda.empty_cache()  # leave the GPU memory to TensorFlow
            df['bicleaner'] = bicleaner(en, el, self.a)
        else:
            df['bicleaner'] = np.full(len(df), np.nan, dtype=np.float32)
        return df, keep_all(len(df))


def labse_source(args, src: str, dst: str) -> Optional[str]:
    """`dst` when it holds LaBSE scores of the input `src` from a LaBSE-only run with the same LaBSE settings."""
    if not args.bicleaner_cmd:
        return None
    labse_only = copy.copy(args)
    labse_only.bicleaner_cmd = None
    return dst if written_with(dst, fingerprint(Scorer(labse_only, True).fingerprint(), shard_fingerprint(src))) else None


def run(conf, corpora, overwrite: bool = False):
    args = conf.filter_args.scoring
    active = scored_corpora(conf, corpora)
    passive = [c for c in corpora if c not in active]
    print(f'[score] scoring {active}; passing through {passive}'
          + ('' if args.bicleaner_cmd else '; Bicleaner is off (bicleaner_cmd: null), LaBSE only'))

    stats = run_stage(conf, 'score', 'langid', passive, lambda corpus, i, src: Scorer(args, False),
                      overwrite=overwrite)

    gpus = gpu_devices(conf)
    assert gpus or not active, 'the score step needs a GPU: nvidia-smi lists none (or CUDA_VISIBLE_DEVICES hides them)'
    print(f'[score] one worker per GPU: {gpus}')
    context = mp.get_context('spawn')  # CUDA cannot be re-initialised in forked workers
    queue = context.Queue()
    for gpu in gpus:
        queue.put(gpu)

    def scorer(corpus, i, src):
        dst = os.path.join(paths.stage_dir(conf, 'score', corpus), os.path.basename(src))
        return Scorer(args, True, None if overwrite else labse_source(args, src, dst))

    stats.update(run_stage(conf, 'score', 'langid', active, scorer,
                           overwrite=overwrite, num_workers=len(gpus),
                           mp_context=context, initializer=init_gpu, initargs=(queue,)))
    return stats
