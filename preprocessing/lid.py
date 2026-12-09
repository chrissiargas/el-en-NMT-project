"""Step 5: language ID on both sides with a fastText model (GlotLID by default).

A pair is removed when the model is confident that a side is in ANOTHER language: its top label is not Greek
(or English) and has probability >= `reject_confidence`. Asking instead for high confidence in the expected
language throws away good text: GlotLID has 2,060 labels, and an English sentence full of foreign names, or
any short plain one, rarely gets 0.8 (that rule removed 5.8% of wikimedia, almost all of it good English).

Each side also accepts the labels the model confuses with it on ordinary text: plain English often comes out
as Scots or Cameroon Pidgin, colloquial Greek as Pontic or as Romani in Greek script.

`lid_el` / `lid_en` keep the probability of the top label, positive when it is an accepted label and negative
when it is another language; NaN when the side was not checked. Sides shorter than `min_words` are not
checked: LID is unreliable on a few words and the script-ratio rule already covers them.

fastText's single-string `predict` fails under numpy 2; only the list form is used here, which works.
"""
import os
import urllib.request
from typing import Dict, Set

import numpy as np
import pandas as pd

from nmt_utils.environment import worker_count
from preprocessing.shards import Step, run_stage

# name -> (HF repo or URL, file name, labels accepted as Greek, labels accepted as English)
MODELS = {
    'glotlid': ('cis-lmu/glotlid', 'model.bin', ['ell_Grek', 'pnt_Grek', 'rmn_Grek'],
                ['eng_Latn', 'sco_Latn', 'wes_Latn', 'pcm_Latn', 'hwc_Latn', 'jam_Latn']),
    'openlid': ('laurievb/OpenLID', 'model.bin', ['ell_Grek'], ['eng_Latn']),
    'lid176': ('https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin', 'lid.176.bin',
               ['el'], ['en', 'sco']),
}

_MODEL_CACHE: Dict[str, object] = {}


def model_path(name: str) -> str:
    source, filename, _, _ = MODELS[name]
    if source.startswith('http'):
        path = os.path.join(os.environ.get('HF_HOME', os.path.expanduser('~')), 'fasttext', filename)
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            urllib.request.urlretrieve(source, path + '.tmp')
            os.replace(path + '.tmp', path)
        return path

    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=source, filename=filename)


def load_model(path: str):
    if path not in _MODEL_CACHE:
        import fasttext
        fasttext.FastText.eprint = lambda *args, **kwargs: None
        _MODEL_CACHE[path] = fasttext.load_model(path)
    return _MODEL_CACHE[path]


class LanguageID(Step):
    version = 2

    def __init__(self, args, path: str):
        self.a = args
        self.path = path
        _, _, el_labels, en_labels = MODELS[args.model]
        self.el_labels = {f'__label__{label}' for label in el_labels}
        self.en_labels = {f'__label__{label}' for label in en_labels}

    def state(self):
        return self.a.model, self.a.reject_confidence, self.a.min_words, sorted(self.el_labels | self.en_labels)

    def scores(self, texts: pd.Series, accepted: Set[str]) -> np.ndarray:
        out = np.full(len(texts), np.nan, dtype=np.float32)
        checked = np.flatnonzero([len(t.split()) >= self.a.min_words for t in texts])
        if len(checked):
            # Always pass a list: it is faster, and the single-string form breaks under numpy 2.
            labels, probs = load_model(self.path).predict([texts.iloc[i] for i in checked], k=1)
            out[checked] = [p[0] if l[0] in accepted else -p[0] for l, p in zip(labels, probs)]
        return out

    def __call__(self, df: pd.DataFrame):
        df = df.copy()
        df['lid_el'] = self.scores(df['el'], self.el_labels)
        df['lid_en'] = self.scores(df['en'], self.en_labels)
        other_el = (df['lid_el'] <= -self.a.reject_confidence).values  # NaN compares False: unchecked sides pass
        other_en = (df['lid_en'] <= -self.a.reject_confidence).values
        reasons = np.where(other_el, 'lid_el', np.where(other_en, 'lid_en', '')).astype(object)
        return df, reasons


def run(conf, corpora, overwrite: bool = False):
    args = conf.filter_args.langid
    step = LanguageID(args, model_path(args.model))
    return run_stage(conf, 'langid', 'rules', corpora, lambda corpus, i, src: step,
                     overwrite=overwrite, num_workers=worker_count(args.num_workers, 3.0))  # + the model
