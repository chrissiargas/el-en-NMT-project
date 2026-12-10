# Licenses of the data and models

What we may do with each dataset and model this project uses: the 75 OPUS corpora, the test sets, and the two filtering models. Checked on 10 December 2026.

This is a summary of the published terms, not legal advice. For anything beyond research, such as a commercial product or publishing a model or the data, have the company's legal team confirm it.

## How we got the data

All of it was downloaded without an account, a signed agreement or a payment:
- **The corpora**: from OPUS's public archive (`object.pouta.csc.fi`).
- **NTREX-128**: from GitHub.
- **FLORES-200**: from Meta's public archive.
- **The models**: from Hugging Face, where both are public.

No dataset in the run is gated. FLORES+, which is gated on Hugging Face, is supported by the code but was not used.

"Free to download" is not the same as "free for any use". Each corpus keeps the license of its source, and OPUS says so in each archive: "The data set comes with the same license as the original sources" ([OPUS](https://opus.nlpl.eu)).

## Summary

| Category | Corpora | Filtered pairs kept | Share | Research | Commercial |
| --- | ---: | ---: | ---: | --- | --- |
| **1. Open** (CC0, public domain, PSI, CC BY, EU reuse terms) | 53 | 53.9M | 61% | yes | yes, with attribution |
| **2. Share-alike** (CC BY-SA) | 12 | 1.4M | 2% | yes | yes, with attribution; redistributed data must keep CC BY-SA |
| **3. Non-commercial or research only** | 5 | 1.2M | 1% | yes | **no** |
| **4. No license stated** | 5 | 31.8M | 36% | common practice | **unclear: ask legal** |
| **All** | **75** | **88.3M** | | | |

In short:
- **For research** (experiments, a thesis, a paper), all 75 corpora can be used, as long as every source is cited.
- **For a commercial product**, use category 1, and category 2 with its conditions. Leave out category 3. Category 4 needs a decision from legal.

## 1. Open: any use, with attribution (53 corpora, 53.9M pairs)

The license text comes from the README and LICENSE files inside each OPUS archive, except where the Source column says otherwise.

| License | Corpora | Source |
| --- | --- | --- |
| **CC0** (no rights reserved) | HPLT, ParaCrawl, MaCoCu | archive README: "The data packaging is released under the Creative Commons CC0 license" |
| | ECB | OPUS's corpus info lists CC0. The ECB's website asks that the ECB be [cited as the source](https://www.ecb.europa.eu/services/disclaimer/html/index.en.html). |
| **Public domain** | ELRA-W0207; ELRC-416, 646, 656, 658, 662, 663, 745, 1020, 1021, 1986 | archive README (license from ELRC-SHARE) |
| **Open under PSI** (EU directive on re-use of public-sector information) | ELRA-W0308; ELRC-649, 652, 842, 932, 936, 1022, 1970, 1981, 1984 | archive README (license from ELRC-SHARE) |
| **CC BY 4.0** | ELITR-ECA, ELRA-W0301, TildeMODEL, ELRC_2923, ELRC_3382; ELRC-403, 419, 496, 648, 2711-EMEA, 2735, 2872, 3199, 3290, 3461, 3562, 3603, 3856, 3857 | archive README or LICENSE |
| **CC BY 3.0** | ELRA-W0202 | archive README |
| | GlobalVoices | [Global Voices attribution policy](https://globalvoices.org/about/global-voices-attribution-policy/): reuse "for any purpose, even commercially" with attribution. Photos and videos may differ, but the corpus has none. |
| **CC BY 2.0 FR** | Tatoeba | archive README, [Tatoeba terms](https://tatoeba.org/eng/terms_of_use) |
| **European Commission reuse decision** (2011/833/EU): commercial and non-commercial use with acknowledgement | DGT | archive LICENSE: re-use "for all kinds of use" under the decision; state the source and that the Commission owns the data |
| | ECDC | archive LICENSE: re-use "for any commercial and non-commercial purpose" with the copyright notice kept |
| **EU sources with no corpus license, reusable with acknowledgement** | Europarl | [statmt.org/europarl](https://www.statmt.org/europarl/): "We are not aware of any copyright restrictions of the material" |
| | EMEA | [EMA legal notice](https://www.ema.europa.eu/en/about-us/legal-notice): reuse "for non-commercial and commercial purposes, provided that EMA is always acknowledged" |
| | EUbookshop | [EU Publications Office](https://op.europa.eu/en/web/about-us/legal-notices/publications-office-of-the-european-union-copyright): EU content under CC BY 4.0, unless a publication says otherwise; third-party material excluded |
| | EUconst | the EU treaty text; JRC's terms treat treaties as [public domain](https://wt-public.emm4u.eu/Acquis/JRC-Acquis.3.0/doc/licence.html) |

**A caveat on the web crawls** (HPLT, ParaCrawl, MaCoCu, 47.5M pairs together): CC0 covers the "data packaging", in the projects' own words. The sentences themselves were crawled from websites whose owners never licensed them. Web-crawled parallel data is widely used in research and in commercial MT, but a strict reading puts the text itself in the same position as category 4.

## 2. Share-alike: CC BY-SA (12 corpora, 1.4M pairs)

| License | Corpora | Pairs kept |
| --- | --- | ---: |
| CC BY-SA 4.0 | wikimedia, WikiMatrix, ELRC-843, 1065, 1067, 1070, 1175, 1787, 5160 | 1.16M |
| CC BY-SA (version not stated) | SETIMES | 211K |
| CC BY-SA 3.0 | ELRC-3058-wikipedia_health | 1.6K |
| None stated; the text is Wikipedia's, which is CC BY-SA | Wikipedia (Wołk & Marasek) | 27K |

Any use is allowed, including commercial, with attribution. Anything you share that is built from this data, such as the filtered corpus or the training sets, must be shared under CC BY-SA as well. Whether a model trained on CC BY-SA data counts as built from it is legally unsettled; most MT and LLM releases have not treated it so.

## 3. Non-commercial or research only (5 corpora, 1.2M pairs)

| Corpus | Terms | Pairs kept |
| --- | --- | ---: |
| ELRC-5067-SciPar | **CC BY-NC-SA 4.0** (archive README): non-commercial, share-alike | 617K |
| QED | "made public for **RESEARCH purpose only**" (archive README) | 299K |
| TED2020 | **CC BY-NC-ND 4.0** ([TED Talks Usage Policy](https://www.ted.com/about/our-organization/our-policies-terms/ted-talks-usage-policy)): "you cannot use TED Talks in any commercial context"; "no derivative works are permitted" | 248K |
| NeuLab-TedTalks | the same TED Talks Usage Policy | 18K |
| JRC-Acquis | [JRC terms](https://joint-research-centre.ec.europa.eu/language-technology-resources/jrc-acquis_en): the Publications Office "agreed that the corpus can be given to research partners for **non-commercial use**" | 9K |

They are fine for research. They can't be used for a commercial product, and a model trained on them would carry the restriction too. For TED, the "no derivatives" condition makes even research redistribution of modified text, such as our filtered pairs, questionable.

## 4. No license stated (5 corpora, 31.8M pairs)

| Corpus | What the sources say | Pairs kept |
| --- | --- | ---: |
| CCMatrix | No data license. The [LASER repository](https://github.com/facebookresearch/LASER/tree/main/tasks/CCMatrix) and OPUS only ask for a citation. The text comes from Common Crawl. | 27.8M |
| CCAligned | "No claims of intellectual property are made on the work of preparation of the corpus" ([statmt.org/cc-aligned](https://www.statmt.org/cc-aligned/), OPUS). The text comes from Common Crawl. | 2.0M |
| OpenSubtitles | No license. OPUS's disclaimer: "We do not own any of the text ... We only offer files that we believe we are free to redistribute". OPUS asks for a link to opensubtitles.org in anything produced with the data. The subtitles belong to their (mostly amateur) translators and are of copyrighted films. | 2.0M |
| SPC | No license found; a university research collection (Stockholm, Dalianis group). | 4K |
| Books | "Copyright free books" aligned by András Farkas (OPUS); no license for the alignments, and the source site did not load. | 1K |

These are standard research data: CCMatrix and OpenSubtitles appear in many MT papers. For commercial use, CCMatrix is the decision that matters, because it is 31% of the filtered corpus and 16% of the Bridge set. OpenSubtitles carries the highest risk, because the text is film dialogue.

## What this means for our training sets

Pairs in each set by category:

| Set | Open | Share-alike | Non-commercial | No license | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bridge | 2,609K (65%) | 266K (7%) | 322K (8%) | 803K (20%) | 4,000K |
| SFT | 73K (48%) | 45K (30%) | 25K (17%) | 7K (5%) | 150K |
| Preference pool | 9.7K (49%) | 6.0K (30%) | 3.3K (17%) | 1.0K (5%) | 20K |

- **Non-commercial pairs in each set:**
  - Bridge: SciPar 153K, QED 84K, TED2020 72K, NeuLab 8K, JRC-Acquis 5K.
  - SFT: TED2020 12K, QED 12K, NeuLab 1K.
- **No-license pairs in each set:**
  - Bridge: CCMatrix 653K, CCAligned 74K, OpenSubtitles 73K.
  - SFT: CCMatrix 7K.

**For research**, nothing needs to change.

**For a commercial model**, the sets would be rebuilt without categories 3 and 4 (or only 3, if legal clears the web crawls). The code needs no change for this: set `enabled: false` on those corpora in `config/corpora.yaml`, then re-run the quality cut and the sets:

```bash
python preprocessing/run_all.py --config config/my_config_local.yaml --from pipeline --until pipeline --steps quality sets report
```

Each pair also keeps its `corpus` column, so any subset can be filtered out later.

## Test sets

| Set | License | Source |
| --- | --- | --- |
| FLORES-200 (dev, devtest) | CC BY-SA 4.0 | [flores200 README](https://github.com/facebookresearch/flores/tree/main/flores200) |
| NTREX-128 | CC BY-SA 4.0 | [NTREX LICENSE.md](https://github.com/MicrosoftTranslator/NTREX/blob/main/LICENSE.md) |
| Held-out sets (Europarl, EMEA, TED2020, SETIMES) | the license of their corpus: Europarl and EMEA open, SETIMES CC BY-SA, **TED2020 non-commercial and no derivatives** | as above |

Test sets are only used for scoring, which all these licenses allow. The TED2020 held-out set should not be published.

## Models used for filtering

| Model | License | Source |
| --- | --- | --- |
| LaBSE (`sentence-transformers/LaBSE`) | Apache 2.0 | Hugging Face model card |
| GlotLID (`cis-lmu/glotlid`) | Apache 2.0 plus notices | Hugging Face model card |

Both allow commercial use. They are only used to filter, and are not part of any model we train.

## Corpora we don't use

The 38 OPUS corpora left out (see `config/corpora.yaml`) are mirrors or broken copies of corpora above, or are not sentence data. Their licenses don't affect anything here.

## Attribution

Publications must cite OPUS (J. Tiedemann, 2012, *Parallel Data, Tools and Interfaces in OPUS*, LREC 2012) and the paper of each corpus, as listed in its archive README. Two corpora ask for more:
- **OpenSubtitles**: a link to opensubtitles.org.
- **DGT**: the source, the date of the latest update, and that the European Commission retains ownership.

The README and LICENSE files of all 75 archives are inside the downloaded zips in `/data-sinno/c.siargkas/datasets/el-en-nmt/el-en/downloads/{corpus}/{version}/el-en.txt.zip`.
