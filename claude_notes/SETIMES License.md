# SETIMES License and TTS Use

SETIMES is a parallel corpus of news articles in Balkan languages, taken from the now-closed setimes.com site. OPUS distributes it under **CC-BY-SA**; Nikola Ljubešić compiled it. Other copies use the same license: ELRC-SHARE lists CC-BY-SA-3.0 and Hugging Face lists cc-by-sa-4.0.

One Macedonian paper says the SETimes articles are "public domain", probably because the US government sponsored the site. We could not find the site's original terms of use, so we follow CC-BY-SA to be safe.

## What CC-BY-SA means

It is a Creative Commons license. You may use, change and share the text, commercially too, as long as you meet two conditions:

- **BY (attribution):** credit the source by citing SETIMES (Tyers & Alperen 2010) and OPUS.
- **SA (share-alike):** release anything you publish that is derived from the text under the same license.

There is no NC (non-commercial) clause, so commercial use is allowed.

## Using it for TTS

| Use | Allowed? | What we must do |
|---|---|---|
| Train our own TTS model on the text, internally | Yes | Nothing |
| Write a paper that uses the data | Yes | Cite the corpus |
| Record people reading the sentences and publish the audio and text as a dataset | Yes | Release that dataset under CC-BY-SA, with attribution |
| Publish or sell the trained model | Probably yes | The law is unsettled on whether a model is "derived from" its training text. The usual view is that it is not, but this is not guaranteed |

**Bottom line:** our plan is research only, with no redistribution, so it is fine. Share-alike matters only if we publish the recorded dataset.

This is not legal advice. Before any commercial product, check with the university's legal office.

## Στα ελληνικά

Το CC-BY-SA είναι άδεια Creative Commons με δύο όρους:

- **BY:** πρέπει να αναφέρουμε την πηγή (SETIMES/OPUS).
- **SA:** ό,τι δημοσιεύσουμε που βασίζεται στο κείμενο πρέπει να έχει την ίδια άδεια.

Η άδεια επιτρέπει και την εμπορική χρήση.

Για TTS:

- Μπορούμε να το χρησιμοποιήσουμε για εκπαίδευση χωρίς πρόβλημα. Αρκεί να το αναφέρουμε στο paper.
- Αν ηχογραφήσουμε τις προτάσεις και δημοσιεύσουμε το dataset (ήχος και κείμενο), πρέπει να το δημοσιεύσουμε κι αυτό με CC-BY-SA.
- Νομικά δεν είναι ξεκάθαρο αν το εκπαιδευμένο μοντέλο θεωρείται «παράγωγο» του κειμένου. Συνήθως θεωρείται ότι δεν είναι.

## Sources

- [OPUS SETIMES (legacy page)](https://opus.nlpl.eu/legacy/SETIMES.php)
- [OPUS SETIMES el-en](https://opus.nlpl.eu/datasets/SETIMES?pair=el&en)
- [ELRC-SHARE SETimes hr-en](https://elrc-share.eu/repository/browse/setimes-croatian-english-parallel-corpus/d279c028bbef11eb9c1a00155d02670673092f354c374e438a5ef4e593f03b21)
- [Hugging Face setimes card](https://huggingface.co/datasets/community-datasets/setimes/blob/366a0d646af4c121225fe0fce6d1f1576c3a670a/README.md)
- [CLARIN.si SETimes.HBS](https://clarin.si/repository/xmlui/handle/11356/1461?show=full)
- [Macedonian MT resources paper (the "public domain" claim)](https://repository.ukim.mk/bitstream/20.500.12188/24292/1/Resources_for_Machine_Translation_of_the_Macedonia.pdf)
