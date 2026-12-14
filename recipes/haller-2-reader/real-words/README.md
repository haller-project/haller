# Real handwritten words of the Haller-2 reader

The reader was trained on strips of real handwritten words (32 x 256 ink
maps) cut from public photos and datasets. The strips are not redistributed:
`python -m haller.realwords` downloads each source from its official location
and rebuilds them from the manifests of this directory.

| Lot | Strips | Source | License |
|---|---:|---|---|
| `web` | 42,661 | photos of Flickr and Wikimedia Commons (found through Openverse and the two sites' own search), and 154 pages of EWCCE-DATA (English Writing Corpus Collection and Evaluation) | per photo: CC BY, CC0, Public Domain Mark, public domain; EWCCE-DATA: CC BY 4.0 |
| `web-upper` | 14,297 | the words of `web` written in capitals | as `web` |
| `csafe` | 22,535 | CSAFE Handwriting Database v2 | CC BY 4.0 |
| `scads-german` | 13,313 | ScaDS.AI German Line- and Word-Level Handwriting Dataset | CC BY 4.0 |
| `banq` | 5,595 | Copiste d'un jour (BAnQ) | CC BY 4.0 |
| `wielkopolska` | 3,640 | Forensic Handwriting Examination Reference Dataset (Greater Poland) | CC BY 4.0 |
| `cremma` | 2,067 | CREMMA-Wikipedia (HTR-United) | CC BY 4.0 |
| `kaggle` | 215,075 | Kaggle "Handwriting Recognition", uploaded by user `landlord` | CC0 1.0 as displayed |
| `web-confident` | 34,484 | earlier selection of `web` words (no word whose reading was flagged as doubtful), not used by the reader: source of the real-word bank of the detector recipe | as `web` |

## Files

| File | Content |
|---|---|
| `sources.json` | every source: version, license, page, files with URL and SHA-256 |
| `<lot>.jsonl.gz` | one line per strip, in the order of the training lot: `file` (and `archive`, `source` when needed), `crop`, `label`, `image`, `hand` |
| `openverse-files.jsonl.gz` | one line per photo: file name, URL, SHA-256, page, title, author, license and attribution |
| `banq-files.jsonl.gz`, `cremma-files.jsonl.gz` | page images taken one by one from the repositories, at a pinned commit |
| `real-capitals.jsonl.gz` | the 3,538 words written in capitals of the real-capitals hand (`python -m haller.real_capitals build`): crop, text, hand |

The Kaggle manifest holds no labels: the forms carry first names and
surnames; `build` reads the labels in the CSV files of the Kaggle archive.

## Commands

```bash
# environment of the original strips (other versions change a few strips)
uv venv -p 3.14 venv-words
uv pip install -p venv-words/bin/python numpy==2.5.5 pillow==13.0.0
export PYTHONPATH=$PWD

D=recipes/haller-2-reader/real-words
for lot in web web-upper csafe scads-german banq wielkopolska cremma kaggle; do
  venv-words/bin/python -m haller.realwords build $lot $D/$lot.jsonl.gz sources/ lots/$lot.npz --workers 8
done
```

`build` downloads what it needs into `sources/` (about 9 GB: the CSAFE,
Wielkopolska and Kaggle archives are fetched whole). With a local copy of the
sources, `--mirror DIR` (or `HALLER_SOURCES_MIRROR`) takes the files from
`DIR/<source>/<version>/` when their SHA-256 matches; `--offline` never
downloads. `--sample N --seed S` rebuilds a sample only;
`python -m haller.realwords compare A.npz B.npz` compares two lots strip by
strip.

Some photos have been removed from Flickr or Wikimedia Commons since the
words were collected; their strips are reported and left out (`keep` false).
A photo served with other metadata bytes is accepted when its decoded pixels
match (`pixels_sha256`).

## Attribution

See `NOTICE.md` at the root of the repository. The attribution of every photo
(title, author, license, page) is in `openverse-files.jsonl.gz`.
