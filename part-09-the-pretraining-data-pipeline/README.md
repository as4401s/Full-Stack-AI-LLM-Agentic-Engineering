# Video 9 - The pretraining data pipeline

Video: [VIDEO LINK, to be added when the video is published]

**Learning goal:** see where a model's knowledge comes from and prepare that text well. We take raw web pages and run them along a line of four stations: which language, which pages are worth keeping, which pages are copies, and which details are private. Then we turn the clean text into numbers, store them in compact files that a training program reads fast, and work out how much data a model of a given size needs. The same pipeline runs on invented clinic notes, with settings made for short, private text.

This lesson assumes basic coding skills and a little familiarity with machine learning. Every idea is introduced before it is used, with a small example you can repeat on a calculator. The same numbers run through the video, `worked_examples.py` and the tests. The whole lab uses only the Python standard library.

## What the lesson covers

The video has seven parts:

1. **Why raw text needs work.** Four raw pages from a crawl of 76: one framed by menus and banners, one keyword spam page, one copy, one in German. The crawl holds six kinds of page and only 12 of the 76 are clean articles; in the 18 framed pages 36% of the words are menus, banners, ads and footers. A model learns what it reads.
2. **Where the text comes from.** What counts as pretraining data, the data mixture (the recipe of sources), a real web recipe (FineWeb), educational pages (FineWeb-Edu), simple text for tiny models (TinyStories), and the licence that comes with each dataset.
3. **Cleaning the pages.** The cleaning pipeline as a line of stations. Station one tells languages apart by the share of common words (12 of 13 hits is 0.923, keep; 5 of 9 is 0.556, drop; cut-off 0.65). Station two removes menu and banner lines and pages that break a quality rule. A think slide asks for a keep-or-drop decision, and a short section compares rules with a learned filter.
4. **Copies and private details.** Exact copies by fingerprint, then near copies: shingles, the Jaccard number (4 / 8 = 0.5), min hash with four small hash functions by hand (2 of 4 places agree, estimate 0.5), and bands and rows (16 bands of 8 rows: a pair with Jaccard 0.5 becomes a candidate with chance 0.0607, a pair with 0.9 with chance 0.9999). 48 pages become 30. Then the private-details station, its six kinds of placeholder and its limits.
5. **From text to numbers.** Tokenize once, add an end-of-text id after every document, and store the ids as 2-byte numbers (uint16) in shards. The width of an id follows the vocabulary size, a shard can be read without copying (memory map), and a training batch is a window of inputs with targets one id to the right.
6. **How much data, and whose data.** About 20 tokens for every parameter (Chinchilla), a budget for a 50-million-parameter model (1 billion tokens, 2 GB, 10 shards), the ratios of real runs, domain data such as medical text, rights and the EU A I Act, privacy law (G D P R), and a data checklist. This part is orientation, not legal advice.
7. **The code and the lab.** A tour of `clean.py`, `dedup.py` and `shard.py`, the 30 tests, and a lab question: a 100-million-parameter model with a 50,257-id vocabulary needs how many tokens, how many bytes and how many shards?

Lesson 10 trains a small G P T on the shards we make here. Lesson 11 turns a trained base model into an assistant.

## Folder map

| Path | What it holds |
|---|---|
| `code/pipeline_lab/clean.py` | Language ID, line rules, quality filters and the private-details scrub |
| `code/pipeline_lab/dedup.py` | Exact fingerprints, shingles, Jaccard, min hash and bands-and-rows matching |
| `code/pipeline_lab/shard.py` | Tokenize, store as uint16 shards, read back, memory map, batches and the mixed loader |
| `code/pipeline_lab/pipeline.py` | Runs the four stations in order and records what each one removed |
| `code/pipeline_lab/bpe.py` | The byte-level tokenizer from lesson 4, copied so this lesson runs on its own |
| `code/pipeline_lab/report.py` | Small helpers that save every demo's printed output and numbers next to the code |
| `code/budget.py` | The data-budget calculator (tokens, bytes, shards), reused in later parts of the course |
| `code/make_corpus.py` | Writes the two invented collections in `data/` |
| `code/run_pipeline.py` | Runs the pipeline on any `.jsonl` file of documents |
| `code/fetch_fineweb_edu.py` | Shown, not run: downloads a small FineWeb-Edu sample in the same format |
| `code/demos/` | Eight short demos, `d01` to `d08`, one per idea in the video |
| `code/tests/` | 30 pytest tests (standard library only) |
| `code/worked_examples.py` | Reproduces every small number calculated by hand in the video (standard library only, no download) |
| `code/run_all.py` | Runs all eight demos, the calculator and the worked examples and saves their output |
| `code/pyproject.toml`, `code/uv.lock` | The project recipe (no dependencies besides pytest for the tests) and the exact versions of the recorded run |
| `data/mini_web.jsonl` | 76 invented web pages: articles, framed pages, copies, near copies, spam, short pages, other languages, pages with an address or phone number |
| `data/clinical_notes.jsonl`, `data/patient_names.txt` | 60 invented clinic notes and the list of invented names to hide |
| `data/shards/` | The token files from the recorded run (`web_000.bin`, `web_001.bin`, `clinical_000.bin`) |
| `data/expected_output/` | The real printed output of every command below, from the recorded run |
| `data/results/` | The numbers behind the demos as JSON, and the 1,024-piece tokenizer |

## Run plan

| Mode | What | Cost |
|---|---|---|
| Any laptop or desktop with Python 3.12+ | every demo, the calculator and the tests in this folder (the CPU is enough) | free |
| Runs offline | everything here needs no download after `uv sync` (pytest is the only package) | free |
| Shown, not run | `fetch_fineweb_edu.py` streams a few hundred pages of FineWeb-Edu from Hugging Face. It needs a network and the `datasets` package, so it is shown in the video and left for you to try | free (a few megabytes) |

The recorded run used the versions listed in `data/expected_output/environment.txt` (uv 0.13.8, CPython 3.13.18 and pytest 9.2.0).

## Setup

Install [uv](https://docs.astral.sh/uv/), then from the `code/` folder:

```bash
cd code
uv sync                 # creates .venv and installs pytest from uv.lock (the lab itself needs nothing else)
```

## Run it

```bash
uv run python worked_examples.py                    # the hand calculations from the video (standard library only, starts here)
uv run python -m demos.d01_raw_pages                # look at the raw pages
uv run python -m demos.d02_cleaning_funnel          # the four stations and the funnel 76 -> 62 -> 48 -> 30 -> 30
uv run python -m demos.d03_minhash_by_hand          # shingles, Jaccard, min hash by hand, bands and rows
uv run python -m demos.d04_dedup_real               # exact and near copies on the invented crawl
uv run python -m demos.d05_pii_scrub                # the private-details scrub and its limits
uv run python -m demos.d06_tokenize_and_shard       # tokenize, write shards, read them back, batches and the mixed loader
uv run python -m demos.d07_data_budget              # how much data for 50 million parameters, and real runs
uv run python -m demos.d08_clinical_stream          # the same pipeline on the invented clinic notes
uv run python budget.py --params 50e6               # the calculator (also: --vocab 128256 for a larger vocabulary)
uv run python run_pipeline.py --input ../data/mini_web.jsonl   # the pipeline on any .jsonl file (id and text per line)
uv run pytest -v                                    # 30 tests
uv run python run_all.py                            # all demos in one go; saves outputs to data/
```

Every demo finishes within seconds on a laptop CPU. To use your own pages, write a `.jsonl` file with one JSON object per line (`id` and `text`) and give it to `run_pipeline.py`; add `--names names.txt` (one known full name per line) to replace those names by `<NAME>`, and `--min-words 20` for short texts such as notes.

## What you should see

The files in `data/expected_output/` hold the complete output. This is the output of the recorded run:

```text
$ uv run python -m demos.d01_raw_pages
--- page002 (page with menus and banners), 128 words
Blog
Sign up
Shop
Contact
Home
This website uses cookies. Read our privacy policy to learn more.
Accept all
Advertisement
The red-eyed tree frog lives in the rainforests of Central America. It eats insects such as crickets and flies. It has bright green skin, red eyes and orange feet.
Sponsored content
By day it sleeps on a leaf ...

--- page028 (spam: keywords), 120 words
shipping online watches free buy free shipping shipping deal price free deal shipping discount shipping free buy free free best online best shipping free online best free watches best online best price price shipping watches buy buy online discount buy online watches discount discount price shipping free discount cheap online di ...

--- page001 (other language: German), 99 words
Der Dachs lebt in der Natur und sucht jeden Tag nach Futter. Er ist ein sehr interessantes Tier, das viele Menschen gerne beobachten. Die Jungen bleiben lange bei der Mutter und lernen von ihr, was sie für das Leben brauchen. Im Winter ruht der Dachs oft und spart seine Kraft für den Frühling. Wenn man den Dachs sehen möchte, mu ...

the crawl has 76 pages:
   18  page with menus and banners
   14  other language
   14  spam
   12  clean article
   10  exact copy
    8  near copy

in the 18 framed pages: 2434 words as crawled, 1561 words of article text (64%); 873 words (36%) are menus, banners, ads and footers
```

```text
$ uv run python -m demos.d02_cleaning_funnel
stage                          in -> out   removed
  language ID                   76 ->  62    14
  line rules + quality filter   62 ->  48    14
  de-duplication                48 ->  30    18
  PII scrub                     30 ->  30     0

words: 8,343 in, 2,673 out (32% of the words stay)

why pages were removed:
  language ID      14  not English
  quality filter    5  only 0 of the 8 common English words
  quality filter    3  fewer than 50 words
  quality filter    3  repeated lines
  quality filter    3  symbol ratio above 0.10
  de-duplication   10  exact copy
  de-duplication    8  near copy

PII scrub: 8 pages changed, replacements {'EMAIL': 8, 'PHONE': 8}
a scrubbed page ends with:
   watching the giraffe, and careful watching is a good way to learn more about it. Written by Jonas Weber. Questions? Write to <EMAIL> or call <PHONE>.
(the name of the author stays: a pattern cannot find a name that nobody listed)
```

```text
$ uv run python -m demos.d03_minhash_by_hand
A: the nurse booked the visit for monday morning
B: the nurse booked the visit for tuesday morning

3-word shingles (id: shingle), A first, then the new ones from B:
  1: the nurse booked
  2: nurse booked the
  3: booked the visit
  4: the visit for
  5: visit for monday
  6: for monday morning
  7: visit for tuesday
  8: for tuesday morning

A = [1, 2, 3, 4, 5, 6]   B = [1, 2, 3, 4, 7, 8]
shared: [1, 2, 3, 4] = 4   different in total: [1, 2, 3, 4, 5, 6, 7, 8] = 8
Jaccard = 4 / 8 = 0.5

four hash functions h(x) = (a x + b) mod 11 on the ids 1 to 8:
  h1(x) = (3x + 1) mod 11: 1->4 2->7 3->10 4->2 5->5 6->8 7->0 8->3   min A = 2, min B = 0  different
  h2(x) = (5x + 2) mod 11: 1->7 2->1 3->6 4->0 5->5 6->10 7->4 8->9   min A = 0, min B = 0  same
  h3(x) = (7x + 3) mod 11: 1->10 2->6 3->2 4->9 5->5 6->1 7->8 8->4   min A = 1, min B = 2  different
  h4(x) = (2x + 5) mod 11: 1->7 2->9 3->0 4->2 5->4 6->6 7->8 8->10   min A = 0, min B = 0  same
signature A = (2, 0, 1, 0)   signature B = (0, 0, 2, 0)
they agree in 2 of 4 places: estimate 0.5

with 128 hash functions: 59 of 128 places agree, estimate 0.461 (exact value 0.5)

chance that two documents become candidates (16 bands of 8 rows):
  Jaccard 0.20 -> 0.0000
  Jaccard 0.30 -> 0.0010
  Jaccard 0.50 -> 0.0607
  Jaccard 0.70 -> 0.6133
  Jaccard 0.80 -> 0.9470
  Jaccard 0.90 -> 0.9999
  Jaccard 0.95 -> 1.0000
```

```text
$ uv run python -m demos.d04_dedup_real
48 pages enter de-duplication
exact copies (same fingerprint): 10
  page040: exact copy of page024   fingerprint af6c9af5b7b1...
  page044: exact copy of page003   fingerprint 3039b43832fc...
  page045: exact copy of page033   fingerprint ff6bf4e18ff1...
near copies (MinHash + LSH, exact Jaccard at least 0.8): 8
  page021 vs page014: shingles 71 and 71, Jaccard 0.919, MinHash estimate 0.922
  page036 vs page029: shingles 92 and 92, Jaccard 0.937, MinHash estimate 0.930
  page038 vs page020: shingles 90 and 90, Jaccard 0.935, MinHash estimate 0.969
  page043 vs page019: shingles 78 and 78, Jaccard 0.926, MinHash estimate 0.898
  page046 vs page017: shingles 76 and 76, Jaccard 0.924, MinHash estimate 0.922
  page066 vs page063: shingles 76 and 76, Jaccard 0.924, MinHash estimate 0.938
  page067 vs page047: shingles 82 and 82, Jaccard 0.929, MinHash estimate 0.914
  page069 vs page057: shingles 63 and 63, Jaccard 0.909, MinHash estimate 0.914
largest estimate error 0.033, average 0.013

LSH looked at 8 candidate pairs instead of all 703 pairs of the 38 different pages
most similar pair among the 30 pages that stay: page024 and page055, Jaccard 0.186
```

```text
$ uv run python -m demos.d05_pii_scrub
before: Patient Mara Lindqvist (born 14 March 1984, record MRN-483920) wrote on 2 June 2026 from 8.8.8.8 and from the office computer 192.168.0.7. Contact: mara.lindqvist@example.org or +49 30 5550142. Year 2026, room 12.
after:  Patient <NAME> (born <DATE_OF_BIRTH>, record <ID>) wrote on 2 June 2026 from <IP> and from the office computer 192.168.0.7. Contact: <EMAIL> or <PHONE>. Year 2026, room 12.
counts: {'EMAIL': 1, 'ID': 1, 'DATE_OF_BIRTH': 1, 'PHONE': 1, 'IP': 1, 'NAME': 1}

a web page ends with:       Written by Jonas Weber. Questions? Write to jonas.weber@example.org or call 030 5550177.
after the scrub:            Written by Jonas Weber. Questions? Write to <EMAIL> or call <PHONE>.
counts: {'EMAIL': 1, 'PHONE': 1} - the author's name is still there, because no list and no pattern covers it
```

```text
$ uv run python -m demos.d06_tokenize_and_shard
cleaned collections: 30 web pages and 53 clinic notes
tokenizer: 1024 pieces + the end-of-text id 1024; largest id 1024, below 65,536, so each id takes 2 bytes (uint16)

web: 30 documents, 2,673 words -> 4,470 tokens (1.67 per word)
  web_000.bin: 4,096 tokens, 8,192 bytes (= 2 x 4,096), sha256 174ad5b1ca3f...
  web_001.bin: 374 tokens, 748 bytes (= 2 x 374), sha256 cef37ff1f180...
  round trip: the ids read back are identical (4,470 ids)
  tokenizing the text again took 7.0 ms; reading the shards took 0.21 ms

clinical: 53 documents, 1,883 words -> 2,949 tokens (1.57 per word)
  clinical_000.bin: 2,949 tokens, 5,898 bytes (= 2 x 2,949), sha256 e57a570c848d...
  round trip: the ids read back are identical (2,949 ids)
  tokenizing the text again took 2.1 ms; reading the shards took 0.18 ms

mapped web_000.bin without copying: 4,096 ids, first five [294, 736, 45, 686, 278]

one training batch (block size 8, batch size 2):
  inputs  [697, 993, 277, 293, 263, 538, 288, 263]
  targets [993, 277, 293, 263, 538, 288, 263, 896]   (every target is the id after its input)
  inputs  [103, 110, 270, 46, 661, 63, 662, 286]
  targets [110, 270, 46, 661, 63, 662, 286, 262]   (every target is the id after its input)

100 batches with weights web 0.8 and clinical 0.2 came from: web 86, clinical 14
all shards: 14,838 bytes; as 8-byte whole numbers they would take 59,352 bytes (4 times more)
```

```text
$ uv run python -m demos.d07_data_budget
our model: 50,000,000 parameters x 20 tokens per parameter = 1,000,000,000 tokens
token files, 2 bytes per id: 2.0 GB; with 8 bytes per id: 8.0 GB
shards of 100,000,000 tokens: 10
a 10-billion-token sample holds 10 times that: we would use 10% of it

vocabulary size decides the width of an id:
  our lab tokenizer     1,025 ids -> 2 bytes each
  GPT-2                50,257 ids -> 2 bytes each
  Llama 3             128,256 ids -> 4 bytes each

tokens per parameter in published runs:
  Chinchilla (2022)                                 70 B parameters,   1.40 T tokens ->    20.0 tokens per parameter
  Gopher (2021)                                    280 B parameters,   0.30 T tokens ->     1.1 tokens per parameter
  GPT-3 (2020)                                     175 B parameters,   0.30 T tokens ->     1.7 tokens per parameter
  Llama 3 8B (2024, 'more than 15 trillion')         8 B parameters,  15.00 T tokens ->  1875.0 tokens per parameter
```

```text
$ uv run python -m demos.d08_clinical_stream
60 notes, between 36 and 45 words each

minimum 50 words:
  language ID                   60 ->  60
  line rules + quality filter   60 ->   0
  de-duplication                 0 ->   0
  PII scrub                      0 ->   0

minimum 20 words:
  language ID                   60 ->  60
  line rules + quality filter   60 ->  60
  de-duplication                60 ->  53
  PII scrub                     53 ->  53

scrub on the 53 notes that stay: {'EMAIL': 53, 'ID': 53, 'DATE_OF_BIRTH': 53, 'PHONE': 53, 'NAME': 53}

before: Patient Greta Engel (born 18 November 1954, record MRN-852460) called on 1 November 2026 about trouble sleeping for three weeks. Contact: greta.engel@example.org or +49 30 5557973. The nurse booked a visit and asked the patient to bring a list of current medicines.
after:  Patient <NAME> (born <DATE_OF_BIRTH>, record <ID>) called on 1 November 2026 about trouble sleeping for three weeks. Contact: <EMAIL> or <PHONE>. The nurse booked a visit and asked the patient to bring a list of current medicines.
```

```text
$ uv run python budget.py --params 50e6
model: 50,000,000 parameters, vocabulary 50,257 pieces
tokens for the run: 20 x 50,000,000 = 1,000,000,000
each id takes 2 bytes (uint16), so the token files take 2.0 GB
if every id used 8 bytes the files would take 8.0 GB
shards of 100,000,000 tokens: 10
```

```text
$ uv run pytest -v
...
============================== 30 passed in 0.20s ==============================
```

Timings depend on your computer. The rest repeats exactly: the funnel, the Jaccard and MinHash numbers, the token counts and the byte counts are arithmetic on fixed data with fixed seeds. The two timing lines in demo 6 (tokenizing again took 7.0 ms; reading the shards took 0.21 ms) change from run to run, but reading the shards stays far faster than tokenizing again, here by about 33 times.

### What `worked_examples.py` reproduces

The video calculates small numbers by hand. `worked_examples.py` prints exactly those numbers using only the standard library and needs no download:

```text
1. LANGUAGE ID: share of common-word hits
   an English page: 12 English and 1 German hits -> share 12/13 = 0.923 -> keep (cut-off 0.65)
   a mixed page: 5 English and 4 German hits -> share 5/9 = 0.556 -> drop (cut-off 0.65)

2. QUALITY FILTER: symbol-to-word ratio
   6 hash tags and ellipses in 200 words -> 6/200 = 0.03 -> keep (limit 0.10)
   30 hash tags and ellipses in 200 words -> 30/200 = 0.15 -> drop (limit 0.10)

3. SHINGLES AND JACCARD
   8 words -> 6 shingles in A and 6 in B
   shared: 4   different in total: 8   Jaccard = 4/8 = 0.5

4. MINHASH WITH FOUR HASH FUNCTIONS
   h1(x) = (3x + 1) mod 11: minimum over A = 2, over B = 0
   h2(x) = (5x + 2) mod 11: minimum over A = 0, over B = 0
   h3(x) = (7x + 3) mod 11: minimum over A = 1, over B = 2
   h4(x) = (2x + 5) mod 11: minimum over A = 0, over B = 0
   signature A = (2, 0, 1, 0), signature B = (0, 0, 2, 0): 2 of 4 places agree -> estimate 0.5

5. LSH: chance that two documents become candidates
   Jaccard 0.5: s^8 = 0.003906; (1 - s^8)^16 = 0.9393; chance = 0.0607
   Jaccard 0.9: s^8 = 0.4305; (1 - s^8)^16 = 0.000123; chance = 0.9999
   the curve rises steeply near (1/16)^(1/8) = 0.707

6. HOW MUCH DATA? 20 tokens for every parameter
   50,000,000 parameters x 20 = 1,000,000,000 tokens
   2 bytes per id: 2,000,000,000 bytes = 2 GB;   8 bytes per id: 8 GB
   shards of 100,000,000 tokens: 10; each shard takes 200 MB
   check: Chinchilla had 70 billion parameters: 70e9 x 20 = 1.4 trillion tokens (the paper used about 1.4 trillion)
   Llama 3 8B: about 15 trillion tokens / 8 billion parameters = 1,875 tokens per parameter

7. WIDTH OF AN ID
   2^16 = 65,536
   our lab tokenizer: 1,025 ids -> fits in 2 bytes
   GPT-2: 50,257 ids -> fits in 2 bytes
   Llama 3: 128,256 ids -> needs 4 bytes
```

## Honest notes

- **The web crawl is invented.** The 76 pages are written by `make_corpus.py` to contain what a real crawl contains, in small amounts, so every station has something to do. The funnel (76 -> 62 -> 48 -> 30 -> 30) describes this collection; a real crawl loses a different share, which only a funnel on that crawl can show. Real pipelines work on billions of pages.
- **The clinic notes are invented.** All 60 notes and all names, dates, record numbers, phone numbers and e-mail addresses in them are made up. Exercises like this one use only invented text.
- **The language detector is a teaching tool.** It counts very common words, which is easy to read in a minute. FineWeb uses a trained fastText model with the same cut-off of 0.65.
- **A pattern finds what has a shape.** E-mail addresses, phone numbers, record numbers, birth dates and public IP addresses have shapes, and the scrub finds them. A private IP address stays on purpose, and years stay. The name of an author stays unless it is on the list you give (demo 5 shows this on a web page), so a real pipeline combines patterns, lists and checks by people.
- **Two rules need a setting for short text.** The minimum of 50 words removes all 60 clinic notes (they have 36 to 45 words each). With a minimum of 20 words, 53 notes stay: 4 exact copies and 3 near copies are removed. Choose the settings for the data you have.
- **Min hash gives an estimate.** The estimate for the 8 near-copy pairs differs from the exact Jaccard number by 0.033 at most and by 0.013 on average. With 128 hash functions the by-hand pair gives 0.461 instead of 0.5. More hash functions bring the estimate closer.
- **The tokenizer is small.** It has 1,024 pieces and an end-of-text id (1,025 ids), so each id fits in 2 bytes. Vocabularies above 65,536 ids need 4 bytes, which doubles the files (the table in demo 7 shows GPT-2 at 50,257 ids and Llama 3 at 128,256 ids).
- **The size rule is a rule of thumb.** About 20 tokens for every parameter comes from the Chinchilla paper (2022) for a compute-balanced run. Many recent models train on far more tokens (Llama 3 8B: about 1,875 tokens for every parameter), because a model that is used many times is cheaper to run when it is smaller and has read more.
- **FineWeb, FineWeb-Edu and TinyStories are described, not run.** The video names their recipes and licences from their public documentation. `fetch_fineweb_edu.py` shows how to read a small sample; it is not part of the recorded run.
- **Licences and privacy law are orientation only.** The video names the duties that come with data (dataset licences, copyright, the EU A I Act and G D P R). It is not legal advice; check the rules that apply to your data with an expert.
