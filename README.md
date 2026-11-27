# Semantic Textual Similarity, SemEval-2012 Task 6

Predicts how similar two sentences are (0 to 5) using lexical features, syntactic features, and both
combined, and scores each with Pearson correlation against the gold scores.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Running

```bash
python -m sts all        # run every step below, in order

python -m sts features   # extract and cache the features
python -m sts analyse    # drop useless features
python -m sts train      # train and evaluate the lexical, syntactic and combined models
python -m sts compare    # compare the best result with the 2012 leaderboard
```

Add `--force` to recompute the cached features. Results are written to `out/`.
