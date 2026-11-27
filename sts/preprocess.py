"""One linguistic analysis per sentence: tokens, lemmas, POS, dependencies, entities."""

from dataclasses import dataclass

SPACY_MODEL = "en_core_web_sm"

CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}
SUBJECT_DEPS = {"nsubj", "nsubjpass", "csubj", "csubjpass"}
OBJECT_DEPS = {"dobj", "obj", "iobj", "pobj", "attr", "dative", "oprd"}
WORDNET_POS = {"NOUN": "n", "PROPN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}

_NLP = None
_NLTK_READY = False


def load_spacy():
    global _NLP
    if _NLP is None:
        import spacy

        _NLP = spacy.load(SPACY_MODEL)
    return _NLP


NLTK_PACKAGES = ["wordnet", "omw-1.4", "wordnet_ic"]


def ensure_nltk():
    """Download the WordNet resources used by the knowledge based features."""
    global _NLTK_READY
    if _NLTK_READY:
        return
    import nltk

    missing = []
    for package in NLTK_PACKAGES:
        try:
            nltk.data.find(f"corpora/{package}")
        except LookupError:
            if not nltk.download(package, quiet=True):
                missing.append(package)
    if missing:
        raise RuntimeError(
            f"Could not download the NLTK data: {', '.join(missing)}. "
            f"Download it manually with: python -c \"import nltk; "
            f"[nltk.download(p) for p in {NLTK_PACKAGES}]\", "
            "or set NLTK_DATA to a writable directory."
        )
    _NLTK_READY = True


@dataclass(frozen=True)
class Sentence:
    """Everything the feature functions need from one sentence."""

    tokens: tuple
    lemmas: tuple
    content: tuple
    content_tagged: tuple
    pos: tuple
    dep_rels: tuple
    dep_triples: frozenset
    dep_pairs: frozenset
    root: str
    subjects: frozenset
    objects: frozenset
    nouns: frozenset
    verbs: frozenset
    adjectives: frozenset
    entities: frozenset
    numbers: frozenset
    depth: int
    negated: bool


def _depth(token, limit=50):
    """Distance to the root. spaCy marks the root by pointing at itself, compared by index."""
    steps = 0
    while token.head.i != token.i and steps < limit:
        token = token.head
        steps += 1
    return steps


def _analyse(doc):
    words = [tok for tok in doc if not tok.is_space and not tok.is_punct]
    content = [tok for tok in words if tok.pos_ in CONTENT_POS and not tok.is_stop]
    root = next((tok for tok in doc if tok.dep_ == "ROOT"), None)
    return Sentence(
        tokens=tuple(tok.lower_ for tok in words),
        lemmas=tuple(tok.lemma_.lower() for tok in words),
        content=tuple(tok.lemma_.lower() for tok in content),
        content_tagged=tuple((tok.lemma_.lower(), WORDNET_POS[tok.pos_]) for tok in content),
        pos=tuple(tok.pos_ for tok in words),
        dep_rels=tuple(tok.dep_ for tok in words),
        dep_triples=frozenset(
            (tok.dep_, tok.head.lemma_.lower(), tok.lemma_.lower()) for tok in words
        ),
        dep_pairs=frozenset((tok.head.lemma_.lower(), tok.lemma_.lower()) for tok in words),
        root=root.lemma_.lower() if root is not None else "",
        subjects=frozenset(tok.lemma_.lower() for tok in words if tok.dep_ in SUBJECT_DEPS),
        objects=frozenset(tok.lemma_.lower() for tok in words if tok.dep_ in OBJECT_DEPS),
        nouns=frozenset(tok.lemma_.lower() for tok in words if tok.pos_ in {"NOUN", "PROPN"}),
        verbs=frozenset(tok.lemma_.lower() for tok in words if tok.pos_ == "VERB"),
        adjectives=frozenset(tok.lemma_.lower() for tok in words if tok.pos_ in {"ADJ", "ADV"}),
        entities=frozenset(ent.text.lower() for ent in doc.ents),
        numbers=frozenset(tok.text for tok in doc if tok.like_num),
        depth=max((_depth(tok) for tok in words), default=0),
        negated=any(tok.dep_ == "neg" for tok in doc),
    )


def analyse_sentences(sentences, batch_size=256):
    """Analyse every distinct sentence once and return a {sentence: Sentence} map."""
    nlp = load_spacy()
    unique = sorted(set(sentences))
    docs = nlp.pipe(unique, batch_size=batch_size)
    return {text: _analyse(doc) for text, doc in zip(unique, docs)}
