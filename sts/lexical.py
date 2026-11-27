"""Lexical features: string and n-gram overlap, IDF weighting, WordNet similarity."""

import math

from .preprocess import ensure_nltk

_SYNSETS = {}
_SIMILARITY = {}
_IC = None


def jaccard(left, right):
    """Zero when either side is empty, so the value always means "how much is shared"."""
    left, right = set(left), set(right)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def dice(left, right):
    left, right = set(left), set(right)
    if not left or not right:
        return 0.0
    return 2 * len(left & right) / (len(left) + len(right))


def sets_match(left, right):
    """Whether two sets are identical, including both being empty. Used for numbers."""
    return float(set(left) == set(right))


def containment(left, right):
    left, right = set(left), set(right)
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def ngrams(sequence, size):
    return {tuple(sequence[i : i + size]) for i in range(len(sequence) - size + 1)}


def char_ngrams(text, size):
    text = " ".join(text.lower().split())
    return {text[i : i + size] for i in range(len(text) - size + 1)}


def lcs_length(left, right):
    previous = [0] * (len(right) + 1)
    for item in left:
        current = [0]
        for index, other in enumerate(right):
            if item == other:
                current.append(previous[index] + 1)
            else:
                current.append(max(current[index], previous[index + 1]))
        previous = current
    return previous[-1]


def compute_idf(sentence_map, sentences):
    """IDF from the given sentences only, so no test labels are involved."""
    total = len(sentences)
    counts = {}
    for text in sentences:
        for lemma in set(sentence_map[text].lemmas):
            counts[lemma] = counts.get(lemma, 0) + 1
    idf = {lemma: math.log(total / count) for lemma, count in counts.items()}
    idf["__default__"] = math.log(total)
    return idf


def _idf(idf, lemma):
    return idf.get(lemma, idf["__default__"])


def weighted_overlap(left, right, idf):
    left, right = set(left), set(right)
    if not left or not right:
        return 0.0
    shared = sum(_idf(idf, lemma) for lemma in left & right)
    union = sum(_idf(idf, lemma) for lemma in left | right)
    return shared / union if union else 0.0


def weighted_cosine(left, right, idf):
    left, right = set(left), set(right)
    if not left or not right:
        return 0.0
    shared = sum(_idf(idf, lemma) ** 2 for lemma in left & right)
    norm_left = math.sqrt(sum(_idf(idf, lemma) ** 2 for lemma in left))
    norm_right = math.sqrt(sum(_idf(idf, lemma) ** 2 for lemma in right))
    return shared / (norm_left * norm_right) if norm_left and norm_right else 0.0


def _synset(lemma, pos):
    """Most frequent sense of a lemma, which is a cheap stand in for full disambiguation."""
    key = (lemma, pos)
    if key not in _SYNSETS:
        from nltk.corpus import wordnet

        found = wordnet.synsets(lemma, pos=pos) or wordnet.synsets(lemma)
        _SYNSETS[key] = found[0] if found else None
    return _SYNSETS[key]


def _information_content():
    global _IC
    if _IC is None:
        from nltk.corpus import wordnet_ic

        _IC = wordnet_ic.ic("ic-brown.dat")
    return _IC


def _word_similarity(left, right, measure):
    if left[0] == right[0]:
        return 1.0
    key = (left, right, measure) if left <= right else (right, left, measure)
    if key in _SIMILARITY:
        return _SIMILARITY[key]
    first, second = _synset(*left), _synset(*right)
    value = 0.0
    if first is not None and second is not None:
        try:
            if measure == "path":
                value = first.path_similarity(second) or 0.0
            elif measure == "wup":
                value = first.wup_similarity(second) or 0.0
            elif measure == "lin" and first.pos() == second.pos() and first.pos() in {"n", "v"}:
                value = first.lin_similarity(second, _information_content()) or 0.0
        except (ValueError, ZeroDivisionError):
            value = 0.0
    _SIMILARITY[key] = value
    return value


def wordnet_similarity(left, right, measure):
    """Best match average: every word is matched to its most similar counterpart.

    Known limitation: these measures score antonyms as similar, because WordNet puts opposites close
    together ("hot" and "cold" are both temperatures). An antonym penalty was tested and did not help.
    """
    if not left or not right:
        return 0.0

    def one_side(source, target):
        return sum(max(_word_similarity(word, other, measure) for other in target) for word in source)

    return (one_side(left, right) / len(left) + one_side(right, left) / len(right)) / 2


def features(first, second, idf):
    """All lexical features for one sentence pair."""
    ensure_nltk()
    length_first, length_second = len(first.tokens), len(second.tokens)
    longest = max(length_first, length_second, 1)
    return {
        "lex_jaccard_token": jaccard(first.tokens, second.tokens),
        "lex_jaccard_lemma": jaccard(first.lemmas, second.lemmas),
        "lex_jaccard_content": jaccard(first.content, second.content),
        "lex_dice_content": dice(first.content, second.content),
        "lex_containment": containment(first.content, second.content),
        "lex_idf_overlap": weighted_overlap(first.lemmas, second.lemmas, idf),
        "lex_idf_cosine": weighted_cosine(first.lemmas, second.lemmas, idf),
        "lex_bigram": jaccard(ngrams(first.lemmas, 2), ngrams(second.lemmas, 2)),
        "lex_trigram": jaccard(ngrams(first.lemmas, 3), ngrams(second.lemmas, 3)),
        "lex_char_fourgram": jaccard(
            char_ngrams(" ".join(first.tokens), 4), char_ngrams(" ".join(second.tokens), 4)
        ),
        "lex_lcs_ratio": lcs_length(first.lemmas, second.lemmas) / longest,
        "lex_length_ratio": min(length_first, length_second) / longest,
        "lex_length_diff": abs(length_first - length_second) / (length_first + length_second + 1),
        "lex_number_overlap": jaccard(first.numbers, second.numbers),
        "lex_number_match": sets_match(first.numbers, second.numbers),
        "lex_entity_overlap": jaccard(first.entities, second.entities),
        "lex_wordnet_path": wordnet_similarity(first.content_tagged, second.content_tagged, "path"),
        "lex_wordnet_wup": wordnet_similarity(first.content_tagged, second.content_tagged, "wup"),
        "lex_wordnet_lin": wordnet_similarity(first.content_tagged, second.content_tagged, "lin"),
    }
