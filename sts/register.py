"""Register features: what kind of text this pair is, not how similar the two sentences are.

They let one pooled model work out for itself that captions and parliament transcripts behave
differently, without being told which domain a pair came from.
"""

from .lexical import _idf


def _ratio(tags, wanted):
    return sum(tag in wanted for tag in tags) / len(tags) if tags else 0.0


def features(first, second, idf):
    tokens = first.tokens + second.tokens
    lemmas = first.lemmas + second.lemmas
    tags = first.pos + second.pos
    content = first.content + second.content
    return {
        "reg_mean_idf": sum(_idf(idf, lemma) for lemma in lemmas) / len(lemmas) if lemmas else 0.0,
        "reg_mean_length": (len(first.tokens) + len(second.tokens)) / 2,
        "reg_mean_word_length": sum(len(token) for token in tokens) / len(tokens) if tokens else 0.0,
        "reg_content_ratio": len(content) / len(tokens) if tokens else 0.0,
        "reg_noun_ratio": _ratio(tags, {"NOUN"}),
        "reg_propn_ratio": _ratio(tags, {"PROPN"}),
        "reg_verb_ratio": _ratio(tags, {"VERB", "AUX"}),
        "reg_number_ratio": _ratio(tags, {"NUM"}),
    }
