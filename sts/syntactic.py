"""Syntactic features: POS distributions, dependency structure, and roles."""

from collections import Counter
import math

from .lexical import jaccard, ngrams


def _counter_cosine(left, right):
    left, right = Counter(left), Counter(right)
    if not left or not right:
        return 0.0
    shared = sum(left[key] * right[key] for key in left.keys() & right.keys())
    norm_left = math.sqrt(sum(value * value for value in left.values()))
    norm_right = math.sqrt(sum(value * value for value in right.values()))
    return shared / (norm_left * norm_right) if norm_left and norm_right else 0.0


def features(first, second):
    """All syntactic features for one sentence pair."""
    return {
        "syn_pos_jaccard": jaccard(first.pos, second.pos),
        "syn_pos_cosine": _counter_cosine(first.pos, second.pos),
        "syn_pos_bigram": jaccard(ngrams(first.pos, 2), ngrams(second.pos, 2)),
        "syn_dep_rel_cosine": _counter_cosine(first.dep_rels, second.dep_rels),
        "syn_dep_triple": jaccard(first.dep_triples, second.dep_triples),
        "syn_dep_pair": jaccard(first.dep_pairs, second.dep_pairs),
        "syn_root_match": float(bool(first.root) and first.root == second.root),
        "syn_subject_overlap": jaccard(first.subjects, second.subjects),
        "syn_object_overlap": jaccard(first.objects, second.objects),
        "syn_noun_overlap": jaccard(first.nouns, second.nouns),
        "syn_verb_overlap": jaccard(first.verbs, second.verbs),
        "syn_adjective_overlap": jaccard(first.adjectives, second.adjectives),
        "syn_depth_ratio": min(first.depth, second.depth) / max(first.depth, second.depth, 1),
        "syn_negation_match": float(first.negated == second.negated),
    }
