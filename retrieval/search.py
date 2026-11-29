"""Bounded lexical search that reads skill summaries only."""

import re


WORD = re.compile(r'[^\W_]+', re.UNICODE)


def _terms(text):
    return set(WORD.findall(text.casefold()))


def rank_skills(skills, query, limit=5):
    if not isinstance(query, str) or len(query) > 256 or not query.strip():
        raise ValueError('Skill search needs a nonempty query of at most 256 characters')
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError('Skill search limit must be between 1 and 20')
    requested = _terms(query)
    matches = []
    for item in skills:
        identity = _terms(' '.join((item.skill_id, *item.tags)))
        description = _terms(item.description)
        score = 3 * len(requested & identity) + len(requested & description)
        if score:
            matches.append((-score, item.skill_id, item))
    return tuple(item for _, _, item in sorted(matches)[:limit])
