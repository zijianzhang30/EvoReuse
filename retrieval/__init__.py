"""Search metadata, then inspect one verified skill on demand."""


def search_skills(snapshot, query, limit=5):
    from EvoReuse.skills.library import Snapshot

    if not isinstance(snapshot, Snapshot):
        raise TypeError('Evaluation retrieval requires a verified snapshot')
    return tuple(item.as_dict() for item in snapshot.search(query, limit))


def inspect_skill(snapshot, skill_id):
    from EvoReuse.skills.library import Snapshot

    if not isinstance(snapshot, Snapshot):
        raise TypeError('Evaluation retrieval requires a verified snapshot')
    return snapshot.get(skill_id)


__all__ = ['search_skills', 'inspect_skill']
