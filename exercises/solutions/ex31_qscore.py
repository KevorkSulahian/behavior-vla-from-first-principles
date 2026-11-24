def q_score(episodes):
    """episodes: list of dict(task, satisfied, total) -> (q_score, binary_success),
    averaging per task first, then over tasks."""
    from collections import defaultdict
    per = defaultdict(list)
    for e in episodes:
        per[e['task']].append(e['satisfied'] / e['total'])
    q = sum(sum(v) / len(v) for v in per.values()) / len(per)
    b = sum(sum(x == 1.0 for x in v) / len(v) for v in per.values()) / len(per)
    return q, b
