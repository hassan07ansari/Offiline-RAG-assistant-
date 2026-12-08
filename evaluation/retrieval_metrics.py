def precision_at_k(retrieved_ids, relevant_ids, k=5):
    """
    Measures how many of the top-k retrieved chunks are relevant.
    """
    if k <= 0:
        raise ValueError("k must be greater than 0")

    if not relevant_ids:
        return 0.0

    top_k = retrieved_ids[:k]
    relevant_retrieved = sum(
        1 for chunk_id in top_k if chunk_id in relevant_ids
    )

    return relevant_retrieved / k


def recall_at_k(retrieved_ids, relevant_ids, k=5):
    """
    Measures how many known relevant chunks were retrieved in top-k.
    """
    if not relevant_ids:
        return 0.0

    top_k = retrieved_ids[:k]
    relevant_retrieved = sum(
        1 for chunk_id in top_k if chunk_id in relevant_ids
    )

    return relevant_retrieved / len(relevant_ids)


def reciprocal_rank(retrieved_ids, relevant_ids):
    """
    Measures the rank of the first relevant retrieved chunk.
    """
    if not relevant_ids:
        return 0.0

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1 / rank

    return 0.0


def ndcg_at_k(retrieved_ids, relevance_scores, k=5):
    """
    Measures ranking quality using graded relevance scores.

    relevance_scores example:
    {
        "chunk_A": 3,
        "chunk_C": 2,
        "chunk_E": 1
    }
    """
    import math

    if k <= 0:
        raise ValueError("k must be greater than 0")

    def dcg(scores):
        return sum(
            (2 ** score - 1) / math.log2(rank + 1)
            for rank, score in enumerate(scores, start=1)
        )

    actual_scores = [
        relevance_scores.get(chunk_id, 0)
        for chunk_id in retrieved_ids[:k]
    ]

    ideal_scores = sorted(
        relevance_scores.values(), reverse=True
    )[:k]

    actual_dcg = dcg(actual_scores)
    ideal_dcg = dcg(ideal_scores)

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg
