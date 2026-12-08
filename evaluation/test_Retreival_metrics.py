from retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    ndcg_at_k
)

# Simulated retrieval results
retrieved_ids = [
    "chunk_A",
    "chunk_B",
    "chunk_C",
    "chunk_D",
    "chunk_F"
]

# Ground-truth relevant chunks
relevant_ids = [
    "chunk_A",
    "chunk_C",
    "chunk_E"
]

# Graded relevance for NDCG
relevance_scores = {
    "chunk_A": 3,
    "chunk_C": 2,
    "chunk_E": 1
}

print("Precision@5:", precision_at_k(retrieved_ids, relevant_ids))
print("Recall@5:", recall_at_k(retrieved_ids, relevant_ids))
print("MRR:", reciprocal_rank(retrieved_ids, relevant_ids))
print("NDCG@5:", ndcg_at_k(retrieved_ids, relevance_scores))
