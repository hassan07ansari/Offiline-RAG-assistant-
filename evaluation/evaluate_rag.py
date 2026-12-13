import requests
import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from vector_store import collection_v2

# Add project root so Python can find hybrid_search.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from hybrid_search import (
    hybrid_search,
    load_or_build_bm25_index
)


def load_questions():
    questions_path = Path(__file__).parent / "questions.json"

    if not questions_path.exists():
        raise FileNotFoundError(
            f"Questions file not found: {questions_path}"
        )

    with open(questions_path, "r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list):
        raise ValueError("questions.json must contain a list.")

    required_fields = [
        "id",
        "question",
        "ground_truth",
        "answerable",
        "source_evidence"
    ]

    question_ids = []

    for question in questions:
        for field in required_fields:
            if field not in question:
                raise ValueError(
                    f"Missing field '{field}' in question: {question}"
                )

        question_ids.append(question["id"])

    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Duplicate question IDs found.")

    return questions


def load_retrieval_results():

    results_path = (
        Path(__file__).parent / "results" / "retrieval_results.json"
    )

    if not results_path.exists():
        raise FileNotFoundError(
            f"Retrieval results not found: {results_path}"
        )

    with open(results_path, "r", encoding="utf-8") as file:
        results = json.load(file)

    if not isinstance(results, list):
        raise ValueError("Retrieval results must contain a list.")

    return results


def judge_chunk_relevance(question, ground_truth, chunk_text):

    prompt = f"""
/no_think

You are evaluating retrieved engineering-document evidence.

Question: {question}

Expected answer: {ground_truth}

Retrieved chunk:
{chunk_text}

Judge whether this chunk directly supports the expected answer.

STRICT RULES:
1. Check document revision carefully. If the question asks Rev B
   but the chunk only describes Rev A, mark it 0.
2. Similar or close numerical values are NOT relevant.
3. Mark 1 only when the chunk provides direct supporting evidence.
4. A chunk explicitly describing a revision change may be relevant
   if it establishes the requested revision's value.
5. Do not use outside knowledge.

Return only valid JSON:
{{"relevant": 1, "reason": "short explanation"}}

Use 1 for relevant and 0 for irrelevant.
"""

    # Allow one retry if the response is invalid
    for attempt in range(2):

        try:
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "qwen3:4b-instruct",
                    "prompt": prompt,
                    "stream": False,
                    "format": "json",
                    "keep_alive": "10m",
                    "options": {
                        "temperature": 0,
                        "num_predict": 150
                    }
                },
                timeout=600
            )

            response.raise_for_status()

            result = json.loads(response.json()["response"])

            if result.get("relevant") not in [0, 1]:
                raise ValueError("Invalid relevance value")

            if not isinstance(result.get("reason"), str):
                raise ValueError("Missing or invalid reason")

            return result

        except (json.JSONDecodeError, ValueError, KeyError, TypeError) as error:

            print(
                f"Invalid response from Qwen "
                f"(attempt {attempt + 1}/2): {error}"
            )

        except requests.exceptions.RequestException as error:

            print(f"Ollama request failed: {error}")
            break

    # Do not treat failed judgements as irrelevant
    return {
        "relevant": None,
        "reason": "Evaluation failed - requires retry"
    }


def run_retrieval_evaluation(questions):

    print("\nBuilding/loading BM25 index...")
    bm25, bm25_records = load_or_build_bm25_index()

    all_results = []

    for question in questions:

        question_id = question["id"]
        query = question["question"]

        print(f"\nRetrieving for {question_id}: {query}")

        results = hybrid_search(
            query=query,
            bm25=bm25,
            bm25_records=bm25_records,
            top_k=5
        )

        retrieved_chunks = []

        for result in results:
            retrieved_chunks.append({
                "chunk_id": result["id"],
                "text": result["text"],
                "metadata": result["metadata"],
                "rrf_score": float(result["rrf_score"]),
                "semantic_distance": (
                    float(result["semantic_distance"])
                    if result["semantic_distance"] is not None
                    else None
                ),
                "bm25_score": float(result["bm25_score"])
            })

        all_results.append({
            "question_id": question_id,
            "question": query,
            "retrieved_chunks": retrieved_chunks
        })

        print("Retrieved chunks:", len(retrieved_chunks))

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    output_path = results_dir / "retrieval_results.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 50)
    print("RETRIEVAL COMPLETED")
    print("=" * 50)
    print("Questions processed:", len(all_results))
    print("Results saved to:", output_path)



def find_relevant_chunks(source_evidence):

    all_chunks = collection_v2.get(
        include=["documents", "metadatas"]
    )

    relevant_ids = []

    # Split multiple evidence references
    evidence_references = source_evidence.split(";")

    for evidence in evidence_references:

        evidence = evidence.strip()

        # Handle document + section references
        if ", Section " in evidence:

            evidence_parts = evidence.split(", Section ", 1)

            source_file = evidence_parts[0].strip()
            section = evidence_parts[1].strip()

            for chunk_id, metadata in zip(
                all_chunks["ids"],
                all_chunks["metadatas"]
            ):

                if (
                    metadata.get("source_file") == source_file
                    and metadata.get("section", "").startswith(section)
                ):
                    if chunk_id not in relevant_ids:
                        relevant_ids.append(chunk_id)

        # Handle document + page references
        elif ", Page " in evidence:

            evidence_parts = evidence.split(", Page ", 1)

            source_file = evidence_parts[0].strip()
            page = evidence_parts[1].strip()

            for chunk_id, metadata in zip(
                all_chunks["ids"],
                all_chunks["metadatas"]
            ):

                if (
                    metadata.get("source_file") == source_file
                    and str(metadata.get("page_number", "")) == page
                ):
                    if chunk_id not in relevant_ids:
                        relevant_ids.append(chunk_id)

    print("\nTotal relevant chunks:", len(relevant_ids))

    for chunk_id in relevant_ids:
        print("Matched chunk:", chunk_id)

        print("\n========== MATCHED CHUNK CONTENT ==========")

    for chunk_id, document in zip(
        all_chunks["ids"],
        all_chunks["documents"]
    ):
        if chunk_id in relevant_ids:
            print("\nChunk ID:", chunk_id)
            print("Content:", document)

    return relevant_ids



if __name__ == "__main__":

    questions = load_questions()
    retrieval_results = load_retrieval_results()

    question = questions[1]
    retrieved = retrieval_results[1]

    if len(questions) != len(retrieval_results):
        raise ValueError("Question and retrieval result counts do not match.")

    if question["id"] != retrieved["question_id"]:
        raise ValueError("Question IDs do not match.")


    print("\nQuestion:", question["question"])
    print("Expected answer:", question["ground_truth"])

    relevant_ids = find_relevant_chunks(
    question["source_evidence"]
    )

    print("\nTotal relevant chunks in database:", len(relevant_ids))

    print("\n========== QUESTION EVIDENCE ==========")

    for question in questions:
        print(
            question["id"],
            "| Answerable:", question["answerable"],
            "| Evidence:", question["source_evidence"]
        )

    for chunk_id in relevant_ids:
        print(chunk_id)

    for index, chunk in enumerate(
        retrieved["retrieved_chunks"], start=1
    ):

        judgement = judge_chunk_relevance(
            question=question["question"],
            ground_truth=question["ground_truth"],
            chunk_text=chunk["text"]
        )

        print(f"\nChunk {index}")
        print("Chunk ID:", chunk["chunk_id"])
        print("Metadata:", chunk["metadata"])
        print("Relevance:", judgement["relevant"])
        print("Reason:", judgement["reason"])
