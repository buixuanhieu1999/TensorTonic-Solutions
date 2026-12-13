import numpy as np

def retrieve_top_k(query_embedding, chunks, k):
    """
    Returns: ranked copies of the k most similar chunk records with scores
    """
    results = []

    query_magnitude = np.linalg.norm(query_embedding)

    for chunk in chunks:
        embedding = chunk["embedding"]

        dot = np.dot(query_embedding, embedding)

        embedding_magnitude = np.linalg.norm(embedding)

        denominator = query_magnitude * embedding_magnitude

        cosine = dot / max(denominator, 1e-12)

        result = chunk.copy()
        result["score"] = float(cosine)

        results.append(result)

    results.sort(key=lambda x: x["score"], reverse=True)

    return results[:k]