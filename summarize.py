import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from typing import List, Dict, Tuple, Optional
from retriever import load_vector_store
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.documents import Document
from langchain_core.callbacks import BaseCallbackHandler


# ── Models ────────────────────────────────────────────────────────────────────

embeddings = OllamaEmbeddings(model="mxbai-embed-large")
llm = OllamaLLM(model="llama3.2", temperature=0.3)


# ── Data loading ──────────────────────────────────────────────────────────────

def get_all_documents() -> Tuple[List[Document], np.ndarray]:
    """
    Load all documents AND their stored embeddings from Chroma.
    Reuses stored vectors instead of re-embedding from scratch.

    Returns:
        documents: list of LangChain Document objects
        vectors:   (N, D) float32 array of stored embeddings
    """
    vector_db = load_vector_store()
    result = vector_db.get(include=["documents", "metadatas", "embeddings"])

    if not result["documents"]:
        raise ValueError("Vector store is empty. Run ingestion first.")

    if result["embeddings"] is None or len(result["embeddings"]) == 0:
        raise ValueError(
            "Embeddings not stored in Chroma collection. "
            "Delete your vector store and rebuild."
        )

    print(f"  Documents: {len(result['documents'])}")
    print(f"  Embedding matrix: {len(result['embeddings'])} x {len(result['embeddings'][0])}")

    documents = [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(result["documents"], result["metadatas"])
    ]
    vectors = np.array(result["embeddings"], dtype=np.float32)
    return documents, vectors


# ── Clustering ────────────────────────────────────────────────────────────────

def cluster_embeddings(vectors: np.ndarray, n_clusters: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cluster normalised embeddings with KMeans.

    Returns:
        labels:    (N,) cluster assignment per document
        centroids: (n_clusters, D) centroid vectors
    """
    normed = normalize(vectors)          # cosine-friendly normalisation
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(normed)
    return labels, kmeans.cluster_centers_


# ── Representative selection ──────────────────────────────────────────────────

def get_centroid_representatives(
    documents: List[Document],
    vectors: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    top_k: int = 10,
) -> Dict[int, List[Document]]:
    """
    For each cluster pick the top_k documents whose embeddings are
    closest to the cluster centroid.  This is the core improvement over
    taking an arbitrary slice — the selected docs are the most
    *representative* of what the cluster is actually about.

    Returns:
        {cluster_id: [doc, ...]}
    """
    normed_vectors = normalize(vectors)

    cluster_representatives: Dict[int, List[Document]] = {}

    for cluster_id, centroid in enumerate(centroids):
        # Indices of every document belonging to this cluster
        member_indices = np.where(labels == cluster_id)[0]

        if len(member_indices) == 0:
            continue

        member_vectors = normed_vectors[member_indices]          # (M, D)
        normed_centroid = centroid / (np.linalg.norm(centroid) + 1e-10)

        # Cosine similarity = dot product after normalisation
        similarities = member_vectors @ normed_centroid           # (M,)

        # Pick top_k closest members
        k = min(top_k, len(member_indices))
        top_local_indices = np.argsort(similarities)[::-1][:k]
        top_global_indices = member_indices[top_local_indices]

        cluster_representatives[cluster_id] = [documents[i] for i in top_global_indices]

    return cluster_representatives


# ── Summarisation ─────────────────────────────────────────────────────────────

def summarize_cluster(docs: List[Document], cluster_id: int, callbacks: Optional[List[BaseCallbackHandler]] = None) -> str:
    """
    Summarise the representative documents for a single cluster.
    """
    combined_text = "\n\n---\n\n".join(doc.page_content for doc in docs)

    prompt = (
        "You are summarising a thematic section of a book.\n"
        "Based ONLY on the passages below, write a concise summary that covers:\n"
        "  • The key ideas or arguments\n"
        "  • Important events or turning points\n"
        "  • The main themes\n\n"
        "Keep the summary under 150 words.\n\n"
        f"PASSAGES (cluster {cluster_id}):\n"
        f"{combined_text}\n\n"
        "SUMMARY:"
    )

    config = {
        "callbacks": callbacks or [],
        "run_name": f"summarize_cluster_{cluster_id}",
    }

    return llm.invoke(prompt, config=config).strip()


# ── Full pipeline ─────────────────────────────────────────────────────────────

def generate_cluster_summaries(n_clusters: int = 12, top_k: int = 5, callbacks: Optional[List[BaseCallbackHandler]] = None) -> List[str]:
    """
    End-to-end pipeline:
      1. Load documents + stored embeddings from Chroma
      2. Cluster with KMeans
      3. Select centroid-closest representatives per cluster
      4. Summarise each cluster
      5. Return list of summary strings (one per cluster)

    Args:
        n_clusters: number of KMeans clusters
        top_k:      representative docs per cluster fed to the LLM

    Returns:
        List of cluster summary strings, index-aligned with cluster IDs.
    """
    print("Loading documents and embeddings from vector store...")
    documents, vectors = get_all_documents()
    print(f"  → {len(documents)} documents loaded.")

    if len(documents) < n_clusters:
        n_clusters = max(1, len(documents) // 2)
        print(f"  ↳ Reduced n_clusters to {n_clusters} (fewer docs than requested clusters).")

    print(f"Clustering into {n_clusters} groups...")
    labels, centroids = cluster_embeddings(vectors, n_clusters)
    print(f"Unique labels: {np.unique(labels)}")
    print(f"Label distribution: {np.bincount(labels)}")
    print(f"Centroids shape: {centroids.shape}")

    print("Selecting centroid-representative documents per cluster...")
    representatives = get_centroid_representatives(
        documents, vectors, labels, centroids, top_k=top_k
    )

    summaries: List[str] = []
    print(f"Representatives keys: {sorted(representatives.keys())}")
    print(f"Representatives counts: {[(k, len(v)) for k, v in representatives.items()]}")
    for cluster_id in sorted(representatives.keys()):
        cluster_nodes = representatives[cluster_id]
        print(f"  Summarising cluster {cluster_id:>2}  ({len(cluster_nodes)} representative nodes)...")
        try:
            summary = summarize_cluster(cluster_nodes, cluster_id)
            print(f"  ✓ Cluster {cluster_id} done: {summary[:50]}...")
            summaries.append(summary)
        except Exception as e:
            print(f"  ✗ Cluster {cluster_id} FAILED: {type(e).__name__}: {e}")
            summaries.append("")  

    print(f"\nDone. Generated {len(summaries)} cluster summaries.")
    return summaries


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    summaries = generate_cluster_summaries(n_clusters=12, top_k=5)
    print("\n── CLUSTER SUMMARIES ──\n")
    for i, s in enumerate(summaries):
        print(f"[Cluster {i}]\n{s}\n")