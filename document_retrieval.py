"""Document retrieval using TF, TF-IDF and cosine similarity."""
import csv
import math
import re
from pathlib import Path

FOLDER = Path(__file__).resolve().parent


def load_documents(path=FOLDER / "documents.csv"):
    """Read the input documents from a CSV file with columns id,text."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {row["id"]: row["text"] for row in csv.DictReader(f)}


def load_queries(path=FOLDER / "queries.txt"):
    """Read one query per line, skipping blank lines."""
    with open(path, encoding="utf-8-sig") as f:
        return [line.strip() for line in f if line.strip()]


STOPWORDS = {"a", "an", "and", "the", "is", "was", "on", "from", "had", "while"}


def preprocess(text):
    """Lowercase, keep only letters, and remove stopwords."""
    words = re.findall(r"[a-z]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


def tf_vector(words, vocabulary):
    """Count how often each vocabulary word appears."""
    return [words.count(term) for term in vocabulary]


def compute_idf(tokenized_docs, vocabulary):
    """idf = ln(N / df). Rarer words get a higher value."""
    n = len(tokenized_docs)
    idf = []
    for term in vocabulary:
        df = sum(1 for words in tokenized_docs.values() if term in words)
        idf.append(math.log(n / df))
    return idf


def tfidf_vector(tf, idf):
    return [t * i for t, i in zip(tf, idf)]


def cosine_similarity(a, b):
    """Return 0.0 for a zero vector to avoid dividing by zero."""
    dot = sum(x * y for x, y in zip(a, b))
    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(y * y for y in b))
    if length_a == 0 or length_b == 0:
        return 0.0
    return dot / (length_a * length_b)


def rank(query_vector, doc_vectors):
    """Sort documents from most to least similar."""
    scores = [(name, cosine_similarity(query_vector, vec))
              for name, vec in doc_vectors.items()]
    return sorted(scores, key=lambda pair: pair[1], reverse=True)


def print_ranking(title, ranking):
    print(f"  {title}:")
    if all(score == 0 for _, score in ranking):
        print("    No matching documents.")
        return
    for position, (name, score) in enumerate(ranking, start=1):
        print(f"    {position}. {name}  {score:.4f}")


def main():
    documents = load_documents()
    queries = load_queries()
    tokenized = {name: preprocess(text) for name, text in documents.items()}

    # Shared vocabulary built from the documents
    vocabulary = sorted({w for words in tokenized.values() for w in words})
    idf = compute_idf(tokenized, vocabulary)

    tf_docs = {n: tf_vector(w, vocabulary) for n, w in tokenized.items()}
    tfidf_docs = {n: tfidf_vector(v, idf) for n, v in tf_docs.items()}

    print(f"Vocabulary ({len(vocabulary)} terms): {', '.join(vocabulary)}\n")

    print("Document-term matrix (TF vectors):")
    for name, vector in tf_docs.items():
        print(f"  {name}: {vector}")

    print("\nTF-IDF vectors:")
    for name, vector in tfidf_docs.items():
        print(f"  {name}: {[round(x, 2) for x in vector]}")

    for query in queries:
        query_tf = tf_vector(preprocess(query), vocabulary)
        query_tfidf = tfidf_vector(query_tf, idf)

        print(f"\nQuery: '{query}'")
        print_ranking("TF ranking", rank(query_tf, tf_docs))
        print_ranking("TF-IDF ranking", rank(query_tfidf, tfidf_docs))


if __name__ == "__main__":
    main()
