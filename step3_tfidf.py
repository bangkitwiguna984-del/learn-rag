import math
import re
from collections import Counter
from chunking import load_documents, chunk_document, STOPWORDS

# Tokenizer


def tokenize(text):
    """'How many days of Leave?' --> ['many', 'days', 'leave']"""
    return [w for w in re.findall(r"[a-z0-9]+",
                                  text.lower()) if w not in STOPWORDS]


# Build the index (done once only)
chunks = [c for d in load_documents() for c in chunk_document(d)]
tokenized = [tokenize(c["text"]) for c in chunks]

# Vocabulary: every unique word gets a fixed position in the vector
vocab = sorted({w for toks in tokenized for w in toks})
index = {w: i for i, w in enumerate(vocab)}

# IDF for each word
N = len(chunks)
df = Counter(w for toks in tokenized for w in set(toks))
idf = {w: math.log((N+1) / (df[w] + 1)) + 1 for w in vocab}

# Turn the list of words into a TF-IDF vector


def tfidf_vector(tokens):
    vec = [0.0] * len(vocab)
    for word, count in Counter(tokens).items():
        if word in index:
            tf = count / len(tokens)
            vec[index[word]] = tf * idf[word]
    return vec

# Math helpers


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cosine(a, b):
    na, nb = math.sqrt(dot(a, a)), math.sqrt(dot(b, b))
    return 0.0 if na == 0 or nb == 0 else dot(a, b) / (na * nb)


# Index all chunks once, then search
chunk_vectors = [tfidf_vector(t) for t in tokenized]


def search(query, k=3):
    q = tfidf_vector(tokenize(query))
    scored = [(cosine(q, v), c) for v, c in zip(chunk_vectors, chunks)]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k]

# An explain() helper to see the math


def explain(query, chunk_number):
    """Print the word-by-word math behind one score."""
    q = tfidf_vector(tokenize(query))
    c = chunk_vectors[chunk_number]
    print(
        f"\nWhy does chunk {chunk_number} ({chunks[chunk_number]['section']}) match '{query}'?")
    print(
        f"  {'word':<10} {'df':>3} {'idf':>6} {'query':>7} {'chunk':>7} {'product':>8}")
    for word in tokenize(query):
        if word not in index:
            print(f"  {word:<10}  -- not in vocabulary, ignored")
            continue
        i = index[word]
        print(
            f"  {word:<10} {df[word]:>3} {idf[word]:>6.3f} {q[i]:>7.4f} {c[i]:>7.4f} {q[i]*c[i]:>8.4f}")
    print(f"  dot={dot(q, c):.4f}  |q|={math.sqrt(dot(q, q)):.4f}  "
          f"|c|={math.sqrt(dot(c, c)):.4f}  cosine={cosine(q, c):.3f}")


# Demo
if __name__ == "__main__":
    print(f"{len(chunks)} chunks, vocabulary of {len(vocab)} words "
          f"→ every vector has {len(vocab)} numbers")
    nonzero = sum(1 for x in chunk_vectors[0] if x)
    print(f"Chunk 0 has only {nonzero} non-zero numbers → a 'sparse' vector\n")

    by_idf = sorted(idf.items(), key=lambda x: x[1])
    print("Most common words (low IDF):", [
          (w, round(s, 2)) for w, s in by_idf[:5]])
    print("Rarest words (high IDF):    ", [
          (w, round(s, 2)) for w, s in by_idf[-5:]], "\n")

    for q in ["How many days of annual leave do I get?",
              "How long is the cold brew steeped?",
              "What should I do if my computer gets stolen?"]:
        print(f"Q: {q}")
        print(f"   tokens: {tokenize(q)}")
        for score, c in search(q):
            print(f"   {score:.3f}  {c['source']} > {c['section']}")
        print()

    best = chunks.index(
        search("How many days of annual leave do I get?")[0][1])
    explain("How many days of annual leave do I get?", best)
