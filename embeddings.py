import json
import numpy as np
from config import AWS_REGION, EMBED_PROVIDER, EMBED_MODEL, LOCAL_EMBED_MODEL, EMBED_DIM
from chunking import load_documents, chunk_document


# Load only the provider we're using
if EMBED_PROVIDER == "bedrock":
    import boto3
    bedrock = boto3.client("bedrock-runtime", region_name=AWS_REGION)
else:
    from sentence_transformers import SentenceTransformer
    local_model = SentenceTransformer(LOCAL_EMBED_MODEL, local_files_only=True)


# Embed one text


def embed_one_bedrock(text):
    body = {"inputText": text,
            "dimension": EMBED_DIM,
            "normalize": True}
    response = bedrock.invoke_model(
        modelId=EMBED_MODEL,
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json",
    )
    payload = json.loads(response["body"].read())
    return np.array(payload["embedding"], dtype=np.float32)

# Embed many texts


def embed(texts):
    if EMBED_MODEL == "bedrock":
        return np.vstack([embed_one_bedrock(t) for t in texts])
    vectors = local_model.encode(texts, normalize_embeddings=True)
    return vectors.astype(np.float32)


# First demo (look at the numbers)
if __name__ == "__main__":
    sentences = [
        "My laptop was stolen at the airport.",
        "I lost my computer on the train.",
        "How do I order a palm sugar latte?",
        "What drinks do you sell?",
    ]
    E = embed(sentences)
    print("shape:", E.shape)
    print("first 8 numbers of sentence 0:", np.round(E[0][:8], 3))
    print("vector lengths:", np.round(np.linalg.norm(E, axis=1), 3))

# Second demo (similarity between all pairs)
    print("\nSimilarity matrix (E @ E.T):")
    sims = E @ E.T
    for i, s in enumerate(sentences):
        print(f"{s[:35]:<35}", " ".join(f"{x:.2f}" for x in sims[i]))

# Third demo (redo Step 3's failed search)
    chunks = [c for d in load_documents() for c in chunk_document(d)]
    C = embed([c["text"] for c in chunks])
    q = embed(["What should I do if my computer gets stolen?"])[0]
    scores = C @ q
    print("\nSemantic search: 'What should I do if my computer gets stolen?")
    for i in np.argsort(-scores)[:3]:
        print(
            f" {scores[i]:.3f} {chunks[i]['source']} > {chunks[i]['section']}")
