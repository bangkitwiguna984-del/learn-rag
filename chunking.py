import re
from pathlib import Path
from config import DATA_DIR

# Commorn words that carry no meaning for search
STOPWORDS = set("""a an and are as at be by can do does for from get gets has have how i if in
is it its my of on or our should the their them then there this to was we what when where
which who will with you your""".split())


def load_documents(folder=DATA_DIR):
    docs = []
    for path in sorted(Path(folder).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        # first "#" in line = title
        m = re.search(r"^# (.+)$", text, flags=re.M)
        docs.append({"source": path.name,
                     "title": m.group(1).strip() if m else path.stem,
                     "text": text})
    return docs

# Approach 1: naive fixed-size chunks (to see why it's bad)


def chunk_fixed(text, size=300, overlap=50):
    """Cut every size characters, consecutive chunks share overlap characters"""
    chunks, step = [], size - overlap
    for start in range(0, len(text), step):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
    return chunks

# Approach 2: structure-aware chunks (what we'll use here)


def split_sections(text):
    """Return [(heading, body), ...] for each '##' section."""
    sections, heading, lines = [], "Introduction", []
    for line in text.splitlines():
        if line.startswith("## "):
            # a new section starts
            if lines:
                sections.append((heading, "\n".join(lines).strip()))
            heading, lines = line[3:].strip(), []
        elif line.startswith("# "):
            continue  # document title handled separately
        else:
            lines.append(line)
    if lines:
        sections.append((heading, "\n".join(lines).strip()))
    return [(h, b) for h, b in sections if b]


def split_sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def pack(pieces, max_chars, sep):
    """Greedily join pieces intro groups of at most max_chars"""
    groups, current = [], ""
    for p in pieces:
        candidate = f"{current}{sep}{p}" if current else p
        if len(candidate) <= max_chars:
            current = candidate  # if still fits, keep adding
        else:
            if current:
                groups.append(current)
            current = p  # start a new one
    if current:
        groups.append(current)
    return groups


def chunk_documents(doc, max_chars=500):
    chunks = []
    for heading, body in split_sections(doc["text"]):
        paragraphs = []
        for para in re.split(r"\n\s*\n", body):  # blank line = paragraph break
            para = para.strip()
            if not para:
                continue
            if len(para) <= max_chars:
                paragraphs.append(para)
            else:
                paragraphs.extend(pack(split_sentences(para), max_chars, " "))
        for group in pack(paragraphs, max_chars, "\n\n"):
            chunks.append({
                "source": doc["source"],
                "title": doc["title"],
                "section": heading,
                "index": len(chunks),
                "text": f"{doc['title']} > {heading}\n\n{group}",
            })
    return chunks


if __name__ == "__main__":
    docs = load_documents()
    print(f"Loaded {len(docs)} documents: {[d['source'] for d in docs]}\n")

    leave = next(d for d in docs if d["source"] == "leave_policy.md")
    print("--- Approach 1: fixed-size chunks (look at the ragged edges) ---")
    for c in chunk_fixed(leave["text"])[:3]:
        print(repr(c), "\n")

    print("--- Approach 2: structure-aware chunks ---")
    all_chunks = [c for d in docs for c in chunk_documents(d)]
    for c in all_chunks:
        print(
            f"[{c['source']} # {c['index']}]{len(c['text']):>3} chars | {c['section']}")
    print(f"\nTotal: {len(all_chunks)} chunks\n")

    print("--- One full chunk, exactly as it will be stored and searched ---")
    print(all_chunks[0]["text"])
