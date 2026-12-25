from embeddings import embed
from store import connect, keyword_search, vector_search, hybrid_search

# The test set
TEST_SET = [
    # same words as the documents
    ("How many days of annual leave do I get?",             "Annual leave"),
    ("What is the meal allowance for domestic travel?",     "Daily allowances"),
    ("How long must my password be?",                       "Passwords"),
    ("When do Senja Points expire?",                        "Senja Points"),
    ("How long is the cold brew steeped?",                  "Signature drinks"),
    ("Do I need a doctor's note for sick leave?",           "Sick leave"),
    # different words, same meaning
    ("My computer was stolen, who do I tell?",
     "Lost or misplaced devices"),
    ("I got a weird message asking me to log in",           "Phishing"),
    ("How much time off do new dads get?",                  "Parental leave"),
    ("How do I get my money back after a business trip?",   "How to submit a claim"),
    ("Where does our coffee come from?",                    "Beans"),
    ("How early should I ask for a holiday?",               "Requesting leave"),
]
K = 5

# Where did the right selection land?


def find_position(results, expected):
    for pos, r in enumerate(results, start=1):
        if r["section"] == expected:
            return pos
    return None

# Running all 3 searches


def run_searches(conn):
    conn.execute(
        "CREATE TEMP TABLE results (method TEXT, question TEXT, pos INTEGER)")
    qvecs = embed([q for q, _ in TEST_SET])
    for (question, expected), qvec in zip(TEST_SET, qvecs):
        found = {
            "keyword": keyword_search(conn, question, k=K),
            "vector": vector_search(conn, question, k=K, qvec=qvec),
            "hybrid": hybrid_search(conn, question, k=K, qvec=qvec),
        }
        for method, results in found.items():
            conn.execute("INSERT INTO results VALUES (?, ?, ?)",
                         (method, question, find_position(results, expected)))


# Calculate the scores in SQL
SCORE_SQL = """
SELECT method,
       AVG(CASE WHEN pos = 1  THEN 1.0 ELSE 0 END) AS hit1,
       AVG(CASE WHEN pos <= 3 THEN 1.0 ELSE 0 END) AS hit3,
       AVG(COALESCE(1.0 / pos, 0))                 AS mrr
FROM results
GROUP BY method
ORDER BY mrr DESC
"""

DETAIL_SQL = """
SELECT question,
       MAX(CASE WHEN method = 'keyword' THEN pos END) AS keyword,
       MAX(CASE WHEN method = 'vector'  THEN pos END) AS vector,
       MAX(CASE WHEN method = 'hybrid'  THEN pos END) AS hybrid
FROM results
GROUP BY question
ORDER BY MIN(rowid)
"""

# Print it (demo)
if __name__ == "__main__":
    conn = connect()
    run_searches(conn)

    print(f"\n{'method':<10}{'hit@1':>8}{'hit@3':>8}{'MRR':>8}")
    for r in conn.execute(SCORE_SQL):
        print(f"{r['method']:<10}{r['hit1']:>8.2f}{r['hit3']:>8.2f}{r['mrr']:>8.2f}")

    print(f"\n{'question':<52}{'keyword':>8}{'vector':>8}{'hybrid':>8}")
    for r in conn.execute(DETAIL_SQL):
        print(
            f"{r['question']:<52}{r['keyword'] or '-':>8}{r['vector'] or '-':>8}{r['hybrid'] or '-':>8}")
