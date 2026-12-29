from Assistant import vector_store, rerank

TESTS = [  # (question, correct page)
    ("Which departments are on the 3rd floor?", 2),
    ("What are the cafeteria timings?", 2),
    ("Who is the Medical Director?", 2),
    ("How much is parking after the free hours?", 2),
    ("How many dialysis machines are there?", 2),
    ("What is the fee for medical records department?", 10),
]

plain_hits = rerank_hits = 0

for question, page in TESTS:
    candidates = vector_store.similarity_search(question, k=25)
    plain = [d.metadata["page_number"] for d in candidates[:4]]
    best = [d.metadata["page_number"] for d in rerank(question, candidates)]
    plain_hits += page in plain
    rerank_hits += page in best
    print(f"{question}\n  expected {page} | without rerank {plain} | with rerank {best}")

total = len(TESTS)
print(f"\nWithout reranking: {plain_hits}/{total}")
print(f"With reranking:    {rerank_hits}/{total}")
vector_store.client.close()