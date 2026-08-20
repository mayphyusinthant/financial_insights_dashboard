import json
import re

with open("tesla_chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Total chunks: {len(chunks)}\n")

# Keywords that should appear near the actual income statement numbers
keywords = ["total revenues", "operating income", "income from operations"]

hits = []
for i, chunk in enumerate(chunks):
    content = chunk["page_content"]
    lower = content.lower()
    matched = [kw for kw in keywords if kw in lower]
    if matched:
        # try to find a page marker in this chunk
        page_match = re.search(r"--- Page (\d+) ---", content)
        page = page_match.group(1) if page_match else "unknown (no marker in this chunk)"
        hits.append((i, matched, page, content))

print(f"Chunks containing target keywords: {len(hits)}\n")

for i, matched, page, content in hits:
    print(f"=== Chunk {i} | Page marker: {page} | Matched: {matched} ===")
    print(content[:500])
    print("...\n")