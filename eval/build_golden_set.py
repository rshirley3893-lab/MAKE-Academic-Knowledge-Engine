#!/usr/bin/env python3
"""Generate 30 grounded evaluation Q&A pairs directly from ingested parent_chunks."""

import asyncio
import json
import os
from pathlib import Path

import asyncpg
from groq import AsyncGroq


async def main() -> None:
    db_url = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@postgres:5432/ake")
    groq_key = os.getenv("GROQ_API_KEY", "")
    if not groq_key:
        raise RuntimeError("Set GROQ_API_KEY in .env to generate golden queries.")

    conn = await asyncpg.connect(db_url)
    rows = await conn.fetch(
        """
        SELECT p.id AS parent_id, p.section_title, p.page_start, p.content, d.title AS doc_title
        FROM parent_chunks p
        JOIN documents d ON d.id = p.document_id
        WHERE p.project_id = 1
        ORDER BY p.id
        """
    )
    await conn.close()

    # Sample up to 30 evenly spaced parent chunks across all documents
    step = max(1, len(rows) // 30)
    sampled = rows[::step][:30]

    client = AsyncGroq(api_key=groq_key)
    out_path = Path("eval/golden_qa.jsonl")
    records: list[dict] = []

    for idx, row in enumerate(sampled, start=1):
        prompt = (
            "Write ONE specific university exam or technical lookup question that is answered "
            "directly by the excerpt below. Include exact technical terms, formulas, or acronyms "
            "when present. Output ONLY the question text, nothing else.\n\n"
            f"Document: {row['doc_title']} | Section: {row['section_title']}\n"
            f"Excerpt:\n{row['content'][:2200]}"
        )
        resp = await client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        question = (resp.choices[0].message.content or "").strip().strip('"')
        records.append(
            {
                "id": f"q{idx:02d}",
                "query": question,
                "domain": None,
                "relevant_parent_ids": [int(row["parent_id"])],
            }
        )
        print(f"[{idx:02d}/{len(sampled)}] parent={row['parent_id']} -> {question[:85]}")
        await asyncio.sleep(2.2)  # Stay safely under Groq 30 RPM free limit

    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    print(f"Wrote {len(records)} grounded queries to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
