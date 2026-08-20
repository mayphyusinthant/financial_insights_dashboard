import os
import json
from typing import List, Dict, Any
import pdfplumber
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def table_to_markdown(table: List[List[str]]) -> str:
    """Converts a 2D list extracted from pdfplumber into a Markdown grid format."""
    if not table or not any(table):
        return ""

    # Clean cell content (strip newlines inside cells that scramble formatting)
    cleaned_table = []
    for row in table:
        cleaned_row = [
            str(cell).replace("\n", " ").strip() if cell is not None else ""
            for cell in row
        ]
        cleaned_table.append(cleaned_row)

    # Use first row as header
    header = cleaned_table[0]
    rows = cleaned_table[1:]

    # Build Markdown table string
    md_lines = []
    md_lines.append("| " + " | ".join(header) + " |")
    md_lines.append("| " + " | ".join(["---"] * len(header)) + " |")

    for row in rows:
        # Pad row if cell count is inconsistent
        if len(row) < len(header):
            row.extend([""] * (len(header) - len(row)))
        md_lines.append("| " + " | ".join(row[: len(header)]) + " |")

    return "\n".join(md_lines)


def extract_pdf_pages_with_tables(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Extracts each page's content SEPARATELY (instead of one big concatenated
    string) so that page attribution survives chunking. Returns a list of
    {"page_number": int, "content": str} — one entry per non-empty page.

    Filters out text inside table bounding boxes to avoid duplicate/scrambled
    text, and converts detected tables to Markdown grids appended to the page.
    """
    pages = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            # 1. Detect tables on the page
            tables = page.find_tables()
            table_bboxes = [table.bbox for table in tables]

            # 2. Define filter to exclude text inside table bounding boxes
            def not_within_table_bboxes(obj, _bboxes=table_bboxes):
                x0, top, x1, bottom = (
                    obj["x0"],
                    obj["top"],
                    obj["x1"],
                    obj["bottom"],
                )
                for bx0, btop, bx1, bbottom in _bboxes:
                    if (
                        x0 >= bx0
                        and x1 <= bx1
                        and top >= btop
                        and bottom <= bbottom
                    ):
                        return False
                return True

            # 3. Extract narrative text (excluding table regions)
            non_table_page = page.filter(not_within_table_bboxes)
            raw_text = non_table_page.extract_text() or ""

            # 4. Extract and convert tables to Markdown
            extracted_tables_md = []
            for table in tables:
                table_data = table.extract()
                md_table = table_to_markdown(table_data)
                if md_table:
                    extracted_tables_md.append(md_table)

            # 5. Assemble page content (page number tracked separately in metadata,
            #    not just as an inline text marker, so it can't get split away)
            page_content = raw_text.strip()
            if extracted_tables_md:
                page_content += (
                    "\n\n### Financial Tables:\n"
                    + "\n\n".join(extracted_tables_md)
                )

            if page_content.strip():
                pages.append({"page_number": page_num, "content": page_content})

    return pages


def process_and_chunk_pdf(
    pdf_path: str,
    metadata: Dict[str, Any],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> List[Document]:
    """
    Ingests PDF, converts tables to markdown, tags metadata, and chunks document.

    Chunking happens PER PAGE (not on the whole concatenated document), so
    every resulting chunk carries an accurate page_number in its metadata —
    required for citation in Phase 4/5.
    """

    # Step 1: Extract each page separately
    pages = extract_pdf_pages_with_tables(pdf_path)

    # Step 2: Configure RecursiveCharacterTextSplitter
    # Optimized separators prioritizing section splits and markdown table breaks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n### Financial Tables:\n",
            "\n\n",
            "\n",
            "|",
            " ",
            "",
        ],
    )

    # Step 3: Split each page into Document objects, tagging page_number
    all_chunks: List[Document] = []
    for page in pages:
        page_metadata = {**metadata, "page_number": page["page_number"]}
        page_chunks = text_splitter.create_documents(
            texts=[page["content"]], metadatas=[page_metadata]
        )
        all_chunks.extend(page_chunks)

    # Step 4: Add chunk tracking metadata
    for idx, chunk in enumerate(all_chunks):
        chunk.metadata["chunk_id"] = idx
        chunk.metadata["total_chunks"] = len(all_chunks)

    return all_chunks


def audit_split_tables(documents):
    issues_found = []

    for i in range(len(documents)):
        chunk = documents[i]
        content = chunk.page_content
        lines = [line.strip() for line in content.split("\n") if line.strip()]

        # Extract lines that look like Markdown table rows
        table_lines = [
            line for line in lines if line.startswith("|") and line.endswith("|")
        ]

        if table_lines:
            has_header_sep = any("---" in line for line in table_lines)

            # Case 1: Orphan Bottom Half (Table rows present, but no header separator)
            if not has_header_sep:
                issues_found.append(
                    {
                        "chunk_id": chunk.metadata["chunk_id"],
                        "type": "ORPHAN_BOTTOM",
                        "description": "Chunk contains table rows without a header separator (split from previous chunk).",
                        "preview": table_lines[0][:80],
                    }
                )

            # Case 2: Boundary Cutoff (Chunk ends on a table row and next chunk continues it)
            if i < len(documents) - 1:
                next_chunk = documents[i + 1]
                next_lines = [
                    line.strip()
                    for line in next_chunk.page_content.split("\n")
                    if line.strip()
                ]
                next_table_lines = [
                    line
                    for line in next_lines
                    if line.startswith("|") and line.endswith("|")
                ]

                # If next chunk has table lines without a new header, it's a split boundary
                if next_table_lines and not any(
                    "---" in line for line in next_table_lines
                ):
                    issues_found.append(
                        {
                            "chunk_id": chunk.metadata["chunk_id"],
                            "type": "SPLIT_BOUNDARY",
                            "description": f"Table cut in half between Chunk {chunk.metadata['chunk_id']} and Chunk {next_chunk.metadata['chunk_id']}.",
                            "preview": table_lines[-1][:80],
                        }
                    )

    # Output Results
    if not issues_found:
        print("🎉 GREAT NEWS: No tables were cut in half across chunk boundaries!")
    else:
        print(f"⚠️ FOUND {len(issues_found)} SPLIT TABLE ISSUES:\n")
        for issue in issues_found:
            print(
                f"• Chunk ID {issue['chunk_id']} [{issue['type']}]: {issue['description']}"
            )
            print(f"  Snippet: {issue['preview']}\n")


def save_chunks_to_json(chunks: List[Document], json_path: str) -> None:
    """Serializes a list of Document chunks to a JSON file."""
    serializable = [
        {"page_content": chunk.page_content, "metadata": chunk.metadata}
        for chunk in chunks
    ]
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)
    print(f"💾 Saved {len(chunks)} chunks to {json_path}")


def load_chunks_from_json(json_path: str) -> List[Document]:
    """Loads previously saved chunks from a JSON file back into Document objects."""
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    chunks = [
        Document(page_content=item["page_content"], metadata=item["metadata"])
        for item in raw
    ]
    print(f"📂 Loaded {len(chunks)} chunks from {json_path}")
    return chunks


# =====================================================================
# Example Execution
# =====================================================================
if __name__ == "__main__":
    pdf_file_path = "tsla-20241231-gen.pdf"  # PDF path

    # Define metadata specific to the report
    file_metadata = {
        "company_name": "Tesla",
        "ticker": "TSLA",
        "year": 2023,
        "quarter": "FY",  # Full Year or Q1/Q2/Q3/Q4
        "document_type": "10-K",
        "source_file": os.path.basename(pdf_file_path),
    }

    # Process and chunk
    if os.path.exists(pdf_file_path):
        documents = process_and_chunk_pdf(
            pdf_path=pdf_file_path,
            metadata=file_metadata,
            chunk_size=1000,
            chunk_overlap=150,
        )

        print(f"✅ Ingestion successful! Created {len(documents)} chunks.\n")

        # Display sample chunk
        sample = documents[0]
        print(f"--- SAMPLE CHUNK (ID: {sample.metadata['chunk_id']}) ---")
        print("Metadata:", sample.metadata)
        print("Content Preview:\n", sample.page_content[:400])

        # Run Audit
        audit_split_tables(documents)

        # Save chunks so hybrid_search.py / main.py can load them without re-parsing the PDF
        save_chunks_to_json(documents, "tesla_chunks.json")
    else:
        print(
            f"File '{pdf_file_path}' not found. Please place your Tesla PDF in the working directory."
        )