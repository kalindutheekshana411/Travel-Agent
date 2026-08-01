from typing import List, Dict, Any

class DocumentChunker:
    """Document Chunker implementing a Recursive Character Splitting Strategy."""

    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, text: str, doc_title: str, source_file: str) -> List[Dict[str, Any]]:
        chunks = []
        # Split by double newline (paragraphs), then lines
        paragraphs = text.split("\n\n")
        current_chunk = ""
        chunk_idx = 1

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            if len(current_chunk) + len(para) <= self.chunk_size:
                current_chunk += para + "\n\n"
            else:
                if current_chunk:
                    chunks.append({
                        "chunk_id": f"{source_file}_chunk_{chunk_idx}",
                        "title": doc_title,
                        "content": current_chunk.strip(),
                        "source_file": source_file
                    })
                    chunk_idx += 1
                # Start new chunk with overlap if needed
                overlap_text = current_chunk[-self.chunk_overlap:] if len(current_chunk) >= self.chunk_overlap else ""
                current_chunk = overlap_text + para + "\n\n"

        if current_chunk.strip():
            chunks.append({
                "chunk_id": f"{source_file}_chunk_{chunk_idx}",
                "title": doc_title,
                "content": current_chunk.strip(),
                "source_file": source_file
            })

        return chunks
