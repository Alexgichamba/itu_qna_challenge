from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter


def split_into_chunks(documents, document_ids, chunk_size=256):
    """RAGatouille's default splitter, with the overlap rounded down to the whole number that llama_index requires"""
    chunk_overlap = int(min(chunk_size / 4, 64))
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return [
        {"document_id": doc_id, "content": node.text}
        for doc_id, doc in zip(document_ids, documents)
        for node in splitter([Document(text=doc)])
    ]
