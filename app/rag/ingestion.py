from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.models.retrieval import DocumentChunk


class DocumentIngestionService:
    """Load and chunk source documents."""

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
    ) -> None:
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def load_pdf(
        self,
        path: str | Path,
    ) -> list[DocumentChunk]:
        """Load a PDF and convert it into document chunks."""

        path = Path(path)

        loader = PyMuPDFLoader(str(path))
        documents = loader.load()

        chunks = self.splitter.split_documents(documents)

        return [
            DocumentChunk(
                document_id=path.stem,
                chunk_id=f"{path.stem}-chunk-{index}",
                content=chunk.page_content,
                metadata={
                    **chunk.metadata,
                    "source": path.name,
                },
            )
            for index, chunk in enumerate(chunks)
        ]