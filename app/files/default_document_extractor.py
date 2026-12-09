from app.files.document_extraction import DocumentExtractor
from app.files.docx_extraction import DocxDocumentExtractor
from app.files.pdf_extraction import (
    PdfDocumentExtractor,
    PdfExtractionPolicy,
)
from app.files.text_extraction import TextDocumentExtractor


def build_default_document_extractor(
    pdf_policy: PdfExtractionPolicy | None = None,
) -> DocumentExtractor:
    return DocumentExtractor(
        extractors=(
            TextDocumentExtractor(),
            PdfDocumentExtractor(policy=pdf_policy),
            DocxDocumentExtractor(),
        )
    )
