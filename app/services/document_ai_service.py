from dataclasses import dataclass, replace
from pathlib import Path

from app.files.documents.extraction import (
    DocumentExtractionError,
    DocumentExtractor,
)
from app.files.tables.analysis import TableAnalysisError
from app.files.tables.extraction import (
    TableExtractionError,
    TableExtractor,
)
from app.files.temporary_storage import (
    TemporaryFileStorage,
    TemporaryFileStorageError,
)
from app.files.validation import (
    FileKind,
    FileValidationError,
    FileValidationPolicy,
    FileValidator,
    ValidatedFile,
)
from app.services.document_ai_context import (
    DocumentAIContextError,
    DocumentContextPreparer,
    DocumentContextTooLargeError,
    PreparedFileContext,
    TableAnalysisPlan,
    TableContextPreparer,
)
from app.services.document_chunking import (
    DocumentChunkPreparer,
    PreparedDocumentBatch,
)
from app.services.document_content_analyzer import (
    DocumentAIResult,
    DocumentContentAnalyzer,
    DocumentContentAnalyzerError,
)
from app.services.large_document_analyzer import LargeDocumentAnalyzer


DOCUMENT_KINDS = frozenset(
    {
        FileKind.TEXT,
        FileKind.MARKDOWN,
        FileKind.PDF,
        FileKind.DOCX,
    }
)
TABLE_KINDS = frozenset({FileKind.CSV, FileKind.XLSX})


class DocumentAIServiceError(RuntimeError):
    pass


class DocumentAIInputError(DocumentAIServiceError):
    pass


class DocumentAIPreparationError(DocumentAIServiceError):
    pass


class DocumentAIModelError(DocumentAIServiceError):
    pass


@dataclass(frozen=True)
class DocumentAIRequest:
    source_path: Path
    question: str
    sheet_name: str | None = None
    table_plan: TableAnalysisPlan | None = None
    document_references: tuple[str, ...] | None = None



class DocumentAIService:
    def __init__(
        self,
        file_policy: FileValidationPolicy,
        validator: FileValidator,
        storage: TemporaryFileStorage,
        document_extractor: DocumentExtractor,
        table_extractor: TableExtractor,
        document_context_preparer: DocumentContextPreparer,
        table_context_preparer: TableContextPreparer,
        content_analyzer: DocumentContentAnalyzer,
        document_chunk_preparer: DocumentChunkPreparer,
        large_document_analyzer: LargeDocumentAnalyzer,
    ) -> None:
        self._file_policy = file_policy
        self._validator = validator
        self._storage = storage
        self._document_extractor = document_extractor
        self._table_extractor = table_extractor
        self._document_context_preparer = document_context_preparer
        self._table_context_preparer = table_context_preparer
        self._content_analyzer = content_analyzer
        self._document_chunk_preparer = document_chunk_preparer
        self._large_document_analyzer = large_document_analyzer

    def analyze(
        self,
        request: DocumentAIRequest,
    ) -> DocumentAIResult:
        question = request.question.strip()
        if not question:
            raise DocumentAIInputError(
                "Вопрос не должен быть пустым."
            )

        try:
            context = self._prepare_from_file(request)
        except DocumentAIServiceError:
            raise
        except (
            FileValidationError,
            TemporaryFileStorageError,
        ) as error:
            raise DocumentAIInputError(str(error)) from error
        except (
            DocumentExtractionError,
            TableExtractionError,
            TableAnalysisError,
            DocumentAIContextError,
        ) as error:
            raise DocumentAIPreparationError(str(error)) from error

        try:
            if isinstance(context, PreparedDocumentBatch):
                return self._large_document_analyzer.analyze(
                    question,
                    context,
                )

            return self._content_analyzer.analyze(question, context)
        except DocumentAIContextError as error:
            raise DocumentAIPreparationError(str(error)) from error
        except DocumentContentAnalyzerError as error:
            raise DocumentAIModelError(str(error)) from error

    def _prepare_from_file(
        self,
        request: DocumentAIRequest,
    ) -> PreparedFileContext | PreparedDocumentBatch:
        validated = self._validator.validate(request.source_path)

        with self._storage.stage(validated) as temporary_path:
            staged_policy = replace(
                self._file_policy,
                allowed_root=temporary_path.parent,
            )
            staged_validator = FileValidator(staged_policy)
            staged_file = staged_validator.validate(
                temporary_path,
                declared_media_type=validated.media_type,
            )
            staged_file = replace(
                staged_file,
                original_name=validated.original_name,
            )

            return self._prepare_context(staged_file, request)


    def _prepare_context(
        self,
        file: ValidatedFile,
        request: DocumentAIRequest,
    ) -> PreparedFileContext | PreparedDocumentBatch:
        if file.kind in DOCUMENT_KINDS:
            if request.sheet_name is not None:
                raise DocumentAIInputError(
                    "Для документа нельзя выбирать лист."
                )
            if request.table_plan is not None:
                raise DocumentAIInputError(
                    "Для документа не нужен табличный план."
                )

            document = self._document_extractor.extract(file)
            document = self._document_chunk_preparer.select(
                document,
                request.document_references,
            )

            try:
                return self._document_context_preparer.prepare(document)
            except DocumentContextTooLargeError:
                return self._document_chunk_preparer.prepare(document)

        if file.kind in TABLE_KINDS:
            if request.document_references is not None:
                raise DocumentAIInputError(
                    "Для таблицы нельзя выбирать части документа."
                )
            if request.table_plan is None:
                raise DocumentAIInputError(
                    "Для таблицы нужен TableAnalysisPlan."
                )

            table = self._table_extractor.extract(
                file,
                sheet_name=request.sheet_name,
            )
            return self._table_context_preparer.prepare(
                table,
                request.table_plan,
            )

        raise DocumentAIPreparationError(
            f"AI-анализ формата {file.kind} пока не поддерживается."
        )
