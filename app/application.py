from dataclasses import dataclass
from pathlib import Path

from app.chat_history import SlidingWindowHistory, TokenCounter
from app.config import Settings
from app.files.documents.factory import (
    build_default_document_extractor,
)
from app.files.tables.factory import (
    build_default_table_extractor,
)
from app.files.tables.analysis import TableAnalyzer
from app.files.tables.extraction import TableExtractionPolicy
from app.files.temporary_storage import TemporaryFileStorage
from app.files.validation import FileValidationPolicy, FileValidator
from app.llm.client import LLMClient
from app.services.chat_service import ChatService
from app.services.conversation_summary_service import (
    ConversationSummaryService,
)
from app.services.document_ai_context import (
    DocumentContextPreparer,
    TableContextPreparer,
)
from app.services.document_ai_service import DocumentAIService
from app.services.document_chunking import (
    DocumentChunkingPolicy,
    DocumentChunkPreparer,
)
from app.services.document_content_analyzer import (
    DocumentContentAnalyzer,
)
from app.services.large_document_analyzer import (
    LargeDocumentAnalysisPolicy,
    LargeDocumentAnalyzer,
)
from app.services.support_request_analyzer import (
    SupportRequestAnalyzer,
)
from app.services.tool_loop import BoundedToolLoop
from app.tools.default_registry import build_default_tool_registry
from app.tools.execution import ToolExecutor


@dataclass
class ApplicationContainer:
    settings: Settings
    chat_service: ChatService
    request_analyzer: SupportRequestAnalyzer
    llm_client: LLMClient
    tool_executor: ToolExecutor

    def close(self) -> None:
        try:
            self.tool_executor.close()
        finally:
            self.llm_client.close()


def build_document_ai_service(
    llm_client: LLMClient,
    allowed_root: Path,
) -> DocumentAIService:
    file_policy = FileValidationPolicy(
        allowed_root=allowed_root,
        max_size_bytes=10 * 1_024 * 1_024,
    )
    validator = FileValidator(file_policy)
    storage = TemporaryFileStorage(
        max_size_bytes=file_policy.max_size_bytes
    )

    document_extractor = build_default_document_extractor()

    table_policy = TableExtractionPolicy(
        max_rows=5_000,
        max_columns=100,
    )
    table_extractor = build_default_table_extractor(table_policy)
    table_analyzer = TableAnalyzer()
    content_analyzer = DocumentContentAnalyzer(llm_client)
    document_chunk_preparer = DocumentChunkPreparer(
        DocumentChunkingPolicy(
            max_chunk_characters=12_000,
            max_chunks=8,
        )
    )
    large_document_analyzer = LargeDocumentAnalyzer(
        content_analyzer=content_analyzer,
        policy=LargeDocumentAnalysisPolicy(
            max_reduce_characters=32_000,
        ),
    )

    return DocumentAIService(
        file_policy=file_policy,
        validator=validator,
        storage=storage,
        document_extractor=document_extractor,
        table_extractor=table_extractor,
        document_context_preparer=DocumentContextPreparer(),
        table_context_preparer=TableContextPreparer(
            table_analyzer
        ),
        content_analyzer=content_analyzer,
        document_chunk_preparer=document_chunk_preparer,
        large_document_analyzer=large_document_analyzer,
    )


def build_application(settings: Settings) -> ApplicationContainer:
    llm_client = LLMClient(settings)

    tool_registry = build_default_tool_registry()
    tool_executor = ToolExecutor(tool_registry)
    tool_loop = BoundedToolLoop(
        client=llm_client,
        registry=tool_registry,
        executor=tool_executor,
        max_steps=settings.tool_max_steps,
    )

    token_counter = TokenCounter()
    history_policy = SlidingWindowHistory(
        token_counter=token_counter,
        input_token_budget=settings.chat_input_token_budget,
    )
    summary_service = ConversationSummaryService(llm_client)

    chat_service = ChatService(
        tool_loop=tool_loop,
        history_policy=history_policy,
        summary_service=summary_service,
    )
    request_analyzer = SupportRequestAnalyzer(llm_client)

    return ApplicationContainer(
        settings=settings,
        chat_service=chat_service,
        request_analyzer=request_analyzer,
        llm_client=llm_client,
        tool_executor=tool_executor,
    )
