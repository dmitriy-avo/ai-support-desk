from pathlib import Path

from pydantic import ValidationError

from app.application import build_document_ai_service
from app.config import Settings
from app.llm.client import LLMClient
from app.services.document_ai_context import TableAnalysisPlan
from app.services.document_ai_service import (
    DocumentAIRequest,
    DocumentAIService,
    DocumentAIServiceError,
)
from app.services.document_content_analyzer import DocumentAIResult


PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_FILES_ROOT = PROJECT_ROOT / "sample_files"


def print_result(result: DocumentAIResult) -> None:
    analysis = result.analysis
    print(f"Источник: {result.source_name}")
    print(f"Формат: {result.source_kind}")
    print(f"Краткое содержание: {analysis.summary}")
    print(f"Ответ: {analysis.answer}")
    print("Ключевые факты:")
    for fact in analysis.key_facts:
        print(f"- {fact.text} [{fact.reference}]")

    if analysis.limitations:
        print("Ограничения:")
        for limitation in analysis.limitations:
            print(f"- {limitation}")

    for warning in result.warnings:
        print(f"Предупреждение: {warning}")

    print(
        "Требуется проверка человеком: "
        f"{analysis.requires_human_review}"
    )
    print(
        f"Промпт: {result.prompt_id}@{result.prompt_version}"
    )
    print(f"Модель: {result.model}")
    print(f"Токенов: {result.total_tokens}")
    print(f"Время: {result.elapsed_seconds:.2f} с")


def run_case(
    service: DocumentAIService,
    title: str,
    request: DocumentAIRequest,
) -> None:
    print(f"\n{title}")

    try:
        result = service.analyze(request)
        print_result(result)
    except DocumentAIServiceError as error:
        print(f"Анализ не выполнен: {error}")


def main() -> None:
    try:
        settings = Settings()
    except ValidationError as error:
        print("Ошибка конфигурации:")
        for issue in error.errors():
            field = ".".join(
                str(part) for part in issue["loc"]
            )
            print(f"- {field}: {issue['msg']}")
        return

    llm_client = LLMClient(settings)

    try:
        service = build_document_ai_service(
            llm_client=llm_client,
            allowed_root=SAMPLE_FILES_ROOT,
        )

        run_case(
            service,
            "Анализ документа",
            DocumentAIRequest(
                source_path=(
                    SAMPLE_FILES_ROOT / "return_policy.pdf"
                ),
                question=(
                    "Какие условия возврата указаны в документе?"
                ),
            ),
        )

        run_case(
            service,
            "Анализ таблицы",
            DocumentAIRequest(
                source_path=(
                    SAMPLE_FILES_ROOT / "support_requests.xlsx"
                ),
                question=(
                    "Какие категории обрабатываются дольше всего?"
                ),
                sheet_name="Requests",
                table_plan=TableAnalysisPlan(
                    columns=(
                        "category",
                        "resolution_hours",
                    ),
                    group_by="category",
                    operation="mean",
                    value_column="resolution_hours",
                ),
            ),
        )
    finally:
        llm_client.close()


if __name__ == "__main__":
    main()
