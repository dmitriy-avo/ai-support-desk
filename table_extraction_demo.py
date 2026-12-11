from dataclasses import replace
from pathlib import Path

from app.files.default_table_extractor import (
    build_default_table_extractor,
)
from app.files.table_analysis import (
    TableAnalysisError,
    TableAnalyzer,
)
from app.files.table_extraction import (
    ExtractedTable,
    TableExtractionError,
    TableExtractionPolicy,
    TableExtractor,
)
from app.files.temporary_storage import (
    TemporaryFileStorage,
    TemporaryFileStorageError,
)
from app.files.validation import (
    FileValidationError,
    FileValidationPolicy,
    FileValidator,
)


PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_FILES_ROOT = PROJECT_ROOT / "sample_files"


def print_table_details(
    table: ExtractedTable,
    analyzer: TableAnalyzer,
    context_columns: tuple[str, ...],
) -> None:
    metadata = table.metadata
    print(f"Формат: {metadata.kind}")
    print(f"Выбранный лист: {metadata.sheet_name}")
    print(f"Доступные листы: {metadata.available_sheets}")
    print(f"Загружено строк: {metadata.loaded_row_count}")
    print(f"Колонок: {metadata.column_count}")
    print(f"Таблица сокращена: {metadata.truncated}")

    for warning in table.warnings:
        print(f"Предупреждение: {warning}")

    profile = analyzer.profile(table)
    print("Профиль колонок:")
    for column in profile.columns:
        print(
            f"- {column.name}: тип={column.data_type}, "
            f"пропусков={column.missing_count}, "
            f"уникальных={column.unique_count}"
        )

    context = analyzer.prepare_context(
        table,
        columns=context_columns,
    )
    print("Компактное представление:")
    print(context.text)
    print(f"Строк включено: {context.included_rows}")
    print(f"Строк не включено: {context.omitted_rows}")


def run_case(
    source_path: Path,
    file_policy: FileValidationPolicy,
    validator: FileValidator,
    storage: TemporaryFileStorage,
    extractor: TableExtractor,
    analyzer: TableAnalyzer,
    context_columns: tuple[str, ...],
    sheet_name: str | None = None,
) -> None:
    print(f"\nТаблица: {source_path.name}")
    if sheet_name is not None:
        print(f"Запрошенный лист: {sheet_name}")

    try:
        validated = validator.validate(source_path)

        with storage.stage(validated) as temporary_path:
            staged_policy = replace(
                file_policy,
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
            table = extractor.extract(
                staged_file,
                sheet_name=sheet_name,
            )

        print_table_details(
            table,
            analyzer,
            context_columns,
        )

        if {
            "category",
            "resolution_hours",
        }.issubset(table.frame.columns):
            counts = analyzer.aggregate(
                table,
                group_by="category",
                operation="count",
            )
            averages = analyzer.aggregate(
                table,
                group_by="category",
                value_column="resolution_hours",
                operation="mean",
            )
            print("Количество обращений по категориям:")
            print(counts.to_string(index=False))
            print("Среднее время решения по категориям:")
            print(averages.to_string(index=False))
    except (
        FileValidationError,
        TemporaryFileStorageError,
        TableExtractionError,
        TableAnalysisError,
    ) as error:
        print(f"Обработка не выполнена: {error}")


def main() -> None:
    file_policy = FileValidationPolicy(
        allowed_root=SAMPLE_FILES_ROOT,
        max_size_bytes=10 * 1_024 * 1_024,
    )
    validator = FileValidator(file_policy)
    storage = TemporaryFileStorage(
        max_size_bytes=file_policy.max_size_bytes
    )

    table_policy = TableExtractionPolicy(
        max_rows=100,
        max_columns=20,
    )
    extractor = build_default_table_extractor(table_policy)
    analyzer = TableAnalyzer()

    request_columns = (
        "request_id",
        "category",
        "status",
        "resolution_hours",
    )

    run_case(
        SAMPLE_FILES_ROOT / "support_requests.csv",
        file_policy,
        validator,
        storage,
        extractor,
        analyzer,
        context_columns=request_columns,
    )
    run_case(
        SAMPLE_FILES_ROOT / "support_requests.xlsx",
        file_policy,
        validator,
        storage,
        extractor,
        analyzer,
        context_columns=request_columns,
        sheet_name="Requests",
    )
    run_case(
        SAMPLE_FILES_ROOT / "support_requests.xlsx",
        file_policy,
        validator,
        storage,
        extractor,
        analyzer,
        context_columns=("field", "description"),
        sheet_name="Dictionary",
    )


if __name__ == "__main__":
    main()
