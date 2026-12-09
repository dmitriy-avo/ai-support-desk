from dataclasses import replace
from pathlib import Path

from app.files.default_document_extractor import (
    build_default_document_extractor,
)
from app.files.document_extraction import (
    DocumentExtractionError,
    ExtractedDocument,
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
SAMPLE_PATHS = (
    SAMPLE_FILES_ROOT / "valid.txt",
    SAMPLE_FILES_ROOT / "return_policy.md",
    SAMPLE_FILES_ROOT / "return_policy.pdf",
    SAMPLE_FILES_ROOT / "return_policy.docx",
)


def print_document(document: ExtractedDocument) -> None:
    metadata = document.metadata
    print(f"Формат: {metadata.kind}")
    print(f"Частей: {metadata.part_count}")
    print(f"Страниц: {metadata.page_count}")
    print(f"Символов: {metadata.character_count}")

    for warning in document.warnings:
        print(f"Предупреждение: {warning}")

    for part in document.parts:
        preview = part.text.replace("\n", " ")[:160]
        print(f"  {part.reference}: {preview}")


def main() -> None:
    policy = FileValidationPolicy(
        allowed_root=SAMPLE_FILES_ROOT,
        max_size_bytes=10 * 1_024 * 1_024,
    )
    validator = FileValidator(policy)
    storage = TemporaryFileStorage(
        max_size_bytes=policy.max_size_bytes
    )
    extractor = build_default_document_extractor()

    for source_path in SAMPLE_PATHS:
        print(f"\nДокумент: {source_path.name}")

        try:
            validated = validator.validate(source_path)

            with storage.stage(validated) as temporary_path:
                staged_policy = replace(
                    policy,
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
                document = extractor.extract(staged_file)

            print_document(document)
        except (
            FileValidationError,
            TemporaryFileStorageError,
            DocumentExtractionError,
        ) as error:
            print(f"Обработка не выполнена: {error}")


if __name__ == "__main__":
    main()
