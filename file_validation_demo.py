from dataclasses import dataclass, replace
from pathlib import Path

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


@dataclass(frozen=True)
class DemoCase:
    name: str
    path: Path
    declared_media_type: str | None = None


DEMO_CASES = (
    DemoCase(
        "Допустимый текст",
        SAMPLE_FILES_ROOT / "valid.txt",
        "text/plain; charset=utf-8",
    ),
    DemoCase(
        "Неправильный MIME type",
        SAMPLE_FILES_ROOT / "valid.txt",
        "application/pdf",
    ),
    DemoCase(
        "Запрещённое расширение",
        SAMPLE_FILES_ROOT / "forbidden.exe",
    ),
    DemoCase(
        "Поддельный PDF",
        SAMPLE_FILES_ROOT / "fake.pdf",
        "application/pdf",
    ),
    DemoCase(
        "Превышение размера",
        SAMPLE_FILES_ROOT / "large.txt",
        "text/plain",
    ),
    DemoCase(
        "Файл вне разрешённого каталога",
        PROJECT_ROOT / ".env",
        "text/plain",
    ),
)


def main() -> None:
    policy = FileValidationPolicy(
        allowed_root=SAMPLE_FILES_ROOT,
        max_size_bytes=100,
    )
    validator = FileValidator(policy)
    storage = TemporaryFileStorage(
        max_size_bytes=policy.max_size_bytes
    )

    for case in DEMO_CASES:
        print(f"\nСценарий: {case.name}")

        try:
            validated = validator.validate(
                case.path,
                declared_media_type=case.declared_media_type,
            )
            print(
                "Проверен: " f"{validated.kind}, {validated.size_bytes} байт"
            )

            with storage.stage(validated) as temporary_path:
                print(
                    "Временная копия существует: " f"{temporary_path.exists()}"
                )
                staged_policy = replace(
                    policy,
                    allowed_root=temporary_path.parent,
                )
                staged_validator = FileValidator(staged_policy)
                staged_file = staged_validator.validate(
                    temporary_path,
                    declared_media_type=validated.media_type,
                )
                print(
                    "Временная копия проверена: " f"{staged_file.kind}"
                )

            print(
                "После выхода копия существует: " f"{temporary_path.exists()}"
            )
        except (
            FileValidationError,
            TemporaryFileStorageError,
        ) as error:
            print(f"Отклонён: {error}")


if __name__ == "__main__":
    main()
