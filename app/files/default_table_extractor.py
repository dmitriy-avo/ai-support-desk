from app.files.csv_table_extraction import CsvTableExtractor
from app.files.excel_table_extraction import ExcelTableExtractor
from app.files.table_extraction import (
    TableExtractionPolicy,
    TableExtractor,
)


def build_default_table_extractor(
    policy: TableExtractionPolicy | None = None,
) -> TableExtractor:
    extraction_policy = policy or TableExtractionPolicy()

    return TableExtractor(
        extractors=(
            CsvTableExtractor(extraction_policy),
            ExcelTableExtractor(extraction_policy),
        )
    )
