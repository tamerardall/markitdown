import sys
import io
import re
from dataclasses import dataclass
from typing import BinaryIO, Any

from .._base_converter import DocumentConverter, DocumentConverterResult
from .._stream_info import StreamInfo
from .._exceptions import (
    MissingDependencyException,
    MISSING_DEPENDENCY_MESSAGE,
    ResourceLimitExceeded,
)
from .._pdf_limits import (
    pdf_context,
    pdf_budget,
    read_pdf,
    has_zip_header,
    PdfTextParts,
)

# Pattern for MasterFormat-style partial numbering (e.g., ".1", ".2", ".10")
PARTIAL_NUMBERING_PATTERN = re.compile(r"^\.\d+$")


def _merge_partial_numbering_lines(text: str) -> str:
    """
    Post-process extracted text to merge MasterFormat-style partial numbering
    with the following text line.

    MasterFormat documents use partial numbering like:
        .1  The intent of this Request for Proposal...
        .2  Available information relative to...

    Some PDF extractors split these into separate lines:
        .1
        The intent of this Request for Proposal...

    This function merges them back together.
    """
    lines = text.split("\n")
    result_lines: list[str] = []
    i = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Check if this line is ONLY a partial numbering
        if PARTIAL_NUMBERING_PATTERN.match(stripped):
            # Look for the next non-empty line to merge with
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1

            if j < len(lines):
                # Merge the partial numbering with the next line
                next_line = lines[j].strip()
                result_lines.append(f"{stripped} {next_line}")
                i = j + 1  # Skip past the merged line
            else:
                # No next line to merge with, keep as is
                result_lines.append(line)
                i += 1
        else:
            result_lines.append(line)
            i += 1

    return "\n".join(result_lines)


# Load dependencies
_dependency_exc_info = None
try:
    import pdfminer
    import pdfminer.high_level
    import pdfplumber
    from ..converter_utils._pdf import open_pdf, extract_text
except ImportError:
    _dependency_exc_info = sys.exc_info()


ACCEPTED_MIME_TYPE_PREFIXES = [
    "application/pdf",
    "application/x-pdf",
]

ACCEPTED_FILE_EXTENSIONS = [".pdf"]


def _to_markdown_table(table: list[list[str]], include_separator: bool = True) -> str:
    """Convert a 2D list (rows/columns) into a nicely aligned Markdown table.

    Args:
        table: 2D list of cell values
        include_separator: If True, include header separator row (standard markdown).
                          If False, output simple pipe-separated rows.
    """
    if not table:
        return ""

    # Normalize None → ""
    table = [[cell if cell is not None else "" for cell in row] for row in table]

    # Filter out empty rows
    table = [row for row in table if any(cell.strip() for cell in row)]

    if not table:
        return ""

    # Column widths
    col_widths = [max(len(str(cell)) for cell in col) for col in zip(*table)]

    def fmt_row(row: list[str]) -> str:
        return (
            "|"
            + "|".join(str(cell).ljust(width) for cell, width in zip(row, col_widths))
            + "|"
        )

    if include_separator:
        header, *rows = table
        md = [fmt_row(header)]
        md.append("|" + "|".join("-" * w for w in col_widths) + "|")
        for row in rows:
            md.append(fmt_row(row))
    else:
        md = [fmt_row(row) for row in table]

    return "\n".join(md)


def _normalize_cell_text(cell: str | None) -> str:
    """Collapse multi-line cell text into a single Markdown-safe line."""
    if not cell:
        return ""
    text = " ".join(part.strip() for part in cell.splitlines() if part.strip())
    return text.replace("|", "\\|")


def _format_aligned_markdown_table(
    table_data: list[list[str]], result_lines: PdfTextParts
) -> None:
    """Append a padded Markdown pipe table to ``result_lines`` within the PDF budget."""
    if not table_data:
        return
    num_cols = len(table_data[0])
    if num_cols == 0:
        return

    col_widths = [max(len(row[col]) for row in table_data) for col in range(num_cols)]
    col_widths = [max(w, 3) for w in col_widths]

    # Check padded table expansion before allocating its rows.
    row_size = sum(col_widths) + 3 * num_cols + 1
    result_lines.check_addition(row_size * (len(table_data) + 1) + len(table_data))

    header = table_data[0]
    result_lines.append(
        "| "
        + " | ".join(cell.ljust(col_widths[i]) for i, cell in enumerate(header))
        + " |"
    )
    result_lines.append(
        "| " + " | ".join("-" * col_widths[i] for i in range(num_cols)) + " |"
    )
    for row in table_data[1:]:
        result_lines.append(
            "| "
            + " | ".join(cell.ljust(col_widths[i]) for i, cell in enumerate(row))
            + " |"
        )


def _is_valid_bordered_table(table: Any, raw_rows: list[list[str | None]]) -> bool:
    """Filter out decorative page frames and degenerate 1-column boxes."""
    if len(raw_rows) < 2:
        return False
    num_cols = len(raw_rows[0]) if raw_rows[0] else 0
    if num_cols < 2 or any(len(row) != num_cols for row in raw_rows):
        return False

    multi_cell_rows = 0
    for row in raw_rows:
        non_empty = 0
        for cell in row:
            if cell is not None:
                if cell.count("\n") > 5:
                    return False
                if cell.strip():
                    non_empty += 1
        if non_empty >= 2:
            multi_cell_rows += 1

    return multi_cell_rows >= 2 and multi_cell_rows * 2 >= len(raw_rows)


def _resolve_bordered_table(
    table: Any,
    raw_rows: list[list[str | None]],
    max_header_rows: int | None = None,
    repeat_across: bool = True,
) -> list[list[str]]:
    """Resolve spanned cells via cell geometry and flatten multi-row headers."""
    num_rows = len(raw_rows)
    num_cols = len(raw_rows[0])
    texts = [[_normalize_cell_text(cell) for cell in row] for row in raw_rows]

    # Map every grid slot (r, c) to its owning cell (owner_r, owner_c) using cell bboxes.
    owners: list[list[tuple[int, int]]] = [
        [(r, c) for c in range(num_cols)] for r in range(num_rows)
    ]
    rows_obj = getattr(table, "rows", None)
    cols_obj = getattr(table, "columns", None)
    if (
        rows_obj
        and cols_obj
        and len(rows_obj) == num_rows
        and len(cols_obj) == num_cols
    ):
        row_mids = [(row.bbox[1] + row.bbox[3]) / 2.0 for row in rows_obj]
        col_mids = [(col.bbox[0] + col.bbox[2]) / 2.0 for col in cols_obj]
        eps = 1.0
        for r in range(num_rows):
            row_cells = rows_obj[r].cells
            if len(row_cells) != num_cols:
                continue
            for c in range(num_cols):
                box = row_cells[c]
                if box is None:
                    continue
                bx0, btop, bx1, bbot = box
                for rr in range(r, num_rows):
                    if not (btop - eps <= row_mids[rr] <= bbot + eps):
                        continue
                    for cc in range(c, num_cols):
                        if bx0 - eps <= col_mids[cc] <= bx1 + eps:
                            owners[rr][cc] = (r, c)

    # Detect multi-row headers where a spanned parent header subdivides into child columns.
    header_rows = 1
    header_limit = num_rows - 1
    if max_header_rows is not None:
        header_limit = min(header_limit, max_header_rows)
    while header_rows < header_limit:
        parent_row = header_rows - 1
        span_groups: dict[tuple[int, int], list[int]] = {}
        for c in range(num_cols):
            span_groups.setdefault(owners[parent_row][c], []).append(c)

        subdivided = False
        for cols in span_groups.values():
            if len(cols) < 2:
                continue
            child_owners = {owners[header_rows][c] for c in cols}
            if len(child_owners) >= 2 and any(
                texts[orow][ocol] for orow, ocol in child_owners
            ):
                subdivided = True
                break

        if subdivided:
            header_rows += 1
        else:
            break

    # Flatten header rows 0..header_rows-1 per column without repeating identical values.
    header: list[str] = []
    for c in range(num_cols):
        parts: list[str] = []
        seen_owners: set[tuple[int, int]] = set()
        for r in range(header_rows):
            owner = owners[r][c]
            if owner in seen_owners or not (repeat_across or owner[1] == c):
                continue
            seen_owners.add(owner)
            val = texts[owner[0]][owner[1]]
            if val and (not parts or parts[-1] != val):
                parts.append(val)
        header.append(" / ".join(parts))

    # Build body rows with spanned values propagated to every covered grid slot.
    resolved: list[list[str]] = [header]
    for r in range(header_rows, num_rows):
        row_values = [
            texts[oc[0]][oc[1]] if repeat_across or oc[1] == c else ""
            for c, oc in enumerate(owners[r])
        ]
        if any(cell.strip() for cell in row_values):
            resolved.append(row_values)

    return resolved


@dataclass
class _PdfTable:
    """A resolved bordered table that may continue onto the next page."""

    rows: list[list[str]]  # header first
    body: list[list[str]]  # the same rows, reading only the first one as header
    edges: list[float]  # x coordinates of the column boundaries
    plain_rows: list[list[str]]  # rows, with spanned text kept in one column only
    plain_body: list[list[str]]


# A page rendered as text and tables, in reading order.
_PdfBlock = str | _PdfTable


def _column_edges(table: Any) -> list[float]:
    columns = getattr(table, "columns", None)
    if not columns:
        return []
    return [float(c.bbox[0]) for c in columns] + [float(columns[-1].bbox[2])]


def _match_columns(a: list[float], b: list[float]) -> list[int] | None:
    """Line up the columns of two parts of a table.

    Parts of one table are often laid out a few points apart, and one part may
    subdivide a column of the other. Return, for each boundary of the part with
    fewer columns, the matching boundary of the other one, or None.
    """
    coarse, fine = sorted((a, b), key=len)
    if (
        len(coarse) < 3
        or abs(coarse[0] - fine[0]) > 8
        or abs(coarse[-1] - fine[-1]) > 8
    ):
        return None
    matches = [0]
    for x in coarse[1:-1]:
        candidates = range(matches[-1] + 1, len(fine) - 1)
        best = min(candidates, key=lambda i: abs(fine[i] - x), default=None)
        if best is None or abs(fine[best] - x) > 12:
            return None
        matches.append(best)
    matches.append(len(fine) - 1)
    return matches


def _collapse_columns(rows: list[list[str]], matches: list[int]) -> list[list[str]]:
    return [
        [" ".join(filter(None, row[i:j])) for i, j in zip(matches, matches[1:])]
        for row in rows
    ]


def _find_tables(page: Any) -> Any:
    """Find tables, closing those left open at the top or bottom by a page break."""
    edges = getattr(page, "edges", None)
    vertical = [
        e
        for e in (edges if isinstance(edges, list) else [])
        if e["orientation"] == "v" and e["bottom"] - e["top"] > 3
    ]
    if not vertical:
        return page.find_tables()
    ends = [min(e["top"] for e in vertical), max(e["bottom"] for e in vertical)]
    return page.find_tables({"explicit_horizontal_lines": ends})


def _extract_bordered_blocks(
    page: Any, continuation: _PdfTable | None = None
) -> list[_PdfBlock] | None:
    """Extract pages containing explicit bordered tables via pdfplumber geometry.

    Preserves spanned headers/cells, wrapped multi-line cell text, separate tables
    on the same page, and surrounding non-table text in reading order. The topmost
    table is accepted even with a single row when its columns match
    ``continuation``, the table left open by the previous page.
    """
    if not hasattr(page, "find_tables"):
        return None

    found_tables = _find_tables(page)
    if not isinstance(found_tables, (list, tuple)) or not found_tables:
        return None

    found_tables = sorted(found_tables, key=lambda t: (t.bbox[1], t.bbox[0]))

    valid_tables: list[tuple[Any, _PdfTable]] = []
    for index, table in enumerate(found_tables):
        raw_rows = table.extract()
        if not raw_rows:
            continue
        edges = _column_edges(table)
        continues = (
            index == 0
            and continuation is not None
            and _match_columns(continuation.edges, edges) is not None
            and all(len(row) == len(edges) - 1 for row in raw_rows)
        )
        if not continues and not _is_valid_bordered_table(table, raw_rows):
            continue
        rows = _resolve_bordered_table(table, raw_rows)
        if len(rows) >= 2 or (continues and rows):
            body = _resolve_bordered_table(table, raw_rows, max_header_rows=1)
            plain = _resolve_bordered_table(table, raw_rows, repeat_across=False)
            plain_body = _resolve_bordered_table(
                table, raw_rows, max_header_rows=1, repeat_across=False
            )
            valid_tables.append(
                (table, _PdfTable(rows, body, edges, plain, plain_body))
            )

    if not valid_tables:
        return None

    blocks: list[_PdfBlock] = []
    page_height = float(getattr(page, "height", 0) or 0)
    page_width = float(getattr(page, "width", 0) or 0)
    cursor_y = 0.0

    def append_non_table_band(top_y: float, bottom_y: float) -> None:
        if bottom_y - top_y <= 2.0 or page_width <= 0 or page_height <= 0:
            return
        clamped_top = max(0.0, top_y)
        clamped_bottom = min(page_height, bottom_y)
        if clamped_bottom - clamped_top <= 2.0:
            return
        cropped = page.crop((0.0, clamped_top, page_width, clamped_bottom))
        band_text = _extract_form_content_from_words(
            cropped, _check_bordered_tables=False
        )
        if band_text is None:
            raw_text = cropped.extract_text()
            band_text = raw_text.strip() if raw_text else ""
        if band_text and band_text.strip():
            blocks.append(band_text.strip())

    for table, resolved in valid_tables:
        append_non_table_band(cursor_y, float(table.bbox[1]))
        blocks.append(resolved)
        cursor_y = max(cursor_y, float(table.bbox[3]))

    append_non_table_band(cursor_y, page_height)
    return blocks


def _render_pdf_blocks(blocks: list[_PdfBlock]) -> str:
    result_lines = PdfTextParts(separator="\n")
    prev_was_table = False
    for block in blocks:
        if isinstance(block, str):
            result_lines.append(block)
            prev_was_table = False
            continue
        if prev_was_table:
            # Separate adjacent tables with a blank line so Markdown parsers don't merge them.
            result_lines.append("")
        _format_aligned_markdown_table(block.rows, result_lines)
        prev_was_table = True
    return result_lines.join()


class _BorderedPage(str):
    """The Markdown of one page, with the blocks it was rendered from."""

    blocks: list[_PdfBlock]


def _furniture_key(line: str) -> str:
    """Compare running headers and footers regardless of spacing and page numbers."""
    return re.sub(r"\d+", "#", "".join(line.split()))


def _margin_lines(page: Any) -> tuple[set[str], set[str]]:
    """Return the text lines in the top and bottom margins of a page."""
    top: set[str] = set()
    bottom: set[str] = set()
    height = float(page.height)
    for line in page.extract_text_lines(return_chars=False):
        if line["bottom"] <= height * 0.1:
            top.add(_furniture_key(line["text"]))
        elif line["top"] >= height * 0.88:  # page numbers often sit at 89%
            bottom.add(_furniture_key(line["text"]))
    return top, bottom


def _is_furniture(blocks: list[_PdfBlock], repeated: set[str]) -> bool:
    return all(
        isinstance(block, str)
        and all(
            _furniture_key(line) in repeated
            for line in block.splitlines()
            if line.strip()
        )
        for block in blocks
    )


class _PdfPageJoiner:
    """Join bordered tables split across pages before writing them out.

    Pages are held back only while their last table may still continue. Running
    headers and footers found between the two halves are kept, after the table.
    """

    def __init__(self, output: PdfTextParts) -> None:
        self.output = output
        self._clear()

    def _clear(self) -> None:
        self.head: list[_PdfBlock] = []  # up to and including the open table
        self.deferred: list[_PdfBlock] = []  # furniture skipped by a merge
        self.tail: list[_PdfBlock] = []  # text after the open table
        self.margins: tuple[set[str], set[str]] = (set(), set())
        self.size = 0

    @property
    def open_table(self) -> _PdfTable | None:
        return self.head[-1] if self.head else None  # type: ignore[return-value]

    def add(self, blocks: list[_PdfBlock], page: Any) -> None:
        tables = [i for i, b in enumerate(blocks) if isinstance(b, _PdfTable)]
        first, last = tables[0], tables[-1]
        margins = _margin_lines(page)
        table = self.open_table
        leading = blocks[:first]
        matches = (
            None
            if table is None
            else _match_columns(table.edges, blocks[first].edges)  # type: ignore[union-attr]
        )
        merge = (
            matches is not None
            and _is_furniture(self.tail, self.margins[1] & margins[1])
            and _is_furniture(leading, self.margins[0] & margins[0])
        )

        if not merge:
            self.flush()
            self.head, self.tail = blocks[: last + 1], blocks[last + 1 :]
            self._grow(self.open_table.rows)  # type: ignore[union-attr]
        else:
            part = blocks[first]
            assert table is not None and isinstance(part, _PdfTable)
            assert matches is not None
            header, body = part.rows, part.body
            open_header = table.rows[0]
            if len(part.edges) != len(table.edges):
                # Keep the coarser columns, joining the text of the finer ones.
                if len(table.edges) > len(part.edges):
                    table.rows = _collapse_columns(table.plain_rows, matches)
                    table.plain_rows = list(table.rows)
                    table.edges = part.edges
                    header, body = part.plain_rows, part.plain_body
                else:
                    header = _collapse_columns(part.plain_rows, matches)
                    body = _collapse_columns(part.plain_body, matches)
                open_header = table.plain_rows[0]
            if header[0] == open_header:
                rows = header[1:]  # repeated header
            else:
                rows = body
            self._grow(rows)
            table.rows.extend(rows)
            table.plain_rows.extend(rows)
            skipped = self.tail + leading
            if last == first:
                self.deferred += skipped
                self.tail = blocks[first + 1 :]
            else:
                between = self.deferred + skipped
                if between:
                    between.insert(0, "")
                self.head += between + blocks[first + 1 : last + 1]
                self.deferred = []
                self.tail = blocks[last + 1 :]
        self.margins = margins

    def _grow(self, rows: list[list[str]]) -> None:
        # Enforce the output budget on rows that are held back.
        self.size += sum(len(cell) + 1 for row in rows for cell in row)
        self.output.check_addition(self.size)

    def flush(self) -> None:
        if self.head:
            blocks = list(self.head)
            if self.deferred:
                blocks += ["", *self.deferred]
            blocks += self.tail
            markdown = _render_pdf_blocks(blocks)
            if markdown.strip():
                self.output.append(markdown)
        self._clear()


def _extract_bordered_tables_content(page: Any) -> str | None:
    """Render a single page that has bordered tables, or return None."""
    blocks = _extract_bordered_blocks(page)
    if blocks is None:
        return None
    markdown = _BorderedPage(_render_pdf_blocks(blocks))
    markdown.blocks = blocks
    return markdown


def _extract_form_content_from_words(
    page: Any, *, _check_bordered_tables: bool = True
) -> str | None:
    """
    Extract form-style content from a PDF page by analyzing word positions.
    This handles borderless forms/tables where words are aligned in columns.

    Returns markdown with proper table formatting:
    - Tables have pipe-separated columns with header separator rows
    - Non-table content is rendered as plain text

    Returns None if the page doesn't appear to be a form-style document,
    indicating that pdfminer should be used instead for better text spacing.
    """
    if _check_bordered_tables:
        bordered = _extract_bordered_tables_content(page)
        if bordered is not None:
            return bordered

    words = page.extract_words(keep_blank_chars=True, x_tolerance=3, y_tolerance=3)
    if not words:
        return None

    # Group words by their Y position (rows)
    y_tolerance = 5
    rows_by_y: dict[float, list[dict]] = {}
    for word in words:
        y_key = round(word["top"] / y_tolerance) * y_tolerance
        if y_key not in rows_by_y:
            rows_by_y[y_key] = []
        rows_by_y[y_key].append(word)

    # Sort rows by Y position
    sorted_y_keys = sorted(rows_by_y.keys())
    page_width = page.width if hasattr(page, "width") else 612

    # First pass: analyze each row
    row_info: list[dict] = []
    for y_key in sorted_y_keys:
        row_words = sorted(rows_by_y[y_key], key=lambda w: w["x0"])
        if not row_words:
            continue

        first_x0 = row_words[0]["x0"]
        last_x1 = row_words[-1]["x1"]
        line_width = last_x1 - first_x0
        combined_text = " ".join(w["text"] for w in row_words)

        # Count distinct x-position groups (columns)
        x_positions = [w["x0"] for w in row_words]
        x_groups: list[float] = []
        for x in sorted(x_positions):
            if not x_groups or x - x_groups[-1] > 50:
                x_groups.append(x)

        # Determine row type
        is_paragraph = line_width > page_width * 0.55 and len(combined_text) > 60

        # Check for MasterFormat-style partial numbering (e.g., ".1", ".2")
        # These should be treated as list items, not table rows
        has_partial_numbering = False
        if row_words:
            first_word = row_words[0]["text"].strip()
            if PARTIAL_NUMBERING_PATTERN.match(first_word):
                has_partial_numbering = True

        row_info.append(
            {
                "y_key": y_key,
                "words": row_words,
                "text": combined_text,
                "x_groups": x_groups,
                "is_paragraph": is_paragraph,
                "num_columns": len(x_groups),
                "has_partial_numbering": has_partial_numbering,
            }
        )

    # Collect ALL x-positions from rows with 3+ columns (table-like rows)
    # This gives us the global column structure
    all_table_x_positions: list[float] = []
    for info in row_info:
        if info["num_columns"] >= 3 and not info["is_paragraph"]:
            all_table_x_positions.extend(info["x_groups"])

    if not all_table_x_positions:
        return None

    # Compute adaptive column clustering tolerance based on gap analysis
    all_table_x_positions.sort()

    # Calculate gaps between consecutive x-positions
    gaps = []
    for i in range(len(all_table_x_positions) - 1):
        gap = all_table_x_positions[i + 1] - all_table_x_positions[i]
        if gap > 5:  # Only significant gaps
            gaps.append(gap)

    # Determine optimal tolerance using statistical analysis
    if gaps and len(gaps) >= 3:
        # Use 70th percentile of gaps as threshold (balances precision/recall)
        sorted_gaps = sorted(gaps)
        percentile_70_idx = int(len(sorted_gaps) * 0.70)
        adaptive_tolerance = sorted_gaps[percentile_70_idx]

        # Clamp tolerance to reasonable range [25, 50]
        adaptive_tolerance = max(25, min(50, adaptive_tolerance))
    else:
        # Fallback to conservative value
        adaptive_tolerance = 35

    # Compute global column boundaries using adaptive tolerance
    global_columns: list[float] = []
    for x in all_table_x_positions:
        if not global_columns or x - global_columns[-1] > adaptive_tolerance:
            global_columns.append(x)

    # Adaptive max column check based on page characteristics
    # Calculate average column width
    if len(global_columns) > 1:
        content_width = global_columns[-1] - global_columns[0]
        avg_col_width = content_width / len(global_columns)

        # Forms with very narrow columns (< 30px) are likely dense text
        if avg_col_width < 30:
            return None

        # Compute adaptive max based on columns per inch
        # Typical forms have 3-8 columns per inch
        columns_per_inch = len(global_columns) / (content_width / 72)

        # If density is too high (> 10 cols/inch), likely not a form
        if columns_per_inch > 10:
            return None

        # Adaptive max: allow more columns for wider pages
        # Standard letter is 612pt wide, so scale accordingly
        adaptive_max_columns = int(20 * (page_width / 612))
        adaptive_max_columns = max(15, adaptive_max_columns)  # At least 15

        if len(global_columns) > adaptive_max_columns:
            return None
    else:
        # Single column, not a form
        return None

    # Now classify each row as table row or not
    # A row is a table row if it has words that align with 2+ of the global columns
    for info in row_info:
        if info["is_paragraph"]:
            info["is_table_row"] = False
            continue

        # Rows with partial numbering (e.g., ".1", ".2") are list items, not table rows
        if info["has_partial_numbering"]:
            info["is_table_row"] = False
            continue

        # Count how many global columns this row's words align with
        aligned_columns: set[int] = set()
        for word in info["words"]:
            word_x = word["x0"]
            for col_idx, col_x in enumerate(global_columns):
                if abs(word_x - col_x) < 40:
                    aligned_columns.add(col_idx)
                    break

        # If row uses 2+ of the established columns, it's a table row
        info["is_table_row"] = len(aligned_columns) >= 2

    # Find table regions (consecutive table rows)
    table_regions: list[tuple[int, int]] = []  # (start_idx, end_idx)
    i = 0
    while i < len(row_info):
        if row_info[i]["is_table_row"]:
            start_idx = i
            while i < len(row_info) and row_info[i]["is_table_row"]:
                i += 1
            end_idx = i
            table_regions.append((start_idx, end_idx))
        else:
            i += 1

    # Check if enough rows are table rows (at least 20%)
    total_table_rows = sum(end - start for start, end in table_regions)
    if len(row_info) > 0 and total_table_rows / len(row_info) < 0.2:
        return None

    # Build output - collect table data first, then format with proper column widths
    result_lines = PdfTextParts(separator="\n")
    num_cols = len(global_columns)

    # Helper function to extract cells from a row
    def extract_cells(info: dict) -> list[str]:
        cells: list[str] = ["" for _ in range(num_cols)]
        for word in info["words"]:
            word_x = word["x0"]
            # Find the correct column using boundary ranges
            assigned_col = num_cols - 1  # Default to last column
            for col_idx in range(num_cols - 1):
                col_end = global_columns[col_idx + 1]
                if word_x < col_end - 20:
                    assigned_col = col_idx
                    break
            if cells[assigned_col]:
                cells[assigned_col] += " " + word["text"]
            else:
                cells[assigned_col] = word["text"]
        return cells

    # Process rows, collecting table data for proper formatting
    idx = 0
    while idx < len(row_info):
        info = row_info[idx]

        # Check if this row starts a table region
        table_region = None
        for start, end in table_regions:
            if idx == start:
                table_region = (start, end)
                break

        if table_region:
            start, end = table_region
            # Each column needs at least three characters plus spacing/pipes.
            # Include the separator row and newlines before allocating cells.
            row_count = end - start
            minimum_size = (6 * num_cols + 1) * (row_count + 1) + row_count
            result_lines.check_addition(minimum_size)

            # Collect all rows in this table
            table_data: list[list[str]] = []
            for table_idx in range(start, end):
                cells = extract_cells(row_info[table_idx])
                table_data.append(cells)

            # Calculate column widths for this table
            if table_data:
                col_widths = [
                    max(len(row[col]) for row in table_data) for col in range(num_cols)
                ]
                # Ensure minimum width of 3 for separator dashes
                col_widths = [max(w, 3) for w in col_widths]

                # Check padded table expansion before allocating its rows.
                row_size = sum(col_widths) + 3 * num_cols + 1
                result_lines.check_addition(
                    row_size * (len(table_data) + 1) + len(table_data)
                )

                # Format header row
                header = table_data[0]
                header_str = (
                    "| "
                    + " | ".join(
                        cell.ljust(col_widths[i]) for i, cell in enumerate(header)
                    )
                    + " |"
                )
                result_lines.append(header_str)

                # Format separator row
                separator = (
                    "| "
                    + " | ".join("-" * col_widths[i] for i in range(num_cols))
                    + " |"
                )
                result_lines.append(separator)

                # Format data rows
                for row in table_data[1:]:
                    row_str = (
                        "| "
                        + " | ".join(
                            cell.ljust(col_widths[i]) for i, cell in enumerate(row)
                        )
                        + " |"
                    )
                    result_lines.append(row_str)

            idx = end  # Skip to end of table region
        else:
            # Check if we're inside a table region (not at start)
            in_table = False
            for start, end in table_regions:
                if start < idx < end:
                    in_table = True
                    break

            if not in_table:
                # Non-table content
                result_lines.append(info["text"])
            idx += 1

    return result_lines.join()


def _extract_tables_from_words(page: Any) -> list[list[list[str]]]:
    """
    Extract tables from a PDF page by analyzing word positions.
    This handles borderless tables where words are aligned in columns.

    This function is designed for structured tabular data (like invoices),
    not for multi-column text layouts in scientific documents.
    """
    words = page.extract_words(keep_blank_chars=True, x_tolerance=3, y_tolerance=3)
    if not words:
        return []

    # Group words by their Y position (rows)
    y_tolerance = 5
    rows_by_y: dict[float, list[dict]] = {}
    for word in words:
        y_key = round(word["top"] / y_tolerance) * y_tolerance
        if y_key not in rows_by_y:
            rows_by_y[y_key] = []
        rows_by_y[y_key].append(word)

    # Sort rows by Y position
    sorted_y_keys = sorted(rows_by_y.keys())

    # Find potential column boundaries by analyzing x positions across all rows
    all_x_positions = []
    for words_in_row in rows_by_y.values():
        for word in words_in_row:
            all_x_positions.append(word["x0"])

    if not all_x_positions:
        return []

    # Cluster x positions to find column starts
    all_x_positions.sort()
    x_tolerance_col = 20
    column_starts: list[float] = []
    for x in all_x_positions:
        if not column_starts or x - column_starts[-1] > x_tolerance_col:
            column_starts.append(x)

    # Need at least 3 columns but not too many (likely text layout, not table)
    if len(column_starts) < 3 or len(column_starts) > 10:
        return []

    # Find rows that span multiple columns (potential table rows)
    table_rows = []
    for y_key in sorted_y_keys:
        words_in_row = sorted(rows_by_y[y_key], key=lambda w: w["x0"])

        # Assign words to columns
        row_data = [""] * len(column_starts)
        for word in words_in_row:
            # Find the closest column
            best_col = 0
            min_dist = float("inf")
            for i, col_x in enumerate(column_starts):
                dist = abs(word["x0"] - col_x)
                if dist < min_dist:
                    min_dist = dist
                    best_col = i

            if row_data[best_col]:
                row_data[best_col] += " " + word["text"]
            else:
                row_data[best_col] = word["text"]

        # Only include rows that have content in multiple columns
        non_empty = sum(1 for cell in row_data if cell.strip())
        if non_empty >= 2:
            table_rows.append(row_data)

    # Validate table quality - tables should have:
    # 1. Enough rows (at least 3 including header)
    # 2. Short cell content (tables have concise data, not paragraphs)
    # 3. Consistent structure across rows
    if len(table_rows) < 3:
        return []

    # Check if cells contain short, structured data (not long text)
    long_cell_count = 0
    total_cell_count = 0
    for row in table_rows:
        for cell in row:
            if cell.strip():
                total_cell_count += 1
                # If cell has more than 30 chars, it's likely prose text
                if len(cell.strip()) > 30:
                    long_cell_count += 1

    # If more than 30% of cells are long, this is probably not a table
    if total_cell_count > 0 and long_cell_count / total_cell_count > 0.3:
        return []

    return [table_rows]


class PdfConverter(DocumentConverter):
    """
    Converts PDFs to Markdown.
    Supports extracting tables into aligned Markdown format (via pdfplumber).
    Falls back to pdfminer if pdfplumber is missing or fails.
    """

    def accepts(
        self,
        file_stream: BinaryIO,
        stream_info: StreamInfo,
        **kwargs: Any,
    ) -> bool:
        mimetype = (stream_info.mimetype or "").lower()
        extension = (stream_info.extension or "").lower()

        if extension in ACCEPTED_FILE_EXTENSIONS:
            return not has_zip_header(file_stream)

        for prefix in ACCEPTED_MIME_TYPE_PREFIXES:
            if mimetype.startswith(prefix):
                return not has_zip_header(file_stream)

        return False

    def convert(
        self,
        file_stream: BinaryIO,
        stream_info: StreamInfo,
        **kwargs: Any,
    ) -> DocumentConverterResult:
        with pdf_context(kwargs.pop("pdf_limits", None)):
            return self._convert_pdf(file_stream, stream_info, **kwargs)

    def _convert_pdf(
        self,
        file_stream: BinaryIO,
        stream_info: StreamInfo,
        **kwargs: Any,
    ) -> DocumentConverterResult:
        if _dependency_exc_info is not None:
            assert _dependency_exc_info[1] is not None
            raise MissingDependencyException(
                MISSING_DEPENDENCY_MESSAGE.format(
                    converter=type(self).__name__,
                    extension=".pdf",
                    feature="pdf",
                )
            ) from _dependency_exc_info[1].with_traceback(
                _dependency_exc_info[2]
            )  # type: ignore[union-attr]

        assert isinstance(file_stream, io.IOBase)

        with read_pdf(file_stream) as pdf_bytes:
            try:
                # Close page caches promptly; character budgets cover allocation
                # within each page and all extraction passes in this conversion.
                markdown_chunks = PdfTextParts()
                form_page_count = 0
                with open_pdf(pdf_bytes) as pdf:
                    joiner = _PdfPageJoiner(markdown_chunks)
                    for page in pdf.pages:
                        try:
                            page_content = _extract_form_content_from_words(page)
                            blocks = getattr(page_content, "blocks", None)
                            if joiner.open_table is not None:
                                # Look again, now that a short continuation
                                # of the open table can be recognized.
                                blocks = (
                                    _extract_bordered_blocks(page, joiner.open_table)
                                    or blocks
                                )
                            if blocks is not None:
                                form_page_count += 1
                                joiner.add(blocks, page)
                                continue
                            joiner.flush()
                            if page_content is not None:
                                form_page_count += 1
                                if page_content.strip():
                                    markdown_chunks.append(page_content)
                            else:
                                text = page.extract_text()
                                if text and text.strip():
                                    markdown_chunks.append(text.strip())
                        finally:
                            page.close()
                    joiner.flush()

                # Retain pdfminer's prose spacing, with the same character budget.
                if form_page_count == 0:
                    pdf_bytes.seek(0)
                    markdown = extract_text(pdf_bytes)
                else:
                    markdown = markdown_chunks.join().strip()
            except ResourceLimitExceeded:
                raise
            except Exception:
                # Also detects a budget failure wrapped by a parser exception.
                pdf_budget().check()
                pdf_bytes.seek(0)
                markdown = extract_text(pdf_bytes)

            if not markdown:
                pdf_bytes.seek(0)
                markdown = extract_text(pdf_bytes)

        # Post-process to merge MasterFormat-style partial numbering with following text
        markdown = _merge_partial_numbering_lines(markdown)
        pdf_budget().output_size(len(markdown))

        return DocumentConverterResult(markdown=markdown)
