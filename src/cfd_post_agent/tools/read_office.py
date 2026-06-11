"""
Office / document file reader.
Supports: .docx (Word), .xlsx/.xls (Excel), .txt, .dat (text), .pdf, .md
Returns structured JSON content.
"""
import json
from pathlib import Path


def _read_word(path: Path) -> dict:
    import docx
    doc = docx.Document(str(path))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    tables = []
    for table in doc.tables:
        rows = [[cell.text for cell in row.cells] for row in table.rows]
        tables.append(rows)
    return {"paragraphs": paragraphs, "tables": tables}


def _read_excel(path: Path) -> dict:
    import openpyxl
    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    sheets = {}
    for name in wb.sheetnames:
        ws = wb[name]
        rows = []
        for row in ws.iter_rows(values_only=True):
            rows.append([str(v) if v is not None else "" for v in row])
        sheets[name] = rows
    wb.close()
    return {"sheets": sheets}


def _read_text(path: Path) -> dict:
    encodings = ["utf-8", "gbk", "gb2312", "utf-16", "latin-1"]
    for enc in encodings:
        try:
            text = path.read_text(encoding=enc)
            lines = text.splitlines()
            return {"encoding": enc, "lines": lines, "line_count": len(lines)}
        except (UnicodeDecodeError, LookupError):
            continue
    return {"error": "无法解码文件，尝试了所有常见编码"}


def _read_markdown(path: Path) -> dict:
    encodings = ["utf-8", "gbk", "gb2312", "utf-16", "latin-1"]
    for enc in encodings:
        try:
            text = path.read_text(encoding=enc)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    else:
        return {"error": "无法解码文件，尝试了所有常见编码"}

    lines = text.splitlines()
    headings, code_blocks, current_block = [], [], []
    in_code = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            if in_code:
                code_blocks.append("\n".join(current_block))
                current_block = []
            in_code = not in_code
        elif in_code:
            current_block.append(line)
        elif stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            headings.append({"level": level,
                             "text": stripped.lstrip("#").strip()})
    return {
        "encoding": enc,
        "line_count": len(lines),
        "headings": headings,
        "code_block_count": len(code_blocks),
        "code_blocks": code_blocks,
        "raw": text,
    }


def _read_pdf(path: Path) -> dict:
    import fitz  # pymupdf
    doc = fitz.open(str(path))
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text()
        pages.append({"page": i + 1, "text": text})
    doc.close()
    return {"page_count": len(pages), "pages": pages}


_READERS = {
    ".docx": _read_word,
    ".doc": _read_word,
    ".xlsx": _read_excel,
    ".xls": _read_excel,
    ".txt": _read_text,
    ".dat": _read_text,
    ".pdf": _read_pdf,
    ".md": _read_markdown,
}


def read_office(file_path: str) -> str:
    """
    Read a document file and return its content as JSON.

    Supported formats:
        .docx / .doc  → paragraphs + tables
        .xlsx / .xls  → sheets with rows
        .txt / .dat   → lines (auto-detect encoding)
        .pdf          → text per page
        .md           → headings, code blocks, raw text

    Args:
        file_path: 文件路径

    Returns:
        JSON 字符串，包含 file_type 和对应内容
    """
    path = Path(file_path)
    if not path.is_file():
        return json.dumps({"error": f"文件不存在: {file_path}"}, ensure_ascii=False)

    ext = path.suffix.lower()
    reader = _READERS.get(ext)
    if reader is None:
        return json.dumps(
            {"error": f"不支持的格式: {ext}，支持: {list(_READERS.keys())}"},
            ensure_ascii=False,
        )

    try:
        content = reader(path)
        content["file_type"] = ext.lstrip(".")
        content["file_name"] = path.name
        return json.dumps(content, ensure_ascii=False, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)


if __name__ == "__main__":
    res = read_office(
        r"G:\GitCPro\post-sim-parse-main\天行算例说明.md")
    print(res)
