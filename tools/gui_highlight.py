"""Accurate syntax-span extraction for the GUI input viewer.

Spans are tuples ``(line, col, length, kind)`` with 0-based line/column, usable
directly by a QSyntaxHighlighter.  No Qt imports here, so this is unit-testable.
Python uses the stdlib tokenizer (multi-line strings, comments, decorators,
def/class names, builtins, self/cls, numbers); JSON has its own scanner; other
common repository formats (TOML/YAML/CSV/HTML/SQL/shell/Markdown) have
lightweight scanners.  The assembled prompt highlights code only inside known
file blocks and leaves prose uncoloured (no false Python keywords in prose).
"""
from __future__ import annotations

import builtins
import io
import keyword
import re
import tokenize
from pathlib import Path

_BUILTINS = set(dir(builtins)) - {
    "__name__", "__doc__", "__package__", "__loader__", "__spec__",
    "__build_class__", "__import__", "__debug__",
}
_STRING_TYPES = {tokenize.STRING}
for _name in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END"):
    _v = getattr(tokenize, _name, None)
    if _v is not None:
        _STRING_TYPES.add(_v)
_COMMENT_TYPE = tokenize.COMMENT
_NUMBER_TYPE = tokenize.NUMBER
_NAME_TYPE = tokenize.NAME
_DECORATOR_RE = re.compile(r"^(\s*)(@[\w.]+)")
_JSON_STR_RE = re.compile(r'"(?:[^"\\]|\\.)*"')
_TOML_STR_RE = re.compile(r'"(?:[^"\\]|\\.)*"|\'[^\']*\'')
_NUM_TAIL_RE = re.compile(r"-?\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b")
_SQL_KEYWORDS = {
    "ADD", "ALL", "ALTER", "AND", "AS", "ASC", "AUTOINCREMENT", "BETWEEN", "BY",
    "CASCADE", "CASE", "CHECK", "COLLATE", "COMMIT", "CONSTRAINT", "CREATE",
    "DEFAULT", "DELETE", "DESC", "DISTINCT", "DROP", "ELSE", "END", "EXISTS",
    "FOREIGN", "FROM", "GROUP", "HAVING", "IF", "IN", "INDEX", "INSERT", "INTO",
    "IS", "JOIN", "KEY", "LEFT", "LIKE", "LIMIT", "NOT", "NULL", "OFFSET", "ON",
    "OR", "ORDER", "PRIMARY", "REFERENCES", "REPLACE", "ROLLBACK", "SELECT",
    "SET", "TABLE", "TEMP", "TEMPORARY", "THEN", "TRANSACTION", "UNIQUE",
    "UPDATE", "USING", "VALUES", "VIEW", "WHEN", "WHERE",
}
_SHELL_KEYWORDS = {
    "if", "then", "else", "elif", "fi", "for", "while", "do", "done", "case",
    "esac", "function", "param", "return", "exit", "set", "goto", "call", "echo",
    "in", "foreach", "begin", "process", "end", "try", "catch", "finally",
    "local", "export", "source", "true", "false",
}


def _add_token_spans(spans: list, lines: list[str], typ: int, string: str,
                     sr: int, sc: int, er: int, ec: int, kind: str) -> None:
    if sr == er:
        if ec > sc:
            spans.append((sr - 1, sc, ec - sc, kind))
        return
    for row in range(sr, er + 1):
        start_col = sc if row == sr else 0
        if row == er:
            end_col = ec
        else:
            end_col = len(lines[row - 1]) if row - 1 < len(lines) else 0
        if end_col > start_col:
            spans.append((row - 1, start_col, end_col - start_col, kind))


def _free(a: int, b: int, occupied: list[tuple[int, int]]) -> bool:
    return not any(not (b <= s or a >= e) for s, e in occupied)


def _fallback_python_spans(text: str) -> list[tuple[int, int, int, str]]:
    """Regex scanner used when the snippet is incomplete (e.g. truncated file)."""
    spans: list[tuple[int, int, int, str]] = []
    lines = text.splitlines()
    triple: str | None = None
    for i, line in enumerate(lines):
        occupied: list[tuple[int, int]] = []
        if triple is not None:
            end = line.find(triple)
            if end >= 0:
                spans.append((i, 0, end + 3, "string"))
                occupied.append((0, end + 3))
                triple = None
                col = end + 3
            else:
                spans.append((i, 0, len(line), "string"))
                continue
        else:
            col = 0
        j = col
        while j < len(line):
            if line[j] == "#":
                spans.append((i, j, len(line) - j, "comment"))
                occupied.append((j, len(line)))
                break
            matched_triple = None
            for q in ('"""', "'''"):
                if line.startswith(q, j):
                    matched_triple = q
                    break
            if matched_triple is not None:
                q = matched_triple
                end = line.find(q, j + 3)
                if end >= 0:
                    spans.append((i, j, end + 3 - j, "string"))
                    occupied.append((j, end + 3))
                    j = end + 3
                    continue
                spans.append((i, j, len(line) - j, "string"))
                occupied.append((j, len(line)))
                triple = q
                break
            if line[j] in ('"', "'"):
                q = line[j]
                k = j + 1
                while k < len(line):
                    if line[k] == "\\":
                        k += 2
                        continue
                    if line[k] == q:
                        k += 1
                        break
                    k += 1
                end = min(len(line), k)
                spans.append((i, j, end - j, "string"))
                occupied.append((j, end))
                j = end
                continue
            j += 1

        for m in re.finditer(r"\b[A-Za-z_]\w*\b", line):
            if not _free(m.start(), m.end(), occupied):
                continue
            w = m.group(0)
            if keyword.iskeyword(w):
                kind = "keyword"
            elif w in ("self", "cls"):
                kind = "self"
            elif w in _BUILTINS:
                kind = "builtin"
            else:
                continue
            spans.append((i, m.start(), len(w), kind))
        for m in re.finditer(r"\b\d[\w.]*\b", line):
            if not _free(m.start(), m.end(), occupied):
                continue
            spans.append((i, m.start(), m.end() - m.start(), "number"))
        dm = _DECORATOR_RE.match(line)
        if dm:
            spans.append((i, len(dm.group(1)), len(dm.group(2)), "decorator"))
    return spans


def python_spans(text: str) -> list[tuple[int, int, int, str]]:
    """Tokenize Python and return highlight spans."""
    if not text:
        return []
    lines = text.splitlines()
    spans: list[tuple[int, int, int, str]] = []
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except Exception:
        return _fallback_python_spans(text)
    prev = None
    for tok in toks:
        typ = tok.type
        s = tok.string
        sr, sc = tok.start
        er, ec = tok.end
        kind = None
        if typ == _COMMENT_TYPE:
            kind = "comment"
        elif typ in _STRING_TYPES:
            kind = "string"
        elif typ == _NUMBER_TYPE:
            kind = "number"
        elif typ == _NAME_TYPE:
            if keyword.iskeyword(s):
                kind = "keyword"
            elif s in ("self", "cls"):
                kind = "self"
            elif prev is not None and prev.type == _NAME_TYPE and prev.string == "def":
                kind = "defname"
            elif prev is not None and prev.type == _NAME_TYPE and prev.string == "class":
                kind = "classname"
            elif s in _BUILTINS:
                kind = "builtin"
        if kind:
            _add_token_spans(spans, lines, typ, s, sr, sc, er, ec, kind)
        if typ not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
                       tokenize.DEDENT, tokenize.ENDMARKER, tokenize.ENCODING):
            prev = tok
    for i, line in enumerate(lines):
        m = _DECORATOR_RE.match(line)
        if m:
            spans.append((i, len(m.group(1)), len(m.group(2)), "decorator"))
    return spans


def json_spans(text: str) -> list[tuple[int, int, int, str]]:
    """Spans for JSON: keys, string values, numbers, true/false/null."""
    spans: list[tuple[int, int, int, str]] = []
    for i, line in enumerate(text.splitlines()):
        covered: list[tuple[int, int]] = []
        key_ranges: list[tuple[int, int]] = []
        for m in re.finditer(r'"((?:[^"\\]|\\.)*)"\s*:', line):
            q_end = m.start() + len(m.group(1)) + 2
            spans.append((i, m.start(), q_end - m.start(), "key"))
            key_ranges.append((m.start(), q_end))
            covered.append((m.start(), q_end))
        for m in _JSON_STR_RE.finditer(line):
            if any(not (m.end() <= s or m.start() >= e) for s, e in key_ranges):
                continue
            spans.append((i, m.start(), m.end() - m.start(), "string"))
            covered.append((m.start(), m.end()))
        for m in re.finditer(r"\b(?:true|false|null)\b", line):
            if not _free(m.start(), m.end(), covered):
                continue
            spans.append((i, m.start(), m.end() - m.start(), "keyword"))
        for m in _NUM_TAIL_RE.finditer(line):
            if not _free(m.start(), m.end(), covered):
                continue
            spans.append((i, m.start(), m.end() - m.start(), "number"))
    return spans


def markdown_spans(text: str) -> list[tuple[int, int, int, str]]:
    """Light Markdown highlighting for specs and planned-changes notes.

    Handles headings, list bullets, inline code, bold, and fenced code blocks
    (Python/JSON fences are highlighted with the matching language scanner).
    """
    spans: list[tuple[int, int, int, str]] = []
    lines = text.splitlines()
    fence: str | None = None
    fence_lang = ""
    fence_start = 0
    fence_lines: list[str] = []
    for i, line in enumerate(lines):
        fm = re.match(r"^(\s*)(```+|~~~+)\s*([A-Za-z0-9_+-]*)\s*$", line)
        if fence is not None:
            if fm and fm.group(2)[0] == fence[0] and len(fm.group(2)) >= len(fence) \
                    and not fm.group(3):
                _markdown_code_block(spans, fence_lines, fence_start, fence_lang)
                spans.append((i, fm.start(2), len(fm.group(2)), "code"))
                fence = None
                fence_lines = []
                continue
            fence_lines.append(line)
            continue
        if fm:
            fence = fm.group(2)
            fence_lang = fm.group(3).lower()
            fence_start = i + 1
            fence_lines = []
            spans.append((i, fm.start(2), len(fm.group(2)), "code"))
            continue
        if re.match(r"^\s*#{1,6}\s", line):
            spans.append((i, 0, len(line.rstrip()), "heading"))
            continue
        m = re.match(r"^(\s*)([-*+]|\d+\.)\s", line)
        if m:
            spans.append((i, m.start(2), len(m.group(2)), "bullet"))
        for m in re.finditer(r"`[^`]+`", line):
            spans.append((i, m.start(), m.end() - m.start(), "code"))
        for m in re.finditer(r"\*\*[^*]+\*\*", line):
            spans.append((i, m.start(), m.end() - m.start(), "bold"))
    if fence is not None and fence_lines:
        _markdown_code_block(spans, fence_lines, fence_start, fence_lang)
    return spans


def _markdown_code_block(spans: list, block_lines: list[str], start_line: int,
                         lang: str) -> None:
    if not block_lines:
        return
    body = "\n".join(block_lines)
    sub: list[tuple[int, int, int, str]] = []
    if lang in ("py", "python"):
        sub = python_spans(body)
    elif lang in ("json", "jsonl"):
        sub = json_spans(body)
    elif lang in ("toml", "ini"):
        sub = toml_spans(body)
    elif lang in ("yml", "yaml"):
        sub = yaml_spans(body)
    elif lang in ("sh", "bash", "shell", "ps1", "powershell", "bat", "cmd"):
        sub = shell_spans(body)
    elif lang in ("sql",):
        sub = sql_spans(body)
    elif lang in ("html", "xml", "svg"):
        sub = html_spans(body)
    if sub:
        for li, col, length, kind in sub:
            if 0 <= li < len(block_lines):
                spans.append((start_line + li, col, length, kind))
    else:
        for li, ln in enumerate(block_lines):
            if ln.strip():
                spans.append((start_line + li, 0, len(ln), "code"))


def _toml_comments_and_strings(line: str):
    """Return (string_spans, comment_start_or_None) for one TOML-like line."""
    str_spans: list[tuple[int, int]] = []
    for m in _TOML_STR_RE.finditer(line):
        str_spans.append((m.start(), m.end()))
    comment = None
    in_str = False
    quote = ""
    esc = False
    for idx, ch in enumerate(line):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\" and quote == '"':
                esc = True
            elif ch == quote:
                in_str = False
            continue
        if ch in ('"', "'"):
            in_str = True
            quote = ch
        elif ch == "#":
            comment = idx
            break
    return str_spans, comment


def toml_spans(text: str) -> list[tuple[int, int, int, str]]:
    """Spans for TOML/INI: tables, keys, strings, booleans, numbers, comments."""
    spans: list[tuple[int, int, int, str]] = []
    for i, line in enumerate(text.splitlines()):
        str_spans, comment = _toml_comments_and_strings(line)
        if comment is not None:
            spans.append((i, comment, len(line) - comment, "comment"))
        code_end = comment if comment is not None else len(line)
        code = line[:code_end]
        sm = re.match(r"^\s*(\[\[?[^\]]+\]\]?)\s*$", code)
        if sm:
            spans.append((i, sm.start(1), len(sm.group(1)), "label"))
            continue
        km = re.match(r"^\s*([A-Za-z0-9_.\-]+|\"[^\"]+\"|'[^']+')\s*=", code)
        key_span: tuple[int, int] | None = None
        key_end = 0
        if km:
            key_span = (km.start(1), km.end(1))
            spans.append((i, key_span[0], key_span[1] - key_span[0], "key"))
            key_end = km.end()
        occupied = list(str_spans)
        for s, e in str_spans:
            if key_span is not None and s >= key_span[0] and e <= key_span[1]:
                continue
            if e <= code_end:
                spans.append((i, s, e - s, "string"))
        for m in re.finditer(r"\b(?:true|false)\b", code[key_end:], re.I):
            a, b = key_end + m.start(), key_end + m.end()
            if _free(a, b, occupied):
                spans.append((i, a, b - a, "keyword"))
        for m in re.finditer(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?)?\b", code):
            if _free(m.start(), m.end(), occupied):
                spans.append((i, m.start(), m.end() - m.start(), "number"))
                occupied.append((m.start(), m.end()))
        for m in _NUM_TAIL_RE.finditer(code, max(key_end, 0)):
            if _free(m.start(), m.end(), occupied):
                spans.append((i, m.start(), m.end() - m.start(), "number"))
    return spans


def yaml_spans(text: str) -> list[tuple[int, int, int, str]]:
    """Spans for YAML: keys, list bullets, strings, numbers, booleans, comments."""
    spans: list[tuple[int, int, int, str]] = []
    for i, line in enumerate(text.splitlines()):
        str_spans, comment = _toml_comments_and_strings(line)
        if comment is not None:
            spans.append((i, comment, len(line) - comment, "comment"))
        code_end = comment if comment is not None else len(line)
        code = line[:code_end]
        km = re.match(r"^(\s*)(?:-\s+)?([A-Za-z0-9_.\-/]+)\s*:(?=\s|$)", code)
        if km:
            spans.append((i, km.start(2), len(km.group(2)), "key"))
            spans.append((i, km.end() - 1, 1, "bullet"))
        lm = re.match(r"^(\s*)(-\s)", code)
        if lm:
            spans.append((i, lm.start(2), 1, "bullet"))
        occupied = list(str_spans)
        for s, e in str_spans:
            if e <= code_end:
                spans.append((i, s, e - s, "string"))
        for m in re.finditer(r"\b(?:true|false|null|yes|no|on|off)\b", code, re.I):
            if _free(m.start(), m.end(), occupied):
                spans.append((i, m.start(), m.end() - m.start(), "keyword"))
        for m in _NUM_TAIL_RE.finditer(code):
            if _free(m.start(), m.end(), occupied):
                spans.append((i, m.start(), m.end() - m.start(), "number"))
    return spans


def _csv_cells(line: str) -> list[tuple[int, int, str]]:
    """Split one CSV line into (start, end, text) cells honouring quotes."""
    cells: list[tuple[int, int, str]] = []
    i = 0
    n = len(line)
    while i <= n:
        start = i
        if i < n and line[i] == '"':
            i += 1
            while i < n:
                if line[i] == '"':
                    if i + 1 < n and line[i + 1] == '"':
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            j = line.find(",", i)
            end = n if j < 0 else j
            cells.append((start, end, line[start:end]))
            i = end
        else:
            j = line.find(",", i)
            end = n if j < 0 else j
            cells.append((start, end, line[start:end]))
            i = end
        if i >= n:
            break
        i += 1
        if i == n:
            cells.append((n, n, ""))
            break
    return cells


def csv_spans(text: str) -> list[tuple[int, int, int, str]]:
    """CSV: header row cells as keys; numeric/quoted cells highlighted."""
    spans: list[tuple[int, int, int, str]] = []
    lines = text.splitlines()
    saw_header = False
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        cells = _csv_cells(line)
        if not saw_header:
            saw_header = True
            for s, e, cell in cells:
                if e > s:
                    spans.append((i, s, e - s, "key"))
            continue
        for s, e, cell in cells:
            if e <= s:
                continue
            stripped = cell.strip()
            if not stripped:
                continue
            if cell.lstrip().startswith('"'):
                spans.append((i, s, e - s, "string"))
            elif re.fullmatch(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", stripped):
                off = s + cell.index(stripped)
                spans.append((i, off, len(stripped), "number"))
    return spans


def html_spans(text: str) -> list[tuple[int, int, int, str]]:
    """HTML/XML tags, attribute names and attribute values (single line)."""
    spans: list[tuple[int, int, int, str]] = []
    for i, line in enumerate(text.splitlines()):
        for cm in re.finditer(r"<!--.*?-->", line):
            spans.append((i, cm.start(), cm.end() - cm.start(), "comment"))
        for tm in re.finditer(r"<(?:!DOCTYPE\b[^>]*|/?[A-Za-z][^>]*)>", line):
            start = tm.start()
            end = tm.end()
            if line.startswith("<!--", start):
                continue
            head = re.match(r"<(/?)([A-Za-z][\w:.-]*)", tm.group(0))
            if not head:
                continue
            name_start = start + len(head.group(1)) + 1
            spans.append((i, name_start, len(head.group(2)), "keyword"))
            inner = tm.group(0)[head.end() - start: -1]
            for am in re.finditer(
                    r"([A-Za-z_:][-A-Za-z0-9_:.]*)\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s>]+)",
                    inner):
                a_start = head.end() + am.start(1)
                spans.append((i, a_start, len(am.group(1)), "key"))
                v_start = head.end() + am.start(2)
                spans.append((i, v_start, len(am.group(2)), "string"))
    return spans


def sql_spans(text: str) -> list[tuple[int, int, int, str]]:
    """SQL keywords, strings, comments and numbers."""
    spans: list[tuple[int, int, int, str]] = []
    for i, line in enumerate(text.splitlines()):
        str_matches = list(re.finditer(r"'(?:[^']|'')*'", line))
        str_ranges = [(m.start(), m.end()) for m in str_matches]
        dash = -1
        for m in re.finditer(r"--", line):
            if _free(m.start(), m.end(), str_ranges):
                dash = m.start()
                break
        code_end = dash if dash >= 0 else len(line)
        for m in str_matches:
            if m.end() <= code_end:
                spans.append((i, m.start(), m.end() - m.start(), "string"))
        if dash >= 0:
            spans.append((i, dash, len(line) - dash, "comment"))
        for m in re.finditer(r"\b[A-Za-z_][A-Za-z0-9_]*\b", line[:code_end]):
            if not _free(m.start(), m.end(), str_ranges):
                continue
            if m.group(0).upper() in _SQL_KEYWORDS:
                spans.append((i, m.start(), m.end() - m.start(), "keyword"))
        for m in _NUM_TAIL_RE.finditer(line[:code_end]):
            if not _free(m.start(), m.end(), str_ranges):
                continue
            spans.append((i, m.start(), m.end() - m.start(), "number"))
    return spans


def shell_spans(text: str) -> list[tuple[int, int, int, str]]:
    """PowerShell / cmd / sh: comments, strings, variables, keywords, numbers."""
    spans: list[tuple[int, int, int, str]] = []
    for i, line in enumerate(text.splitlines()):
        str_ranges: list[tuple[int, int]] = []
        occupied: list[tuple[int, int]] = []
        for m in re.finditer(r'"(?:[^"`]|`.|\\.)*"|\'[^\']*\'', line):
            spans.append((i, m.start(), m.end() - m.start(), "string"))
            str_ranges.append((m.start(), m.end()))
            occupied.append((m.start(), m.end()))
        comment = None
        stripped = line.lstrip()
        if stripped.startswith("#") or stripped.lower().startswith("rem ") \
                or stripped.startswith("::"):
            comment = len(line) - len(stripped)
        else:
            for m in re.finditer(r"(?<!\S)#", line):
                if _free(m.start(), len(line), str_ranges):
                    comment = m.start()
                    break
        code_end = comment if comment is not None else len(line)
        if comment is not None:
            spans.append((i, comment, len(line) - comment, "comment"))
        for m in re.finditer(r"\$[A-Za-z_][\w]*|%[A-Za-z_][\w]*%", line[:code_end]):
            spans.append((i, m.start(), m.end() - m.start(), "self"))
        for m in re.finditer(r"\b[A-Za-z_][A-Za-z0-9_-]*\b", line[:code_end]):
            if not _free(m.start(), m.end(), occupied):
                continue
            if m.group(0).lower() in _SHELL_KEYWORDS or m.group(0).lower() in ("true", "false"):
                spans.append((i, m.start(), m.end() - m.start(), "keyword"))
        for m in _NUM_TAIL_RE.finditer(line[:code_end]):
            if not _free(m.start(), m.end(), occupied):
                continue
            spans.append((i, m.start(), m.end() - m.start(), "number"))
    return spans


def spans_for_file(rel: str, text: str) -> list[tuple[int, int, int, str]]:
    """Choose the language highlighter from a file path."""
    ext = Path(str(rel)).suffix.lower()
    if ext in (".py", ".pyw"):
        return python_spans(text)
    if ext in (".json", ".jsonl"):
        return json_spans(text)
    if ext in (".md", ".markdown", ".rst", ".txt"):
        return markdown_spans(text)
    if ext in (".toml", ".ini", ".cfg"):
        return toml_spans(text)
    if ext in (".yaml", ".yml"):
        return yaml_spans(text)
    if ext == ".csv":
        return csv_spans(text)
    if ext in (".html", ".htm", ".xml", ".svg"):
        return html_spans(text)
    if ext == ".sql":
        return sql_spans(text)
    if ext in (".ps1", ".cmd", ".bat", ".sh"):
        return shell_spans(text)
    return []


FILE_HEADER_RE = re.compile(r"^===== FILE: (.+?) =====\s*$")


def _api_spans(lines: list[str]) -> list[tuple[int, int, int, str]]:
    """Highlight API index lines: each signature is tokenized like Python."""
    spans: list[tuple[int, int, int, str]] = []
    for li, line in enumerate(lines):
        stripped = line.lstrip()
        if not stripped:
            continue
        indent = len(line) - len(stripped)
        if stripped.endswith(":") and "(" not in stripped:
            spans.append((li, indent, len(stripped), "label"))
            continue
        for sub_li, col, length, kind in python_spans(stripped):
            if sub_li == 0:
                spans.append((li, indent + col, length, kind))
    return spans


def _lang_spans_for_line_strip(lines: list[str], path: str) -> list[tuple[int, int, int, str]]:
    text = "\n".join(lines)
    return spans_for_file(path, text)


def prompt_spans(text: str, blocks: list[dict] | None = None) -> list[tuple[int, int, int, str]]:
    """Highlight structured blocks inside an assembled prompt.

    ``blocks`` is the explicit list emitted by ``build_input_preview``:
    ``{path, start, end, header?}`` with 0-based inclusive/exclusive line
    ranges.  Without ``blocks``, file blocks are inferred from ``FILE:``
    headers (last block extends to the next header or end of text).  Code is
    highlighted only inside blocks; prose outside is Markdown-highlighted and
    never gets Python keyword colours by accident.
    """
    lines = text.splitlines()
    if not lines:
        return []
    if blocks is None:
        headers: list[tuple[int, str]] = []
        for i, line in enumerate(lines):
            m = FILE_HEADER_RE.match(line)
            if m:
                headers.append((i, m.group(1)))
        blocks = []
        for idx, (start, rel) in enumerate(headers):
            end = headers[idx + 1][0] if idx + 1 < len(headers) else len(lines)
            blocks.append({"path": rel, "header": start, "start": start + 1, "end": end})

    spans: list[tuple[int, int, int, str]] = []
    covered: set[int] = set()
    for b in blocks:
        start = max(0, int(b.get("start", 0)))
        end = min(len(lines), int(b.get("end", start)))
        header = b.get("header")
        if header is not None and 0 <= int(header) < len(lines):
            hi = int(header)
            spans.append((hi, 0, len(lines[hi]), "fileheader"))
            covered.add(hi)
        if start >= end:
            continue
        body_lines = lines[start:end]
        lang = str(b.get("lang") or "")
        path = str(b.get("path") or "")
        if lang == "api":
            sub = _api_spans(body_lines)
        elif lang == "md":
            sub = markdown_spans("\n".join(body_lines))
        elif path:
            sub = _lang_spans_for_line_strip(body_lines, path)
        else:
            sub = []
        for li, col, length, kind in sub:
            if 0 <= li < len(body_lines):
                spans.append((start + li, col, length, kind))
        covered.update(range(start, end))

    # Markdown-highlight free prose in contiguous ranges outside blocks.
    seg_start: int | None = None
    for i in range(len(lines) + 1):
        free = i < len(lines) and i not in covered and bool(lines[i].strip())
        if free and seg_start is None:
            seg_start = i
        elif not free and seg_start is not None:
            seg = "\n".join(lines[seg_start:i])
            for li, col, length, kind in markdown_spans(seg):
                spans.append((seg_start + li, col, length, kind))
            seg_start = None

    for i, line in enumerate(lines):
        if i in covered or not line.strip():
            continue
        stripped = line.rstrip()
        if stripped.endswith(":") and len(stripped) <= 120 and not stripped.startswith(("-", "*", '"')):
            spans.append((i, 0, len(stripped), "label"))
    return spans
