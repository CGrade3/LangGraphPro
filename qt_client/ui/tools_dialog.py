"""
tools_dialog.py
---------------
A searchable, dark-themed dialog that shows all @tool-decorated functions
discovered in the project's  src/agent/tools/  directory.

Layout
------
┌─────────────────────────────────────────────────────┐
│ 🔧 Available Tools  ·  <count> tools found          │
│ ┌──────────────────┬──────────────────────────────┐ │
│ │  🔍 [filter…]    │   🔧  tool_name              │ │
│ │ ─────────────── │   ─────────────────────────  │ │
│ │  🔧 tool_name   │   Description paragraph…     │ │
│ │  🔧 tool_name   │                              │ │
│ │  …              │   Parameters                 │ │
│ │                 │   ┌───────┬──────┬─────────┐ │ │
│ │                 │   │ name  │ type │ descr.  │ │ │
│ │                 │   └───────┴──────┴─────────┘ │ │
│ │                 │                              │ │
│ │                 │   Source: tool1.py           │ │
│ └──────────────── ┴──────────────────────────────┘ │
│                                      [  Close  ]    │
└─────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import html as _html

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

# ─────────────────────────────────────────────────────────────────────────────
# Shared style constants
# ─────────────────────────────────────────────────────────────────────────────

_DLG_STYLE = """
QDialog {
    background: #0d0d1e;
}
QLabel {
    color: #8090b0;
    background: transparent;
}
QLineEdit {
    background: #14142a;
    color: #d0d8ec;
    border: 1px solid #242440;
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 13px;
}
QLineEdit:focus { border-color: #2a4880; }
QListWidget {
    background: #0c0c1a;
    border: 1px solid #1e1e30;
    border-radius: 6px;
    outline: none;
    font-size: 13px;
}
QListWidget::item {
    padding: 8px 10px;
    color: #b0b8cc;
    border-radius: 4px;
}
QListWidget::item:hover {
    background: rgba(255,255,255,0.055);
    color: #d8e0f0;
}
QListWidget::item:selected {
    background: #163050;
    color: #c8e0ff;
}
QTextBrowser {
    background: #0d0d1e;
    color: #c8d0e0;
    border: none;
}
QScrollBar:vertical {
    background: #0d0d1e;
    width: 8px;
    border: none;
}
QScrollBar::handle:vertical {
    background: #2a2a40;
    border-radius: 4px;
    min-height: 20px;
}
QScrollBar::handle:vertical:hover { background: #3a3a60; }
QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical { height: 0; }
QDialogButtonBox QPushButton {
    background: #1a1a30;
    color: #a0b0c8;
    border: 1px solid #2a2a44;
    border-radius: 6px;
    padding: 5px 20px;
    font-size: 13px;
    min-width: 72px;
}
QDialogButtonBox QPushButton:hover {
    background: #1e2040;
    color: #d0e0f8;
    border-color: #3a4060;
}
QSplitter::handle { background: #1a1a30; width: 2px; }
"""

_HTML_HEAD = """
<html><head><style>
body {
  background:#0d0d1e; color:#c8d0e0;
  font-family:'Segoe UI',Arial,sans-serif;
  font-size:14px; margin:0; padding:16px 20px;
}
h2 {
  color:#4fc3f7; font-size:18px; margin:0 0 4px 0;
  font-weight:600; letter-spacing:.5px;
}
.src {
  color:#40506a; font-size:11px; margin:0 0 14px 0;
}
.desc {
  color:#b0bcd0; line-height:1.7; margin-bottom:18px;
  white-space:pre-wrap;
}
.section {
  color:#4878a8; font-size:10px; font-weight:bold;
  letter-spacing:1.5px; margin-bottom:8px;
}
table {
  border-collapse:collapse; width:100%; margin-bottom:14px;
}
th {
  background:#121228; color:#5080a0; font-size:11px;
  font-weight:bold; letter-spacing:.8px;
  padding:6px 10px; text-align:left;
  border-bottom:1px solid #1e1e38;
}
td {
  padding:7px 10px; color:#b0bcd0; font-size:13px;
  border-bottom:1px solid #14142a; vertical-align:top;
}
td.pname { color:#7cc8f0; font-family:monospace; font-size:12px; }
td.ptype { color:#9080c0; font-family:monospace; font-size:11px; }
.empty {
  color:#2a2a44; font-style:italic; text-align:center;
  margin-top:60px; font-size:15px;
}
</style></head><body>
"""


# ─────────────────────────────────────────────────────────────────────────────
# Dialog
# ─────────────────────────────────────────────────────────────────────────────

class ToolsDialog(QDialog):
    """
    Browsable tool-list dialog.

    Parameters
    ----------
    tools : list[dict]
        Output of ``api.tool_scanner.scan_tools()``.
    agent_name : str
        Displayed in the dialog title bar.
    parent : QWidget | None
    """

    def __init__(
        self,
        tools: list[dict],
        agent_name: str = "",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._all_tools = tools
        self._filtered: list[dict] = list(tools)

        title = f"🔧  Available Tools"
        if agent_name:
            title += f"  ·  {agent_name}"
        self.setWindowTitle(title)
        self.resize(860, 560)
        self.setMinimumSize(640, 400)
        self.setStyleSheet(_DLG_STYLE)

        self._build_ui()
        self._populate_list(tools)

    # ──────────────────────────────────────────────────────────────
    # UI construction
    # ──────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # ── Header ────────────────────────────────────────────────
        hdr = QHBoxLayout()
        title_lbl = QLabel(
            f"<span style='color:#4fc3f7; font-size:15px; font-weight:600;'>"
            f"🔧 Tools</span>"
            f"<span style='color:#40506a; font-size:12px;'>"
            f"  ·  {len(self._all_tools)} tool(s) found</span>"
        )
        title_lbl.setTextFormat(Qt.RichText)
        hdr.addWidget(title_lbl)
        hdr.addStretch()
        root.addLayout(hdr)

        # ── Splitter ──────────────────────────────────────────────
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left panel: search + list
        left = QWidget()
        left.setStyleSheet("background:#0a0a18;")
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(6)

        self._search = QLineEdit()
        self._search.setPlaceholderText("🔍  Filter tools…")
        self._search.textChanged.connect(self._on_filter)
        ll.addWidget(self._search)

        self._list = QListWidget()
        self._list.setFont(QFont("Segoe UI", 12))
        self._list.currentRowChanged.connect(self._on_tool_selected)
        ll.addWidget(self._list, 1)

        left.setMinimumWidth(200)
        left.setMaximumWidth(280)
        splitter.addWidget(left)

        # Right panel: detail browser
        self._detail = QTextBrowser()
        self._detail.setOpenExternalLinks(False)
        self._detail.setFont(QFont("Segoe UI", 13))
        self._detail.setHtml(
            _HTML_HEAD
            + "<p class='empty'>Select a tool to see its details.</p>"
            + "</body></html>"
        )
        splitter.addWidget(self._detail)
        splitter.setSizes([240, 620])
        root.addWidget(splitter, 1)

        # ── Buttons ───────────────────────────────────────────────
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    # ──────────────────────────────────────────────────────────────
    # Data helpers
    # ──────────────────────────────────────────────────────────────

    def _populate_list(self, tools: list[dict]) -> None:
        self._list.clear()
        for t in tools:
            item = QListWidgetItem(f"  🔧  {t['name']}")
            item.setToolTip(t.get("description", ""))
            self._list.addItem(item)
        if tools:
            self._list.setCurrentRow(0)
        else:
            self._detail.setHtml(
                _HTML_HEAD
                + "<p class='empty'>No @tool-decorated functions found.<br>"
                  "Make sure the current agent has a matching<br>"
                  "<code style='color:#6080a0'>src/&lt;graph_id&gt;/tools/*.py</code></p>"
                + "</body></html>"
            )

    def _on_filter(self, text: str) -> None:
        query = text.strip().lower()
        self._filtered = [
            t for t in self._all_tools
            if (query in t["name"].lower()
                or query in t.get("full_description", "").lower())
        ] if query else list(self._all_tools)
        self._populate_list(self._filtered)

    def _on_tool_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._filtered):
            return
        self._detail.setHtml(self._render_tool(self._filtered[row]))
        self._detail.verticalScrollBar().setValue(0)

    # ──────────────────────────────────────────────────────────────
    # HTML rendering
    # ──────────────────────────────────────────────────────────────

    def _render_tool(self, tool: dict) -> str:
        parts = [_HTML_HEAD]

        # Title
        name = _html.escape(tool["name"])
        parts.append(f"<h2>🔧 &nbsp;{name}</h2>")

        src = _html.escape(tool.get("source_file", ""))
        if src:
            parts.append(f"<p class='src'>📄 {src}</p>")

        # Description
        full_desc = tool.get("full_description") or tool.get("description", "")
        if full_desc:
            parts.append("<div class='section'>DESCRIPTION</div>")
            parts.append(
                f"<div class='desc'>{_html.escape(full_desc)}</div>"
            )

        # Parameters table
        params: list[dict] = tool.get("parameters", [])
        if params:
            parts.append("<div class='section'>PARAMETERS</div>")
            parts.append(
                "<table>"
                "<tr><th>Name</th><th>Type</th><th>Description</th></tr>"
            )
            for p in params:
                pname = _html.escape(p.get("name", ""))
                ptype = _html.escape(
                    p.get(
                        "type",
                        "")) or "<span style='color:#404060'>—</span>"
                pdesc = _html.escape(
                    p.get(
                        "description",
                        "")) or "<span style='color:#404060'>—</span>"
                parts.append(
                    f"<tr>"
                    f"<td class='pname'>{pname}</td>"
                    f"<td class='ptype'>{ptype}</td>"
                    f"<td>{pdesc}</td>"
                    f"</tr>"
                )
            parts.append("</table>")
        else:
            parts.append(
                "<p style='color:#404058; font-style:italic;'>"
                "No parameters.</p>"
            )

        parts.append("</body></html>")
        return "".join(parts)
