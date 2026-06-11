"""
agent_picker_dialog.py
----------------------
Modal dialog for browsing all agents available on the LangGraph server
and adding one to the user's personal agent list.

Layout
------
┌──────────────────────────────────────────────────────────┐
│  🤖 Add Agent from Pool                                  │
│  ┌──────────────────┬────────────────────────────────┐  │
│  │  🔍 [filter…]    │  🤖 agent_name                 │  │
│  │ ──────────────── │  ─────────────────────────     │  │
│  │  🤖 name         │  Graph:  weather_graph          │  │
│  │  🤖 name         │  ID:     abc-123                │  │
│  │  …               │                                 │  │
│  │                  │  DESCRIPTION                    │  │
│  │                  │  <description text>             │  │
│  └──────────────────┴────────────────────────────────┘  │
│  [⚠ error message if any]                               │
│                          [ Add to My Agents ]  [ Cancel ]│
└──────────────────────────────────────────────────────────┘

Flow
----
1. User selects an agent and clicks "Add to My Agents".
2. The button is disabled and shows "⏳  Adding…".
3. A background QThread calls user_api.add_user_agent().
4. On SUCCESS  → emit agent_added(agent_dict) → dialog closes (accept).
5. On FAILURE  → show inline error label, re-enable the button.
"""

from __future__ import annotations

import html as _html

from PyQt5.QtCore import QObject, QThread, Qt, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

import api.user_api as _user_api

# ─────────────────────────────────────────────────────────────────────────────
# Style
# ─────────────────────────────────────────────────────────────────────────────

_DLG_STYLE = """
QDialog { background: #0d0d1e; }
QLabel  { color: #8090b0; background: transparent; }
QLineEdit {
    background: #14142a; color: #d0d8ec;
    border: 1px solid #242440; border-radius: 6px;
    padding: 5px 10px; font-size: 13px;
}
QLineEdit:focus { border-color: #2a4880; }
QListWidget {
    background: #0c0c1a; border: 1px solid #1e1e30;
    border-radius: 6px; outline: none; font-size: 13px;
}
QListWidget::item { padding: 9px 10px; color: #b0b8cc; border-radius: 4px; }
QListWidget::item:hover { background: rgba(255,255,255,0.055); color: #d8e0f0; }
QListWidget::item:selected { background: #163050; color: #c8e0ff; }
QTextBrowser { background: #0d0d1e; color: #c8d0e0; border: none; }
QScrollBar:vertical { background: #0d0d1e; width: 8px; border: none; }
QScrollBar::handle:vertical {
    background: #2a2a40; border-radius: 4px; min-height: 20px;
}
QScrollBar::handle:vertical:hover { background: #3a3a60; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QSplitter::handle { background: #1a1a30; width: 2px; }
QPushButton {
    background: #1a1a30; color: #a0b0c8;
    border: 1px solid #2a2a44; border-radius: 6px;
    padding: 6px 18px; font-size: 13px; min-width: 80px;
}
QPushButton:hover { background: #1e2040; color: #d0e0f8; border-color: #3a4060; }
QPushButton:pressed { background: #0c3a60; }
QPushButton#add_btn {
    background: #0c5a8e; color: #e8f4ff; border: none;
}
QPushButton#add_btn:hover { background: #1070aa; }
QPushButton#add_btn:disabled { background: #141424; color: #404050; border: none; }
"""

_HTML_HEAD = """
<html><head><style>
body {
  background:#0d0d1e; color:#c8d0e0;
  font-family:'Segoe UI',Arial,sans-serif;
  font-size:14px; margin:0; padding:16px 20px;
}
h2 { color:#4fc3f7; font-size:17px; margin:0 0 6px 0; font-weight:600; }
.meta { color:#40506a; font-size:11px; margin-bottom:14px; }
.meta span { color:#607090; margin-right:18px; }
.section { color:#4878a8; font-size:10px; font-weight:bold;
           letter-spacing:1.5px; margin-bottom:8px; }
.desc { color:#b0bcd0; line-height:1.7; white-space:pre-wrap; }
.empty { color:#2a2a44; font-style:italic; text-align:center;
         margin-top:60px; font-size:15px; }
</style></head><body>
"""


# ─────────────────────────────────────────────────────────────────────────────
# Background worker for the add call
# ─────────────────────────────────────────────────────────────────────────────

class _AddWorker(QObject):
    # Carries the newly-created user_agents row dict on success
    succeeded = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(
        self,
        user_id: int,
        agent_id: str,
        agent_name: str,
        description: str,
    ) -> None:
        super().__init__()
        self._user_id = user_id
        self._agent_id = agent_id
        self._agent_name = agent_name
        self._description = description

    def run(self) -> None:
        try:
            row = _user_api.add_user_agent(
                user_id=self._user_id,
                agent_id=self._agent_id,
                agent_name=self._agent_name,
                description=self._description,
            )
            # row is the server's user_agents record:
            # {id, user_id, agent_id, agent_name, description, pinned_at}
            self.succeeded.emit(row)
        except Exception as exc:
            self.failed.emit(str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# Dialog
# ─────────────────────────────────────────────────────────────────────────────

class AgentPickerDialog(QDialog):
    """
    Browse all server agents and pick one to add to the personal list.

    On success the ``agent_added`` signal is emitted with the agent dict
    *before* the dialog is accepted/closed.  The caller can connect to it
    to refresh the agent list in the main window.

    Parameters
    ----------
    agents:   list of agent dicts from the LangGraph server pool
    user_id:  the current user's id (needed to call add_user_agent)
    parent:   optional parent widget
    """

    # Emitted (with the agent dict) just before the dialog closes on success
    agent_added = pyqtSignal(dict)

    def __init__(
        self,
        agents: list[dict],
        user_id: int,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._all_agents = agents
        self._filtered: list[dict] = list(agents)
        self._user_id = user_id

        # kept alive so the QThread is not GC'd before it finishes
        self._add_thread: QThread | None = None
        self._add_worker: _AddWorker | None = None

        self.setWindowTitle("🤖  Add Agent from Pool")
        self.resize(820, 520)
        self.setMinimumSize(600, 380)
        self.setStyleSheet(_DLG_STYLE)
        self._build_ui()
        self._populate(agents)

    # ──────────────────────────────────────────────────────────────
    # Build
    # ──────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Header
        hdr_lbl = QLabel(
            "<span style='color:#4fc3f7;font-size:14px;font-weight:600;'>"
            "🤖 Agent Pool</span>"
            f"<span style='color:#40506a;font-size:12px;'>"
            f"  ·  {len(self._all_agents)} available</span>"
        )
        hdr_lbl.setTextFormat(Qt.RichText)
        root.addWidget(hdr_lbl)

        # Splitter
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left: search + list
        left = QWidget()
        left.setStyleSheet("background:#0a0a18;")
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(6)

        self._search = QLineEdit()
        self._search.setPlaceholderText("🔍  Filter agents…")
        self._search.textChanged.connect(self._on_filter)
        ll.addWidget(self._search)

        self._list = QListWidget()
        self._list.setFont(QFont("Segoe UI", 12))
        self._list.currentRowChanged.connect(self._on_select)
        ll.addWidget(self._list, 1)

        left.setMinimumWidth(200)
        left.setMaximumWidth(270)
        splitter.addWidget(left)

        # Right: detail
        self._detail = QTextBrowser()
        self._detail.setOpenExternalLinks(False)
        self._detail.setFont(QFont("Segoe UI", 13))
        self._detail.setHtml(
            _HTML_HEAD
            + "<p class='empty'>Select an agent to see details.</p>"
            + "</body></html>"
        )
        splitter.addWidget(self._detail)
        splitter.setSizes([230, 590])
        root.addWidget(splitter, 1)

        # Inline error label (hidden until an error occurs)
        self._error_lbl = QLabel("")
        self._error_lbl.setStyleSheet(
            "color: #e05050; font-size: 12px; padding: 2px 4px;"
        )
        self._error_lbl.setWordWrap(True)
        self._error_lbl.hide()
        root.addWidget(self._error_lbl)

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self._cancel_btn)

        self._add_btn = QPushButton("  ➕  Add to My Agents")
        self._add_btn.setObjectName("add_btn")
        self._add_btn.setEnabled(False)
        self._add_btn.clicked.connect(self._on_add)
        btn_row.addWidget(self._add_btn)

        root.addLayout(btn_row)

    # ──────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────

    def _populate(self, agents: list[dict]) -> None:
        self._list.clear()
        for ag in agents:
            name = self._get_name(ag)
            item = QListWidgetItem(f"  🤖  {name}")
            desc = self._get_desc(ag)
            item.setToolTip(desc[:120] if desc else ag.get("assistant_id", ""))
            self._list.addItem(item)
        if agents:
            self._list.setCurrentRow(0)
        else:
            self._detail.setHtml(
                _HTML_HEAD
                + "<p class='empty'>No agents found on the server.<br><br>"
                + "Make sure the LangGraph server is running,<br>"
                + "then close this dialog and click 🔄 to refresh.</p>"
                + "</body></html>"
            )
            self._add_btn.setEnabled(False)

    def _on_filter(self, text: str) -> None:
        q = text.strip().lower()
        self._filtered = [
            a for a in self._all_agents
            if q in self._get_name(a).lower()
            or q in self._get_desc(a).lower()
            or q in a.get("assistant_id", "").lower()
        ] if q else list(self._all_agents)
        self._populate(self._filtered)

    def _on_select(self, row: int) -> None:
        if row < 0 or row >= len(self._filtered):
            self._add_btn.setEnabled(False)
            return
        ag = self._filtered[row]
        self._add_btn.setEnabled(True)
        self._detail.setHtml(self._render(ag))
        self._detail.verticalScrollBar().setValue(0)
        # Clear any previous error when a new agent is selected
        self._error_lbl.hide()

    def _on_add(self) -> None:
        row = self._list.currentRow()
        if not (0 <= row < len(self._filtered)):
            return

        ag = self._filtered[row]
        aid = ag.get("assistant_id", "")
        name = self._get_name(ag)
        desc = self._get_desc(ag)

        # Disable controls while the request is in flight
        self._add_btn.setEnabled(False)
        self._add_btn.setText("  ⏳  Adding…")
        self._cancel_btn.setEnabled(False)
        self._error_lbl.hide()

        # Kick off the background add call
        worker = _AddWorker(
            user_id=self._user_id,
            agent_id=aid,
            agent_name=name,
            description=desc,
        )
        thread = QThread(self)
        worker.moveToThread(thread)
        # succeeded carries the new user_agents row dict — pass it straight through
        worker.succeeded.connect(self._on_add_success)
        worker.failed.connect(self._on_add_failure)
        worker.succeeded.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.started.connect(worker.run)
        thread.finished.connect(worker.deleteLater)
        # Keep references so they aren't GC'd
        self._add_thread = thread
        self._add_worker = worker
        thread.start()

    def _on_add_success(self, row: dict) -> None:
        """Called on the main thread when the API call succeeded.

        ``row`` is the freshly-inserted user_agents record:
        {id, user_id, agent_id, agent_name, description, pinned_at}
        """
        self.agent_added.emit(row)
        self.accept()

    def _on_add_failure(self, err: str) -> None:
        """Called on the main thread when the API call failed."""
        self._error_lbl.setText(f"⚠  {err}")
        self._error_lbl.show()
        # Re-enable controls so the user can try again or cancel
        self._add_btn.setText("  ➕  Add to My Agents")
        self._add_btn.setEnabled(True)
        self._cancel_btn.setEnabled(True)

    # ──────────────────────────────────────────────────────────────
    # Description extraction
    # ──────────────────────────────────────────────────────────────

    @staticmethod
    def _get_name(ag: dict) -> str:
        """Pull a human-readable display name from the agent dict."""
        return str(
            ag.get("_display_name")
            or ag.get("name")
            or ag.get("graph_id")
            or ag.get("assistant_id")
            or "?"
        )

    @staticmethod
    def _get_desc(ag: dict) -> str:
        """Pull a human-readable description from the agent dict."""
        if ag.get("_display_description"):
            return str(ag["_display_description"])
        if ag.get("description"):
            return str(ag["description"])
        meta = ag.get("metadata") or {}
        for key in ("description", "Description", "desc", "Desc"):
            if meta.get(key):
                return str(meta[key])
        cfg = ag.get("config") or {}
        cfg_meta = cfg.get("metadata") or {}
        for key in ("description", "Description"):
            if cfg_meta.get(key):
                return str(cfg_meta[key])
        return ""

    # ──────────────────────────────────────────────────────────────
    # HTML rendering
    # ──────────────────────────────────────────────────────────────

    def _render(self, ag: dict) -> str:
        name = _html.escape(self._get_name(ag))
        aid = _html.escape(ag.get("assistant_id", ""))
        graph = _html.escape(ag.get("graph_id", ""))
        desc = self._get_desc(ag)

        parts = [_HTML_HEAD, f"<h2>🤖 &nbsp;{name}</h2>"]
        parts.append(
            "<p class='meta'>"
            f"<span>ID: {aid}</span>"
            f"<span>Graph: {graph}</span>"
            "</p>"
        )
        if desc:
            parts.append("<div class='section'>DESCRIPTION</div>")
            parts.append(
                f"<div class='desc'>{_html.escape(desc)}</div>"
            )
        else:
            parts.append(
                "<p style='color:#404058;font-style:italic;'>No description available.</p>"
            )
        parts.append("</body></html>")
        return "".join(parts)
