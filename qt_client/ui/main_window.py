"""Main Window — LangGraph Qt Client.

user_api calls (SQLite-backed, localhost) are made synchronously on the main
thread — with the Session-pooled HTTP client they complete in < 5 ms, so
there is no perceptible lag and no need for background threads.

Only genuinely long-running I/O keeps background QThreads:
  • AgentLoader   — POST /assistants/search to the LangGraph server
  • HistoryLoader — GET  /threads/{id}/state
  • StreamWorker  — SSE stream for token-by-token generation
"""

from __future__ import annotations

import html as _html
import os
import threading
from typing import Optional

from PyQt5.QtCore import QEvent, QObject, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QAction,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QTextBrowser,
    QTextEdit,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from api.langgraph_client import (
    LangGraphClient,
    extract_text_from_event,
    get_messages_from_state,
)
from api.tool_scanner import scan_tools
from api.user_api import (
    add_thread,
    delete_thread,
    get_threads,
    get_user_agents,
    remove_user_agent,
    touch_thread,
    update_thread_title,
)
from ui.agent_picker_dialog import AgentPickerDialog
from ui.config_window import ConfigWindow
from ui.tools_dialog import ToolsDialog

# Project root: two levels up from  qt_client/ui/
_PROJECT_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)


# ─────────────────────────────────────────────────────────────────────────────
# ThinkingSpinner
# ─────────────────────────────────────────────────────────────────────────────

class ThinkingSpinner(QWidget):
    """Braille-frame spinner shown while the agent is generating."""

    _FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedHeight(38)
        self.setStyleSheet(
            "background: #10101e; border-top: 1px solid #1e1e32;"
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 0, 16, 0)
        layout.setSpacing(10)

        self._frame_lbl = QLabel(self._FRAMES[0])
        f = QFont("Segoe UI", 18)
        self._frame_lbl.setFont(f)
        self._frame_lbl.setStyleSheet(
            "color: #4fc3f7; background: transparent;")
        layout.addWidget(self._frame_lbl)

        self._text_lbl = QLabel("Agent is thinking…")
        self._text_lbl.setStyleSheet(
            "color: #607090; font-style: italic; font-size: 13px;"
            " background: transparent;"
        )
        layout.addWidget(self._text_lbl)
        layout.addStretch()

        self._idx = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self.hide()

    def start(self) -> None:
        self._idx = 0
        self._frame_lbl.setText(self._FRAMES[0])
        self._timer.start(80)
        self.show()

    def stop(self) -> None:
        self._timer.stop()
        self.hide()

    def _tick(self) -> None:
        self._idx = (self._idx + 1) % len(self._FRAMES)
        self._frame_lbl.setText(self._FRAMES[self._idx])


# ─────────────────────────────────────────────────────────────────────────────
# Background workers  (LangGraph I/O only — can be slow)
# ─────────────────────────────────────────────────────────────────────────────

class AgentLoader(QObject):
    """Loads the full agent pool from the LangGraph server in a background thread."""

    loaded = pyqtSignal(list)
    error = pyqtSignal(str)

    def __init__(self, client: "LangGraphClient"):
        super().__init__()
        self._client = client

    def run(self) -> None:
        try:
            agents = self._client.list_assistants()
            self.loaded.emit(agents)
        except Exception as exc:
            self.error.emit(str(exc))


class HistoryLoader(QObject):
    """Loads thread state (message history) in a background thread."""

    loaded = pyqtSignal(list)
    error = pyqtSignal(str)

    def __init__(self, client: "LangGraphClient", thread_id: str):
        super().__init__()
        self._client = client
        self._thread_id = thread_id
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            state = self._client.get_thread_state(self._thread_id)
            if self._cancelled:
                return
            messages = get_messages_from_state(state)
            self.loaded.emit(messages)
        except Exception as exc:
            if not self._cancelled:
                self.error.emit(str(exc))


class StreamWorker(QObject):
    """Runs a LangGraph SSE stream in a background QThread."""

    token_received = pyqtSignal(str)
    run_finished = pyqtSignal()
    run_error = pyqtSignal(str)

    def __init__(
        self,
        client: LangGraphClient,
        thread_id: str,
        assistant_id: str,
        user_input: str,
    ):
        super().__init__()
        self._client = client
        self._thread_id = thread_id
        self._assistant_id = assistant_id
        self._user_input = user_input
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            for event in self._client.run_stream(
                self._thread_id, self._assistant_id, self._user_input
            ):
                if self._cancelled:
                    break
                token = extract_text_from_event(event)
                if token:
                    self.token_received.emit(token)
            self.run_finished.emit()
        except Exception as exc:
            self.run_error.emit(str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# UI helpers
# ─────────────────────────────────────────────────────────────────────────────

def _icon_btn(symbol: str, tooltip: str = "", size: int = 30) -> QPushButton:
    """Round flat button with a unicode/emoji icon."""
    btn = QPushButton(symbol)
    btn.setFixedSize(size, size)
    btn.setToolTip(tooltip)
    r = size // 2
    btn.setStyleSheet(f"""
        QPushButton {{
            font-family: 'Segoe UI Emoji', 'Segoe UI Symbol', 'Segoe UI';
            font-size: 15px;
            border: none;
            border-radius: {r}px;
            background: transparent;
            color: #7080a0;
            padding: 0px;
        }}
        QPushButton:hover {{
            background: rgba(255, 255, 255, 0.09);
            color: #c8d8f0;
        }}
        QPushButton:pressed {{
            background: rgba(30, 140, 255, 0.28);
        }}
    """)
    return btn


_SECTION_STYLE = (
    "color: #4878a8; font-size: 10px; font-weight: bold; "
    "letter-spacing: 1.5px;"
)

_LIST_STYLE = """
QListWidget {
    background: #0c0c1a;
    border: 1px solid #1e1e30;
    border-radius: 6px;
    outline: none;
}
QListWidget::item {
    padding: 9px 10px;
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
"""

# UserRole assignments for agent list items
_ROLE_AGENT_ID = Qt.UserRole         # str  – assistant_id
_ROLE_ROW_ID = Qt.UserRole + 1       # int  – user_agents.id (for deletion)
_ROLE_DESCRIPTION = Qt.UserRole + 2  # str  – description


# ─────────────────────────────────────────────────────────────────────────────
# MainWindow
# ─────────────────────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    logout_requested = pyqtSignal()

    def __init__(self, user: dict, api_url: str = "http://localhost:2024"):
        super().__init__()
        self.user = user
        self.client = LangGraphClient(base_url=api_url)

        # ── State ──────────────────────────────────────────────────
        self._agent_pool: list[dict] = []      # full server pool (for picker)
        self._current_agent_id: str = ""       # assistant_id for stream API
        self._current_user_agent_id: int = 0   # user_agents.id (slot) for DB
        self._current_thread_id: str = ""

        self._stream_thread: Optional[QThread] = None
        self._stream_worker: Optional[StreamWorker] = None
        self._agent_thread: Optional[QThread] = None
        self._agent_worker: Optional[AgentLoader] = None
        self._history_thread: Optional[QThread] = None
        self._history_worker: Optional[HistoryLoader] = None

        self._messages: list[dict] = []
        self._streaming: bool = False
        self._cursor_visible: bool = True

        self._render_timer = QTimer(self)
        self._render_timer.setInterval(50)
        self._render_timer.timeout.connect(self._render_tick)

        self._build_ui()

        # Load personal agent list synchronously (fast — localhost SQLite)
        self._load_my_agents()
        # Fetch server pool in the background (LangGraph can be slow)
        self._refresh_agent_pool()

    # ──────────────────────────────────────────────────────────────
    # UI construction
    # ──────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        self.setWindowTitle(f"LangGraph Client  ·  {self.user['username']}")
        self.resize(1200, 760)
        self.setMinimumSize(820, 520)

        # Menu
        mb = self.menuBar()
        mb.setStyleSheet(
            "QMenuBar { background:#07071a; color:#8090b0; font-size:13px; }"
            "QMenuBar::item:selected { background:#163050; color:#d0e0ff; }"
            "QMenu { background:#0e0e24; border:1px solid #1e1e38; color:#c0c8dc; }"
            "QMenu::item:selected { background:#163050; }"
        )
        s_menu = mb.addMenu("⚙  Settings")
        llm_act = QAction("LLM Config…", self)
        llm_act.setShortcut("Ctrl+,")
        llm_act.triggered.connect(self._open_config)
        s_menu.addAction(llm_act)

        srv_menu = mb.addMenu("🔌  Server")
        ping_act = QAction("Test Connection", self)
        ping_act.triggered.connect(self._test_connection)
        srv_menu.addAction(ping_act)

        # Toolbar
        tb = QToolBar()
        tb.setMovable(False)
        tb.setFloatable(False)
        tb.setStyleSheet(
            "QToolBar { background:#07071a; border-bottom:1px solid #1a1a30;"
            " spacing:4px; }"
        )
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        spacer.setStyleSheet("background:transparent;")
        tb.addWidget(spacer)

        self._logout_btn = QPushButton(f"  ⏻  {self.user['username']}  ")
        self._logout_btn.setStyleSheet("""
            QPushButton {
                background: transparent;
                color: #708090;
                border: 1px solid #2a3050;
                border-radius: 13px;
                padding: 3px 14px;
                font-size: 12px;
                margin: 4px 8px;
            }
            QPushButton:hover { color: #e05050; border-color: #803030; }
        """)
        self._logout_btn.clicked.connect(self._on_logout)
        tb.addWidget(self._logout_btn)
        self.addToolBar(tb)

        # Status bar
        self.status_bar = QStatusBar()
        self.status_bar.setStyleSheet(
            "QStatusBar { background:#07071a; color:#406080; "
            "border-top:1px solid #1a1a30; font-size:12px; padding:2px 8px; }"
        )
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

        # Main splitter
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setStyleSheet(
            "QSplitter::handle { background:#1a1a30; width:2px; }"
        )
        self.setCentralWidget(splitter)

        # ═══ LEFT PANEL ═══════════════════════════════════════════
        left_root = QWidget()
        left_root.setStyleSheet("background:#0a0a18;")
        left_root.setMinimumWidth(210)
        left_root.setMaximumWidth(300)
        ll = QVBoxLayout(left_root)
        ll.setContentsMargins(8, 12, 8, 12)
        ll.setSpacing(6)

        # — MY AGENTS section ——
        row = QHBoxLayout()
        row.setSpacing(2)
        sec_lbl = QLabel("MY AGENTS")
        sec_lbl.setStyleSheet(_SECTION_STYLE)
        row.addWidget(sec_lbl)
        row.addStretch()

        tools_btn = _icon_btn("🔧", "Browse available tools")
        tools_btn.clicked.connect(self._open_tools)
        row.addWidget(tools_btn)

        add_agent_btn = _icon_btn("➕", "Add agent from pool")
        add_agent_btn.clicked.connect(self._open_agent_picker)
        row.addWidget(add_agent_btn)

        del_agent_btn = _icon_btn(
            "🗑", "Remove selected agent\n(deletes all its conversations)")
        del_agent_btn.clicked.connect(self._remove_selected_agent)
        row.addWidget(del_agent_btn)

        refresh_pool_btn = _icon_btn("🔄", "Refresh server agent pool")
        refresh_pool_btn.clicked.connect(self._refresh_agent_pool)
        row.addWidget(refresh_pool_btn)

        ll.addLayout(row)

        self.agent_list = QListWidget()
        self.agent_list.setStyleSheet(_LIST_STYLE)
        self.agent_list.setMaximumHeight(175)
        self.agent_list.setFont(QFont("Segoe UI", 12))
        self.agent_list.currentItemChanged.connect(self._on_agent_selected)
        ll.addWidget(self.agent_list)

        divider = QFrame()
        divider.setFrameShape(QFrame.HLine)
        divider.setStyleSheet("color:#1a1a30; margin:4px 0;")
        ll.addWidget(divider)

        # — CONVERSATIONS section ——
        row2 = QHBoxLayout()
        row2.setSpacing(2)
        sec_lbl2 = QLabel("CONVERSATIONS")
        sec_lbl2.setStyleSheet(_SECTION_STYLE)
        row2.addWidget(sec_lbl2)
        row2.addStretch()
        new_btn = _icon_btn("➕", "New conversation")
        new_btn.clicked.connect(self._new_conversation)
        row2.addWidget(new_btn)
        del_btn = _icon_btn("🗑", "Delete conversation")
        del_btn.clicked.connect(self._delete_conversation)
        row2.addWidget(del_btn)
        ll.addLayout(row2)

        self.conv_list = QListWidget()
        self.conv_list.setStyleSheet(_LIST_STYLE)
        self.conv_list.setFont(QFont("Segoe UI", 12))
        self.conv_list.currentItemChanged.connect(self._on_conv_selected)
        ll.addWidget(self.conv_list, 1)

        splitter.addWidget(left_root)

        # ═══ RIGHT PANEL ══════════════════════════════════════════
        right_root = QWidget()
        right_root.setStyleSheet("background:#0d0d1e;")
        rl = QVBoxLayout(right_root)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)

        # Title bar
        title_bar = QWidget()
        title_bar.setFixedHeight(42)
        title_bar.setStyleSheet(
            "background:#09091a; border-bottom:1px solid #1a1a30;"
        )
        tbl = QHBoxLayout(title_bar)
        tbl.setContentsMargins(16, 0, 16, 0)
        self.chat_title_label = QLabel(
            "Select an agent and open a conversation")
        self.chat_title_label.setStyleSheet(
            "color:#6070a0; font-size:13px; font-weight:600;"
            " background:transparent;"
        )
        tbl.addWidget(self.chat_title_label)
        rl.addWidget(title_bar)

        # Chat display
        self.chat_display = QTextBrowser()
        self.chat_display.setOpenExternalLinks(False)
        self.chat_display.setReadOnly(True)
        self.chat_display.setFont(QFont("Segoe UI", 13))
        self.chat_display.setStyleSheet(
            "QTextBrowser { background:#0d0d1e; color:#c8d0e0; border:none; }"
            "QScrollBar:vertical { background:#0d0d1e; width:8px; border:none; }"
            "QScrollBar::handle:vertical { background:#2a2a40; border-radius:4px; }"
            "QScrollBar::handle:vertical:hover { background:#3a3a60; }"
            "QScrollBar::add-line:vertical,"
            "QScrollBar::sub-line:vertical { height:0; }"
        )
        rl.addWidget(self.chat_display, 1)

        # Spinner
        self.spinner = ThinkingSpinner()
        rl.addWidget(self.spinner)

        # Input area
        input_frame = QWidget()
        input_frame.setStyleSheet(
            "background:#09091a; border-top:1px solid #1a1a30;"
        )
        input_frame.setMinimumHeight(80)
        il = QHBoxLayout(input_frame)
        il.setContentsMargins(14, 10, 14, 10)
        il.setSpacing(10)

        self.input_edit = QTextEdit()
        self.input_edit.setPlaceholderText(
            "Type your message…  (Ctrl+Enter to send)"
        )
        self.input_edit.setMinimumHeight(54)
        self.input_edit.setMaximumHeight(100)
        self.input_edit.setFont(QFont("Segoe UI", 13))
        self.input_edit.setStyleSheet("""
            QTextEdit {
                background: #14142a; color: #d0d8ec;
                border: 1px solid #242440; border-radius: 8px;
                padding: 8px 12px;
            }
            QTextEdit:focus { border: 1px solid #2a4880; }
        """)
        self.input_edit.installEventFilter(self)
        il.addWidget(self.input_edit, 1)

        btn_col = QVBoxLayout()
        btn_col.setSpacing(6)

        self.send_btn = QPushButton("  ➤  Send")
        self.send_btn.setMinimumWidth(94)
        self.send_btn.setMinimumHeight(42)
        self.send_btn.setFont(QFont("Segoe UI", 13, QFont.Bold))
        self.send_btn.setStyleSheet("""
            QPushButton {
                background: #0c5a8e; color: #e8f4ff;
                border: none; border-radius: 8px; padding: 0 16px;
            }
            QPushButton:hover   { background: #1070aa; }
            QPushButton:pressed { background: #094470; }
            QPushButton:disabled { background: #141424; color: #404050; }
        """)
        self.send_btn.clicked.connect(self._on_send)
        btn_col.addWidget(self.send_btn)

        self.stop_btn = QPushButton("  ⏹  Stop")
        self.stop_btn.setMinimumWidth(94)
        self.stop_btn.setMinimumHeight(34)
        self.stop_btn.setFont(QFont("Segoe UI", 12))
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet("""
            QPushButton {
                background: transparent; color: #506070;
                border: 1px solid #2a2a44; border-radius: 8px; padding: 0 12px;
            }
            QPushButton:hover    { color: #e05050; border-color: #803030; }
            QPushButton:enabled  { color: #c07070; border-color: #603030; }
            QPushButton:disabled { color: #303040; border-color: #1e1e2e; }
        """)
        self.stop_btn.clicked.connect(self._on_stop)
        btn_col.addWidget(self.stop_btn)
        btn_col.addStretch()

        il.addLayout(btn_col)
        rl.addWidget(input_frame)

        splitter.addWidget(right_root)
        splitter.setSizes([260, 940])

    # ──────────────────────────────────────────────────────────────
    # Event filter  (Ctrl+Enter → send)
    # ──────────────────────────────────────────────────────────────

    def eventFilter(self, obj, event):
        if obj is self.input_edit and event.type() == QEvent.KeyPress:
            if (event.key() in (Qt.Key_Return, Qt.Key_Enter)
                    and event.modifiers() & Qt.ControlModifier):
                self._on_send()
                return True
        return super().eventFilter(obj, event)

    # ──────────────────────────────────────────────────────────────
    # Personal agent list  (synchronous — fast localhost calls)
    # ──────────────────────────────────────────────────────────────

    def _load_my_agents(self) -> None:
        """Fetch the agent list from the user service (synchronous)."""
        uid = self.user["id"]
        try:
            rows = get_user_agents(uid)
            self._populate_agent_list(rows)
        except Exception as exc:
            self.status_bar.showMessage(f"Error loading agents: {exc}", 5000)

    def _populate_agent_list(self, rows: list) -> None:
        self.agent_list.clear()
        for row in (rows or []):
            name = row.get("agent_name") or row.get("agent_id", "?")
            desc = row.get("description", "")
            item = QListWidgetItem(f"  🤖  {name}")
            item.setData(_ROLE_AGENT_ID, row["agent_id"])
            item.setData(_ROLE_ROW_ID, row["id"])
            item.setData(_ROLE_DESCRIPTION, desc)
            tooltip = f"ID: {row['agent_id']}"
            if desc:
                tooltip += f"\n\n{desc[:200]}"
            item.setToolTip(tooltip)
            self.agent_list.addItem(item)

    def _on_agent_selected(self, current: QListWidgetItem, _prev) -> None:
        if not current:
            return
        agent_id = current.data(_ROLE_AGENT_ID)
        if not agent_id:
            return
        self._current_agent_id = agent_id
        self._current_user_agent_id = current.data(_ROLE_ROW_ID) or 0
        desc = current.data(_ROLE_DESCRIPTION) or ""
        name = current.text().strip()
        if desc:
            self.chat_title_label.setText(
                f"  🤖  {name}"
                f"<span style='color:#40506a; font-size:11px;'>"
                f"  —  {desc[:80]}</span>"
            )
        else:
            self.chat_title_label.setText(f"  🤖  {name}")
        self._refresh_conversations()

    # ──────────────────────────────────────────────────────────────
    # Add agent from pool
    # ──────────────────────────────────────────────────────────────

    def _open_agent_picker(self) -> None:
        if not self._agent_pool:
            pool_loading = (
                self._agent_thread is not None
                and self._agent_thread.isRunning()
            )
            if pool_loading:
                self.status_bar.showMessage(
                    "⏳  Agent pool is still loading…  Try again in a moment.",
                    6000,
                )
            else:
                self.status_bar.showMessage(
                    "⚠  No agents — make sure LangGraph server is running,"
                    " then click 🔄 to refresh.",
                    8000,
                )
                self._refresh_agent_pool()

        uid = self.user["id"]
        dlg = AgentPickerDialog(agents=self._agent_pool, user_id=uid, parent=self)

        def _on_agent_added(row: dict) -> None:
            """row = freshly-inserted user_agents record from server."""
            # Optimistically append the new row to the list immediately
            self._populate_agent_list(
                [row] + [
                    {
                        "agent_id": self.agent_list.item(i).data(_ROLE_AGENT_ID),
                        "id": self.agent_list.item(i).data(_ROLE_ROW_ID),
                        "agent_name": self.agent_list.item(i).text().strip().lstrip("🤖").strip(),
                        "description": self.agent_list.item(i).data(_ROLE_DESCRIPTION) or "",
                    }
                    for i in range(self.agent_list.count())
                ]
            )
            # Also do a full reload from server for consistency
            self._load_my_agents()
            name = row.get("agent_name") or row.get("agent_id", "?")
            self.status_bar.showMessage(
                f'✅  Added agent "{name}" to your list.', 4000
            )

        dlg.agent_added.connect(_on_agent_added)
        dlg.exec_()

    # ──────────────────────────────────────────────────────────────
    # Remove agent
    # ──────────────────────────────────────────────────────────────

    def _remove_selected_agent(self) -> None:
        item = self.agent_list.currentItem()
        if not item:
            QMessageBox.information(
                self, "No Agent Selected", "Please select an agent to remove."
            )
            return
        row_id = item.data(_ROLE_ROW_ID)
        name = item.text().strip()
        reply = QMessageBox.warning(
            self,
            "Remove Agent",
            f"Remove  \"{name}\"?\n\n"
            "⚠  This will also permanently delete ALL conversations\n"
            "associated with this agent for your account.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        if self._current_user_agent_id == row_id:
            self._current_agent_id = ""
            self._current_user_agent_id = 0
            self._current_thread_id = ""
            self._messages = []
            self.chat_title_label.setText(
                "Select an agent and open a conversation"
            )
            self._render_chat()
        self.conv_list.clear()

        try:
            remove_user_agent(row_id, self.user["id"])
            self._load_my_agents()
            self.status_bar.showMessage(
                "Removed agent and all its conversations.", 4000
            )
        except Exception as exc:
            self._load_my_agents()
            self.status_bar.showMessage(f"Error removing agent: {exc}", 5000)

    # ──────────────────────────────────────────────────────────────
    # Server pool  (background — LangGraph can be slow)
    # ──────────────────────────────────────────────────────────────

    def _refresh_agent_pool(self) -> None:
        if self._agent_thread and self._agent_thread.isRunning():
            self._agent_thread.quit()
            self._agent_thread.wait(2000)

        self.status_bar.showMessage("Refreshing agent pool…")
        worker = AgentLoader(self.client)
        qthread = QThread(self)
        worker.moveToThread(qthread)
        worker.loaded.connect(self._on_pool_loaded)
        worker.error.connect(self._on_pool_error)
        qthread.started.connect(worker.run)
        worker.loaded.connect(qthread.quit)
        worker.error.connect(qthread.quit)
        qthread.finished.connect(lambda: self._cleanup_loader("agent"))
        self._agent_worker = worker
        self._agent_thread = qthread
        qthread.start()

    def _on_pool_loaded(self, agents: list) -> None:
        self._agent_pool = agents
        self.status_bar.showMessage(
            f"Agent pool refreshed — {len(agents)} available.", 4000
        )

    def _on_pool_error(self, err: str) -> None:
        self.status_bar.showMessage(f"Pool refresh error: {err}", 6000)

    # ──────────────────────────────────────────────────────────────
    # Conversations  (synchronous — fast localhost calls)
    # ──────────────────────────────────────────────────────────────

    def _refresh_conversations(self) -> None:
        uid = self.user["id"]
        slot_id = self._current_user_agent_id
        try:
            threads = get_threads(uid, slot_id)
            self._populate_conv_list(threads)
        except Exception as exc:
            self.status_bar.showMessage(
                f"Error loading conversations: {exc}", 5000
            )

    def _populate_conv_list(self, threads: list) -> None:
        self.conv_list.clear()
        for t in (threads or []):
            item = QListWidgetItem(f"  💬  {t['title']}")
            item.setData(Qt.UserRole, t["thread_id"])
            item.setToolTip(t["updated_at"])
            self.conv_list.addItem(item)

    def _on_conv_selected(self, current: QListWidgetItem, _prev) -> None:
        if not current:
            return
        tid = current.data(Qt.UserRole)
        self._current_thread_id = tid
        self.chat_title_label.setText(f"  💬  {current.text().strip()}")
        self._load_thread_history(tid)

    def _new_conversation(self) -> None:
        if not self._current_agent_id:
            QMessageBox.warning(
                self, "No Agent Selected", "Please select an agent first."
            )
            return
        try:
            info = self.client.create_thread()
            tid = info.get("thread_id", "")
            if not tid:
                raise ValueError("Server returned no thread_id.")
        except Exception as exc:
            QMessageBox.critical(
                self, "Error", f"Could not create conversation:\n{exc}"
            )
            return

        self._current_thread_id = tid
        self._messages = []
        self.chat_title_label.setText("  💬  New Conversation")
        self._render_chat()
        self.status_bar.showMessage("New conversation created.", 3000)

        try:
            add_thread(
                user_id=self.user["id"],
                thread_id=tid,
                agent_id=self._current_agent_id,
                user_agent_id=self._current_user_agent_id,
                title="New Conversation",
            )
            self._refresh_conversations()
        except Exception as exc:
            self.status_bar.showMessage(
                f"Warning: Could not save conversation record: {exc}", 5000
            )

    def _delete_conversation(self) -> None:
        item = self.conv_list.currentItem()
        if not item:
            return
        tid = item.data(Qt.UserRole)
        title = item.text().strip()
        reply = QMessageBox.question(
            self,
            "Delete Conversation",
            f"Delete \"{title}\"?\n"
            "(Removes the local record — the server thread is kept.)",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        if self._current_thread_id == tid:
            self._current_thread_id = ""
            self._messages = []
            self.chat_title_label.setText("Select a conversation.")
            self._render_chat()

        try:
            delete_thread(tid, self.user["id"])
            self._refresh_conversations()
        except Exception as exc:
            self._refresh_conversations()
            self.status_bar.showMessage(f"Error deleting: {exc}", 5000)

    # ──────────────────────────────────────────────────────────────
    # Chat history  (background — LangGraph state fetch)
    # ──────────────────────────────────────────────────────────────

    def _load_thread_history(self, thread_id: str) -> None:
        if self._history_worker:
            self._history_worker.cancel()
        if self._history_thread and self._history_thread.isRunning():
            self._history_thread.quit()
            self._history_thread.wait(2000)

        self._messages = [{"role": "system",
                           "content": "⏳  Loading conversation…"}]
        self._render_chat()

        worker = HistoryLoader(self.client, thread_id)
        qthread = QThread(self)
        worker.moveToThread(qthread)
        worker.loaded.connect(self._on_history_loaded)
        worker.error.connect(self._on_history_error)
        qthread.started.connect(worker.run)
        worker.loaded.connect(qthread.quit)
        worker.error.connect(qthread.quit)
        qthread.finished.connect(lambda: self._cleanup_loader("history"))
        self._history_worker = worker
        self._history_thread = qthread
        qthread.start()

    def _on_history_loaded(self, messages: list) -> None:
        self._messages = list(messages)
        if not self._messages:
            self._messages = [
                {"role": "system",
                 "content": "No messages yet — start the conversation!"}
            ]
        self._render_chat()

    def _on_history_error(self, err: str) -> None:
        self._messages = [
            {"role": "system", "content": f"⚠ Could not load history: {err}"}
        ]
        self._render_chat()

    # ──────────────────────────────────────────────────────────────
    # Send / stream
    # ──────────────────────────────────────────────────────────────

    def _on_send(self) -> None:
        text = self.input_edit.toPlainText().strip()
        if not text:
            return
        if not self._current_agent_id:
            QMessageBox.warning(self, "No Agent", "Please select an agent.")
            return
        if not self._current_thread_id:
            QMessageBox.warning(
                self, "No Conversation",
                "Please create or select a conversation first.",
            )
            return

        self.input_edit.clear()
        self._messages.append({"role": "user", "content": text})
        self._messages.append({"role": "assistant", "content": ""})
        self._streaming = True
        self._cursor_visible = True
        self._render_chat()
        self._set_busy(True)
        self._render_timer.start()

        worker = StreamWorker(
            self.client, self._current_thread_id, self._current_agent_id, text
        )
        qthread = QThread(self)
        worker.moveToThread(qthread)
        worker.token_received.connect(self._on_token)
        worker.run_finished.connect(self._on_stream_done)
        worker.run_error.connect(self._on_stream_error)
        qthread.started.connect(worker.run)
        self._stream_worker = worker
        self._stream_thread = qthread
        qthread.start()

        # Fire-and-forget: touch + title update in daemon thread
        _tid = self._current_thread_id
        _uid = self.user["id"]
        _title = " ".join(text.split()[:6])[:50] or "Conversation"
        threading.Thread(
            target=lambda: (
                touch_thread(_tid, user_id=_uid),
                update_thread_title(_tid, _title, user_id=_uid),
            ),
            daemon=True,
        ).start()

    def _on_stop(self) -> None:
        if self._stream_worker:
            self._stream_worker.cancel()

    def _on_token(self, token: str) -> None:
        if self._messages and self._messages[-1]["role"] == "assistant":
            self._messages[-1]["content"] += token
        else:
            self._messages.append({"role": "assistant", "content": token})

    def _render_tick(self) -> None:
        self._cursor_visible = not self._cursor_visible
        self._render_chat()

    def _on_stream_done(self) -> None:
        self._streaming = False
        self._render_timer.stop()
        self._cursor_visible = False
        self._render_chat()
        self._cleanup_stream_thread()
        self._set_busy(False)
        self.status_bar.showMessage("Done.", 3000)
        # Refresh conversation list to show updated title
        self._refresh_conversations()

    def _on_stream_error(self, error: str) -> None:
        self._streaming = False
        self._render_timer.stop()
        if self._messages and self._messages[-1]["role"] == "assistant":
            if not self._messages[-1]["content"].strip():
                self._messages.pop()
        self._messages.append(
            {"role": "system", "content": f"⚠ Error: {error}"}
        )
        self._render_chat()
        self._cleanup_stream_thread()
        self._set_busy(False)

    def _cleanup_stream_thread(self) -> None:
        if self._stream_thread:
            self._stream_thread.quit()
            self._stream_thread.wait(3000)
            self._stream_thread = None
            self._stream_worker = None

    def _cleanup_loader(self, kind: str) -> None:
        if kind == "agent":
            self._agent_thread = None
            self._agent_worker = None
        elif kind == "history":
            self._history_thread = None
            self._history_worker = None

    # ──────────────────────────────────────────────────────────────
    # Chat rendering
    # ──────────────────────────────────────────────────────────────

    _HTML_HEAD = (
        "<html><head><style>"
        "body {"
        "  background:#0d0d1e; color:#c8d0e0;"
        "  font-family:'Segoe UI',Arial,sans-serif;"
        "  font-size:14px; margin:0; padding:10px 14px;"
        "}"
        "table { border-collapse:collapse; width:100%; margin-bottom:6px; }"
        ".lbl { font-size:10px; font-weight:bold; letter-spacing:1px;"
        "       margin-bottom:4px; }"
        ".msg { line-height:1.6; word-wrap:break-word; }"
        "</style></head><body>"
    )

    def _render_chat(self) -> None:
        sb = self.chat_display.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 30

        parts = [self._HTML_HEAD]
        for i, msg in enumerate(self._messages):
            is_last_streaming = (
                self._streaming
                and i == len(self._messages) - 1
                and msg["role"] == "assistant"
            )
            parts.append(self._msg_html(msg, is_last_streaming))

        if not self._messages:
            parts.append(
                "<p style='color:#2a2a44; font-style:italic; text-align:center;"
                " margin-top:80px; font-size:15px;'>"
                "No messages yet — start the conversation!</p>"
            )

        parts.append("</body></html>")
        self.chat_display.setHtml("".join(parts))

        if at_bottom:
            sb.setValue(sb.maximum())

    def _msg_html(self, msg: dict, is_streaming: bool = False) -> str:
        role = msg["role"]
        content = msg.get("content", "")

        if is_streaming:
            cursor_char = "▌" if self._cursor_visible else " "
            content = content + cursor_char

        esc = _html.escape(content).replace("\n", "<br>")

        if role == "user":
            return (
                "<table><tr>"
                "<td width='20%'></td>"
                "<td bgcolor='#0e3a60' style='padding:10px 14px;"
                " color:#c8e4ff; vertical-align:top;'>"
                "<div class='lbl' style='color:#3a80b8;'>YOU</div>"
                f"<div class='msg'>{esc}</div>"
                "</td>"
                "<td width='6'></td>"
                "</tr></table>"
            )
        elif role == "assistant":
            bg = "#141428" if not is_streaming else "#111124"
            lbl_color = "#3a9080" if not is_streaming else "#3ab8c8"
            return (
                "<table><tr>"
                "<td width='6'></td>"
                f"<td bgcolor='{bg}' style='padding:10px 14px;"
                " color:#c8d8e8; vertical-align:top;'>"
                f"<div class='lbl' style='color:{lbl_color};'>ASSISTANT</div>"
                f"<div class='msg'>{esc}</div>"
                "</td>"
                "<td width='20%'></td>"
                "</tr></table>"
            )
        elif role == "tool":
            return (
                "<table><tr>"
                "<td width='8%'></td>"
                "<td bgcolor='#140e00' style='padding:6px 12px; color:#c09030;'>"
                "<div class='lbl' style='color:#705020; font-size:10px;'>"
                "🔧 TOOL</div>"
                f"<div class='msg' style='font-size:12px;'>{esc}</div>"
                "</td>"
                "<td width='8%'></td>"
                "</tr></table>"
            )
        else:
            return (
                f"<p style='color:#404058; font-style:italic; font-size:12px;"
                f" text-align:center; margin:3px 30px;'>{esc}</p>"
            )

    # ──────────────────────────────────────────────────────────────
    # Busy state
    # ──────────────────────────────────────────────────────────────

    def _set_busy(self, busy: bool) -> None:
        self.send_btn.setEnabled(not busy)
        self.stop_btn.setEnabled(busy)
        self.input_edit.setReadOnly(busy)
        if busy:
            self.spinner.start()
            self.status_bar.showMessage("Agent is thinking…")
        else:
            self.spinner.stop()

    # ──────────────────────────────────────────────────────────────
    # Menu / toolbar actions
    # ──────────────────────────────────────────────────────────────

    def _open_tools(self) -> None:
        tools = scan_tools(_PROJECT_ROOT)
        agent_name = ""
        cur = self.agent_list.currentItem()
        if cur and cur.data(_ROLE_AGENT_ID):
            agent_name = cur.text().strip().lstrip("🤖").strip()
        ToolsDialog(tools=tools, agent_name=agent_name, parent=self).exec_()

    def _open_config(self) -> None:
        ConfigWindow(self).exec_()

    def _test_connection(self) -> None:
        ok = self.client.ping()
        if ok:
            QMessageBox.information(
                self, "Connection OK", "✅ LangGraph server is reachable."
            )
        else:
            QMessageBox.warning(
                self,
                "Connection Failed",
                f"❌ Cannot reach the server:\n{self.client.base_url}\n\n"
                "Make sure `langgraph dev` is running.",
            )

    def _on_logout(self) -> None:
        if (
            QMessageBox.question(
                self, "Logout", "Are you sure you want to logout?",
                QMessageBox.Yes | QMessageBox.No,
            )
            == QMessageBox.Yes
        ):
            if self._stream_worker:
                self._stream_worker.cancel()
            if self._history_worker:
                self._history_worker.cancel()
            self.logout_requested.emit()

    # ──────────────────────────────────────────────────────────────
    # Close
    # ──────────────────────────────────────────────────────────────

    def closeEvent(self, event):  # noqa: N802
        if self._stream_worker:
            self._stream_worker.cancel()
        if self._history_worker:
            self._history_worker.cancel()
        if self._history_thread and self._history_thread.isRunning():
            self._history_thread.quit()
            self._history_thread.wait(1000)
        if self._agent_thread and self._agent_thread.isRunning():
            self._agent_thread.quit()
            self._agent_thread.wait(1000)
        super().closeEvent(event)
