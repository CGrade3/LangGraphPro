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
import json
import logging
import os
import re
import shutil
import threading
from typing import Optional

from PyQt5.QtCore import QEvent, QObject, Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices, QFont, QFontMetrics
from PyQt5.QtWidgets import (
    QAction,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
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
    get_tool_approval_from_event,
    get_workflow_message_from_event,
)
from api.tool_scanner import scan_tools
from api.user_api import (
    add_thread,
    create_workflow,
    delete_workflow,
    delete_thread,
    get_base_url,
    get_workflow,
    get_user_settings,
    get_thread_state_snapshot,
    get_threads,
    get_user_agents,
    remove_user_agent,
    save_thread_state_snapshot,
    touch_thread,
    update_thread_id,
    update_workflow,
    update_working_folder,
    update_thread_title,
)
from ui.agent_picker_dialog import AgentPickerDialog
from ui.config_window import ConfigWindow
from ui.workflow_editor_dialog import WorkflowEditorDialog
from ui.tool_approval_dialog import ToolApprovalPanel
from ui.tools_dialog import ToolsDialog
from ui.viewers import ViewerHost, build_default_viewer_registry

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
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setStyleSheet(
            "background: #10101e; border-top: 1px solid #1e1e32;"
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 0, 16, 0)
        layout.setSpacing(10)

        self._frame_lbl = QLabel(self._FRAMES[0])
        f = QFont("Segoe UI", 18)
        self._frame_lbl.setFont(f)
        metrics = QFontMetrics(f)
        frame_width = max(metrics.horizontalAdvance(frame) for frame in self._FRAMES) + 6
        self._frame_lbl.setFixedWidth(frame_width)
        self._frame_lbl.setAlignment(Qt.AlignCenter)
        self._frame_lbl.setStyleSheet(
            "color: #4fc3f7; background: transparent;")
        layout.addWidget(self._frame_lbl)

        self._text_lbl = QLabel("Agent is thinking…")
        self._text_lbl.setMinimumWidth(self._text_lbl.sizeHint().width())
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

    loaded = pyqtSignal(list, str)
    error = pyqtSignal(str)

    def __init__(self, client: "LangGraphClient", thread_id: str, user_id: int):
        super().__init__()
        self._client = client
        self._thread_id = thread_id
        self._user_id = user_id
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            state_messages: list[dict] = []
            snapshot_messages: list[dict] = []
            state_error: Exception | None = None
            try:
                state = self._client.get_thread_state(self._thread_id)
                state_messages = get_messages_from_state(state or {})
            except Exception as exc:
                state_error = exc
            if self._cancelled:
                return
            snapshot = get_thread_state_snapshot(self._user_id, self._thread_id) or {}
            snapshot_messages = get_messages_from_state(snapshot)
            if self._cancelled:
                return
            if len(snapshot_messages) > len(state_messages):
                self.loaded.emit(snapshot_messages, "snapshot")
                return
            if state_messages:
                self.loaded.emit(state_messages, "langgraph")
                return
            if snapshot_messages:
                self.loaded.emit(snapshot_messages, "snapshot")
                return
            if state_error is not None:
                raise state_error
            self.loaded.emit([], "empty")
        except Exception as exc:
            if not self._cancelled:
                self.error.emit(str(exc))


class StreamWorker(QObject):
    """Runs a LangGraph SSE stream in a background QThread."""

    token_received = pyqtSignal(str)
    workflow_message_received = pyqtSignal(dict)
    run_finished = pyqtSignal()
    run_error = pyqtSignal(str)
    tool_approval_required = pyqtSignal(dict)

    def __init__(
        self,
        client: LangGraphClient,
        thread_id: str,
        assistant_id: str,
        user_input: str,
        user_id: int,
        working_folder: str,
        user_service_url: str,
        attached_files: list[str],
        attached_folder: str = "",
        history_messages: list[dict] | None = None,
        resume_tool_calls: list[dict] | None = None,
    ):
        super().__init__()
        self._client = client
        self._thread_id = thread_id
        self._assistant_id = assistant_id
        self._user_input = user_input
        self._user_id = user_id
        self._working_folder = working_folder
        self._user_service_url = user_service_url
        self._attached_files = attached_files
        self._attached_folder = attached_folder
        self._history_messages = history_messages
        self._resume_tool_calls = list(resume_tool_calls or [])
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            if self._resume_tool_calls:
                iterator = self._client.approve_tool_stream(
                    self._thread_id,
                    self._resume_tool_calls,
                )
            else:
                iterator = self._client.run_stream(
                    self._thread_id,
                    self._assistant_id,
                    self._user_input,
                    user_id=self._user_id,
                    working_folder=self._working_folder,
                    user_service_url=self._user_service_url,
                    attached_files=self._attached_files,
                    attached_folder=self._attached_folder,
                    messages=self._history_messages,
                )
            for event in iterator:
                if self._cancelled:
                    break
                pending_tool = get_tool_approval_from_event(event)
                if pending_tool:
                    self.tool_approval_required.emit(pending_tool)
                    return
                workflow_message = get_workflow_message_from_event(event)
                if workflow_message:
                    self.workflow_message_received.emit(workflow_message)
                    continue
                token = extract_text_from_event(event)
                if token:
                    self.token_received.emit(token)
            self.run_finished.emit()
        except Exception as exc:
            logging.getLogger("qt_client.stream").exception(
                "Stream run failed for thread_id=%s assistant_id=%s",
                self._thread_id,
                self._assistant_id,
            )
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


class AttachmentTextEdit(QTextEdit):
    files_dropped = pyqtSignal(list)

    @staticmethod
    def _file_paths_from_mime(mime_data) -> list[str]:
        if not mime_data or not mime_data.hasUrls():
            return []
        paths: list[str] = []
        for url in mime_data.urls():
            if not url.isLocalFile():
                continue
            path = os.path.normpath(url.toLocalFile())
            if os.path.isfile(path) or os.path.isdir(path):
                paths.append(path)
        return paths

    def dragEnterEvent(self, event):  # noqa: N802
        if self._file_paths_from_mime(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event):  # noqa: N802
        if self._file_paths_from_mime(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event):  # noqa: N802
        paths = self._file_paths_from_mime(event.mimeData())
        if paths:
            self.files_dropped.emit(paths)
            event.acceptProposedAction()
            return
        super().dropEvent(event)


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

_ROLE_ITEM_TYPE = Qt.UserRole + 3
_ROLE_WORKFLOW_ID = Qt.UserRole + 4


class MainWindow(QMainWindow):
    logout_requested = pyqtSignal()

    def __init__(self, user: dict, api_url: str = "http://127.0.0.1:8000"):
        super().__init__()
        self.user = user
        self.client = LangGraphClient(base_url=api_url)

        # ── State ──────────────────────────────────────────────────
        self._agent_pool: list[dict] = []      # full server pool (for picker)
        self._current_agent_id: str = ""       # assistant_id for stream API
        self._current_user_agent_id: int = 0   # user_agents.id (slot) for DB
        self._current_thread_id: str = ""
        self._working_folder: str = str(self.user.get("working_folder") or "")

        self._stream_thread: Optional[QThread] = None
        self._stream_worker: Optional[StreamWorker] = None
        self._agent_thread: Optional[QThread] = None
        self._agent_worker: Optional[AgentLoader] = None
        self._open_agent_picker_after_refresh: bool = False
        self._history_thread: Optional[QThread] = None
        self._history_worker: Optional[HistoryLoader] = None

        self._messages: list[dict] = []
        self._file_messages: dict[str, dict] = {}
        self._json_messages: dict[str, str] = {}
        self._expanded_json_messages: set[str] = set()
        self._attached_files: list[str] = []
        self._attached_folder: str = ""
        self._viewer_registry = build_default_viewer_registry()
        self._thread_needs_rehydrate: bool = False
        self._streaming: bool = False
        self._cursor_visible: bool = True
        self._pending_tool_request: dict | None = None

        self._render_timer = QTimer(self)
        self._render_timer.setInterval(50)
        self._render_timer.timeout.connect(self._render_tick)

        self._build_ui()

        # Refresh persisted settings in case the login payload is stale.
        self._load_user_settings()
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
        folder_act = QAction("Working Folder...", self)
        folder_act.triggered.connect(self._choose_working_folder)
        s_menu.addAction(folder_act)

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
        self.working_folder_label = QLabel()
        self.working_folder_label.setStyleSheet(
            "color:#607090; font-size:12px; padding:0 8px;"
            " background:transparent;"
        )
        self.status_bar.addPermanentWidget(self.working_folder_label)
        self._update_working_folder_label()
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
        add_workflow_btn = _icon_btn("🧩", "Create workflow")
        add_workflow_btn.clicked.connect(self._create_workflow)
        row.addWidget(add_workflow_btn)
        edit_workflow_btn = _icon_btn("✎", "Edit selected workflow")
        edit_workflow_btn.clicked.connect(self._edit_selected_workflow)
        row.addWidget(edit_workflow_btn)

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
        self.chat_display.setOpenLinks(False)
        self.chat_display.setReadOnly(True)
        self.chat_display.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.chat_display.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.chat_display.setContextMenuPolicy(Qt.CustomContextMenu)
        self.chat_display.customContextMenuRequested.connect(
            self._on_chat_context_menu
        )
        self.chat_display.anchorClicked.connect(self._on_chat_anchor_clicked)
        self.chat_display.setAcceptDrops(True)
        self.chat_display.installEventFilter(self)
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

        self.tool_approval_panel = ToolApprovalPanel()
        self.tool_approval_panel.approved.connect(self._resume_tool_call)
        rl.addWidget(self.tool_approval_panel)

        # Spinner
        self.spinner = ThinkingSpinner()
        rl.addWidget(self.spinner)

        # Input area
        input_frame = QWidget()
        input_frame.setStyleSheet(
            "background:#09091a; border-top:1px solid #1a1a30;"
        )
        input_frame.setMinimumHeight(118)
        il = QHBoxLayout(input_frame)
        il.setContentsMargins(14, 10, 14, 10)
        il.setSpacing(10)

        self.input_edit = AttachmentTextEdit()
        self.input_edit.files_dropped.connect(self._add_attached_files)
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
        self.input_edit.setAcceptDrops(True)
        self.input_edit.installEventFilter(self)

        input_col = QVBoxLayout()
        input_col.setContentsMargins(0, 0, 0, 0)
        input_col.setSpacing(6)

        self.attachments_bar = QWidget()
        self.attachments_bar.setStyleSheet(
            "background:transparent;"
        )
        self.attachments_bar.setMaximumHeight(34)
        self.attachments_layout = QHBoxLayout(self.attachments_bar)
        self.attachments_layout.setContentsMargins(0, 0, 0, 0)
        self.attachments_layout.setSpacing(6)
        self.attachments_bar.hide()

        input_col.addWidget(self.attachments_bar)
        input_col.addWidget(self.input_edit)

        self.input_tools_layout = QHBoxLayout()
        self.input_tools_layout.setContentsMargins(0, 0, 0, 0)
        self.input_tools_layout.setSpacing(6)
        attach_btn = _icon_btn("📎", "Attach files", size=30)
        attach_btn.clicked.connect(self._open_file_picker)
        self.input_tools_layout.addWidget(attach_btn)
        folder_btn = _icon_btn("📁", "Attach one folder", size=30)
        folder_btn.clicked.connect(self._open_folder_picker)
        self.input_tools_layout.addWidget(folder_btn)
        self.input_tools_layout.addStretch()
        input_col.addLayout(self.input_tools_layout)

        il.addLayout(input_col, 1)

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

        self.viewer_host = ViewerHost(self._viewer_registry)
        self.viewer_host.hide()

        self.workspace_splitter = QSplitter(Qt.Horizontal)
        self.workspace_splitter.setChildrenCollapsible(False)
        self.workspace_splitter.setStyleSheet(
            "QSplitter::handle { background:#1a1a30; width:2px; }"
        )
        self.workspace_splitter.addWidget(right_root)
        self.workspace_splitter.addWidget(self.viewer_host)
        self.workspace_splitter.setStretchFactor(0, 3)
        self.workspace_splitter.setStretchFactor(1, 2)
        self.workspace_splitter.setSizes([720, 440])

        splitter.addWidget(self.workspace_splitter)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([260, 940])

    # ──────────────────────────────────────────────────────────────
    # Event filter  (Ctrl+Enter → send)
    # ──────────────────────────────────────────────────────────────

    def eventFilter(self, obj, event):
        input_edit = getattr(self, "input_edit", None)
        chat_display = getattr(self, "chat_display", None)

        if obj in (input_edit, chat_display):
            if event.type() in (QEvent.DragEnter, QEvent.DragMove):
                if self._file_paths_from_mime(event.mimeData()):
                    event.acceptProposedAction()
                    return True
            if event.type() == QEvent.Drop:
                paths = self._file_paths_from_mime(event.mimeData())
                if paths:
                    self._add_attached_files(paths)
                    event.acceptProposedAction()
                    return True

        if obj is input_edit and event.type() == QEvent.KeyPress:
            if (event.key() in (Qt.Key_Return, Qt.Key_Enter)
                    and event.modifiers() & Qt.ControlModifier):
                self._on_send()
                return True
        return super().eventFilter(obj, event)

    def _file_paths_from_mime(self, mime_data) -> list[str]:
        if not mime_data or not mime_data.hasUrls():
            return []

        paths: list[str] = []
        for url in mime_data.urls():
            if not url.isLocalFile():
                continue
            path = os.path.normpath(url.toLocalFile())
            if os.path.isfile(path):
                paths.append(path)
        return paths

    def _open_file_picker(self) -> None:
        start_dir = self._working_folder
        if not start_dir or not os.path.isdir(start_dir):
            start_dir = os.path.expanduser("~")

        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Attach Files",
            start_dir,
            "All Files (*)",
        )
        if paths:
            self._add_attached_files(paths)

    def _open_folder_picker(self) -> None:
        start_dir = self._attached_folder or self._working_folder
        if not start_dir or not os.path.isdir(start_dir):
            start_dir = os.path.expanduser("~")

        folder = QFileDialog.getExistingDirectory(
            self,
            "Attach Folder",
            start_dir,
            QFileDialog.ShowDirsOnly,
        )
        if folder:
            self._set_attached_folder(folder)

    def _set_attached_folder(self, folder: str) -> None:
        full_path = os.path.normpath(os.path.abspath(folder))
        if not os.path.isdir(full_path):
            return
        self._attached_folder = full_path
        self._update_attachments_bar()
        self.status_bar.showMessage("Attached folder.", 3000)

    def _add_attached_files(self, paths: list[str]) -> None:
        existing = set(self._attached_files)
        added = 0
        folder_changed = False
        for path in paths:
            full_path = os.path.normpath(os.path.abspath(path))
            if os.path.isdir(full_path):
                if self._attached_folder != full_path:
                    self._set_attached_folder(full_path)
                    folder_changed = True
                continue
            if not os.path.isfile(full_path) or full_path in existing:
                continue
            self._attached_files.append(full_path)
            existing.add(full_path)
            added += 1

        if added or folder_changed:
            self._update_attachments_bar()
            if added and folder_changed:
                msg = f"Attached folder and {added} file(s)."
            elif added:
                msg = f"Attached {added} file(s)."
            else:
                msg = "Attached folder."
            self.status_bar.showMessage(msg, 3000)

    def _clear_attached_files(self) -> None:
        self._attached_files = []
        self._update_attachments_bar()

    def _clear_attached_folder(self) -> None:
        self._attached_folder = ""
        self._update_attachments_bar()

    def _clear_attachments(self) -> None:
        self._attached_files = []
        self._attached_folder = ""
        self._update_attachments_bar()

    def _remove_attached_file(self, path: str) -> None:
        self._attached_files = [p for p in self._attached_files if p != path]
        self._update_attachments_bar()

    def _remove_attached_folder(self) -> None:
        self._attached_folder = ""
        self._update_attachments_bar()

    def _clear_layout(self, layout: QHBoxLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    @staticmethod
    def _short_file_name(path: str, max_len: int = 28) -> str:
        name = os.path.basename(path) or path
        if len(name) <= max_len:
            return name
        stem, ext = os.path.splitext(name)
        keep = max(8, max_len - len(ext) - 3)
        return f"{stem[:keep]}...{ext}"

    def _make_attachment_chip(self, path: str, kind: str = "file") -> QWidget:
        chip = QWidget()
        chip.setToolTip(path)
        chip.setFixedHeight(28)
        chip.setMaximumWidth(230)
        chip.setStyleSheet(
            "QWidget { background:#14142a; border:1px solid #2a3856;"
            " border-radius:6px; }"
            "QLabel { background:transparent; border:none; color:#b8cce8;"
            " font-size:12px; }"
            "QPushButton { background:transparent; border:none; color:#8090aa;"
            " font-size:14px; padding:0 4px; }"
            "QPushButton:hover { color:#ff8080; }"
        )
        row = QHBoxLayout(chip)
        row.setContentsMargins(7, 2, 4, 2)
        row.setSpacing(5)
        icon = QLabel("📁" if kind == "folder" else "📄")
        row.addWidget(icon)
        name = QLabel(self._short_file_name(path))
        name.setToolTip(path)
        row.addWidget(name)
        remove_btn = QPushButton("×")
        remove_btn.setFixedSize(18, 18)
        remove_btn.setToolTip("Remove folder" if kind == "folder" else "Remove file")
        if kind == "folder":
            remove_btn.clicked.connect(lambda _checked=False: self._remove_attached_folder())
        else:
            remove_btn.clicked.connect(
                lambda _checked=False, p=path: self._remove_attached_file(p)
            )
        row.addWidget(remove_btn)
        return chip

    def _update_attachments_bar(self) -> None:
        self._clear_layout(self.attachments_layout)
        if not self._attached_files and not self._attached_folder:
            self.attachments_bar.hide()
            return

        if self._attached_folder:
            self.attachments_layout.addWidget(
                self._make_attachment_chip(self._attached_folder, kind="folder")
            )
        for path in self._attached_files:
            self.attachments_layout.addWidget(self._make_attachment_chip(path))
        self.attachments_layout.addStretch()
        self.attachments_bar.show()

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

    def _resolve_assistant_id(
        self,
        assistant_id: str,
        agent_name: str = "",
        description: str = "",
    ) -> str:
        raw_id = str(assistant_id or "").strip()
        if not raw_id:
            return ""

        for ag in self._agent_pool:
            current_id = str(ag.get("assistant_id") or "").strip()
            graph_id = str(ag.get("graph_id") or "").strip()
            if raw_id == current_id or raw_id == graph_id:
                return current_id or graph_id or raw_id

        normalized_name = str(agent_name or "").strip().lower()
        if normalized_name:
            name_matches = [
                ag for ag in self._agent_pool
                if normalized_name in {
                    str(ag.get("_display_name") or "").strip().lower(),
                    str(ag.get("name") or "").strip().lower(),
                    str(ag.get("graph_id") or "").strip().lower(),
                }
            ]
            if len(name_matches) == 1:
                return str(name_matches[0].get("assistant_id") or raw_id)

        normalized_desc = str(description or "").strip().lower()
        if normalized_desc:
            desc_matches = [
                ag for ag in self._agent_pool
                if normalized_desc == str(
                    ag.get("_display_description")
                    or ag.get("description")
                    or ""
                ).strip().lower()
            ]
            if len(desc_matches) == 1:
                return str(desc_matches[0].get("assistant_id") or raw_id)

        return raw_id

    @staticmethod
    def _agent_icon(item_type: str) -> str:
        return "🧩" if str(item_type or "").strip().lower() == "workflow" else "🤖"

    def _workflow_assistant_choices(
        self,
        editing_workflow_id: str = "",
    ) -> list[dict]:
        assistants: list[dict] = []
        seen: set[str] = set()

        try:
            pinned_rows = get_user_agents(self.user["id"])
        except Exception:
            pinned_rows = []

        for row in pinned_rows:
            raw_agent_id = str(row.get("agent_id") or "").strip()
            name = str(row.get("agent_name") or raw_agent_id or "").strip()
            desc = str(row.get("description") or "").strip()
            item_type = str(row.get("item_type") or "assistant").strip().lower()
            resolved_id = self._resolve_assistant_id(raw_agent_id, name, desc)
            pool_entry = self._agent_pool_entry(resolved_id)
            if not resolved_id or resolved_id == editing_workflow_id or resolved_id in seen:
                continue
            seen.add(resolved_id)
            assistants.append(
                {
                    "assistant_id": resolved_id,
                    "graph_id": str((pool_entry or {}).get("graph_id") or resolved_id),
                    "name": name or resolved_id,
                    "description": desc,
                    "_display_name": f"{self._agent_icon(item_type)} {name or resolved_id}",
                }
            )

        if not self._agent_pool:
            try:
                self._agent_pool = self.client.list_assistants()
            except Exception:
                self._agent_pool = []

        for assistant in self._agent_pool:
            assistant_id = str(assistant.get("assistant_id") or "").strip()
            if not assistant_id or assistant_id == editing_workflow_id or assistant_id in seen:
                continue
            seen.add(assistant_id)
            name = str(
                assistant.get("_display_name")
                or assistant.get("name")
                or assistant.get("graph_id")
                or assistant_id
            ).strip()
            desc = str(
                assistant.get("_display_description")
                or assistant.get("description")
                or ""
            ).strip()
            assistants.append(
                {
                    "assistant_id": assistant_id,
                    "graph_id": str(assistant.get("graph_id") or assistant_id),
                    "name": name,
                    "description": desc,
                    "_display_name": f"{self._agent_icon('assistant')} {name}",
                }
            )

        return assistants

    def _workflow_tools_by_graph(self) -> dict[str, list[dict]]:
        if not self._agent_pool:
            try:
                self._agent_pool = self.client.list_assistants()
            except Exception:
                self._agent_pool = []

        graph_ids: set[str] = set()
        for assistant in self._agent_pool:
            graph_id = str(assistant.get("graph_id") or "").strip()
            if graph_id and not graph_id.startswith("workflow:"):
                graph_ids.add(graph_id)

        return {
            graph_id: scan_tools(_PROJECT_ROOT, graph_id=graph_id)
            for graph_id in sorted(graph_ids)
        }

    def _select_agent_item(
        self,
        *,
        workflow_id: str = "",
        row_id: int = 0,
        assistant_id: str = "",
    ) -> None:
        for index in range(self.agent_list.count()):
            item = self.agent_list.item(index)
            if item is None:
                continue
            if workflow_id and str(item.data(_ROLE_WORKFLOW_ID) or "") == workflow_id:
                self.agent_list.setCurrentItem(item)
                return
            if row_id and int(item.data(_ROLE_ROW_ID) or 0) == row_id:
                self.agent_list.setCurrentItem(item)
                return
            if assistant_id and str(item.data(_ROLE_AGENT_ID) or "") == assistant_id:
                self.agent_list.setCurrentItem(item)
                return

    def _create_workflow(self) -> None:
        dialog = WorkflowEditorDialog(
            workflow=None,
            assistants=self._workflow_assistant_choices(),
            tools_by_graph=self._workflow_tools_by_graph(),
            parent=self,
        )
        if dialog.exec_() != QDialog.Accepted:
            return
        try:
            payload = dialog.workflow_payload()
            workflow = create_workflow(
                self.user["id"],
                payload["name"],
                description=payload["description"],
                definition=payload["definition"],
                pin_to_agents=True,
            )
            self._load_my_agents()
            self._select_agent_item(workflow_id=str(workflow.get("workflow_id") or ""))
            self.status_bar.showMessage("Workflow created.", 4000)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Workflow",
                f"Could not create workflow:\n{exc}",
            )

    def _edit_selected_workflow(self) -> None:
        item = self.agent_list.currentItem()
        if item is None:
            QMessageBox.information(
                self,
                "Workflow",
                "Please select a workflow first.",
            )
            return
        item_type = str(item.data(_ROLE_ITEM_TYPE) or "assistant").strip().lower()
        workflow_id = str(item.data(_ROLE_WORKFLOW_ID) or "").strip()
        if item_type != "workflow" or not workflow_id:
            QMessageBox.information(
                self,
                "Workflow",
                "The selected item is not a workflow.",
            )
            return

        try:
            workflow = get_workflow(self.user["id"], workflow_id)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Workflow",
                f"Could not load workflow:\n{exc}",
            )
            return

        dialog = WorkflowEditorDialog(
            workflow=workflow,
            assistants=self._workflow_assistant_choices(editing_workflow_id=workflow_id),
            tools_by_graph=self._workflow_tools_by_graph(),
            parent=self,
        )
        if dialog.exec_() != QDialog.Accepted:
            return

        try:
            payload = dialog.workflow_payload()
            update_workflow(
                self.user["id"],
                workflow_id,
                name=payload["name"],
                description=payload["description"],
                definition=payload["definition"],
            )
            self._load_my_agents()
            self._select_agent_item(workflow_id=workflow_id)
            self.status_bar.showMessage("Workflow updated.", 4000)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Workflow",
                f"Could not update workflow:\n{exc}",
            )

    def _populate_agent_list(self, rows: list) -> None:
        previous_agent_id = str(self._current_agent_id or "").strip()
        previous_row_id = int(self._current_user_agent_id or 0)
        self.agent_list.clear()
        selected_item: Optional[QListWidgetItem] = None
        for row in (rows or []):
            raw_agent_id = str(row.get("agent_id") or "").strip()
            item_type = str(row.get("item_type") or "assistant").strip().lower()
            workflow_id = str(row.get("workflow_id") or "").strip()
            name = row.get("agent_name") or raw_agent_id or "?"
            desc = str(row.get("description") or "").strip()
            if not desc:
                desc = self._agent_pool_description_for(raw_agent_id)
            if desc.startswith("Graph:"):
                desc = ""
            resolved_agent_id = self._resolve_assistant_id(
                raw_agent_id,
                agent_name=str(name),
                description=desc,
            )
            if not desc:
                desc = self._agent_pool_description_for(resolved_agent_id)
            item = QListWidgetItem(f"  🤖  {name}")
            item.setData(_ROLE_AGENT_ID, resolved_agent_id or raw_agent_id)
            item.setData(_ROLE_ROW_ID, row["id"])
            item.setData(_ROLE_DESCRIPTION, desc)
            item.setData(_ROLE_ITEM_TYPE, item_type)
            item.setData(_ROLE_WORKFLOW_ID, workflow_id)
            item.setText(f"  {self._agent_icon(item_type)}  {name}")
            tooltip = f"ID: {resolved_agent_id or raw_agent_id}"
            if raw_agent_id and resolved_agent_id and raw_agent_id != resolved_agent_id:
                tooltip += f"\nLegacy ID: {raw_agent_id}"
            if item_type == "workflow" and workflow_id:
                tooltip += f"\nWorkflow: {workflow_id}"
            if desc:
                tooltip += f"\n\n{desc[:200]}"
            item.setToolTip(tooltip)
            self.agent_list.addItem(item)
            if previous_row_id and int(row.get("id") or 0) == previous_row_id:
                selected_item = item
            elif previous_agent_id and (resolved_agent_id or raw_agent_id) == previous_agent_id:
                selected_item = item

        if self.agent_list.count() <= 0:
            self._current_agent_id = ""
            self._current_user_agent_id = 0
            return

        if selected_item is None:
            selected_item = self.agent_list.item(0)
        if selected_item is not None:
            self.agent_list.setCurrentItem(selected_item)

    def _agent_pool_description_for(self, assistant_id: str) -> str:
        ag = self._agent_pool_entry(assistant_id)
        if ag is not None:
            desc = str(
                ag.get("_display_description")
                or ag.get("description")
                or ""
            ).strip()
            if desc:
                return desc
        return ""

    def _agent_pool_entry(self, assistant_id: str) -> dict | None:
        resolved_id = str(assistant_id or "").strip()
        if not resolved_id:
            return None
        for ag in self._agent_pool:
            if str(ag.get("assistant_id") or "").strip() == resolved_id:
                return ag
        return None

    def _on_agent_selected(self, current: QListWidgetItem, _prev) -> None:
        if not current:
            return
        agent_id = current.data(_ROLE_AGENT_ID)
        if not agent_id:
            return
        self._current_agent_id = agent_id
        self._current_user_agent_id = current.data(_ROLE_ROW_ID) or 0
        desc = current.data(_ROLE_DESCRIPTION) or ""
        item_type = str(current.data(_ROLE_ITEM_TYPE) or "assistant").strip().lower()
        icon = self._agent_icon(item_type)
        name = current.text().strip()
        if desc:
            self.chat_title_label.setText(
                f"  🤖  {name}"
                f"<span style='color:#40506a; font-size:11px;'>"
                f"  —  {desc[:80]}</span>"
            )
        else:
            self.chat_title_label.setText(f"  🤖  {name}")
        if desc:
            self.chat_title_label.setText(
                f"  {icon}  {name}"
                f"<span style='color:#40506a; font-size:11px;'>"
                f"  鈥? {desc[:80]}</span>"
            )
        else:
            self.chat_title_label.setText(f"  {icon}  {name}")
        title_suffix = (
            f"<span style='color:#40506a; font-size:11px;'>  - {desc[:80]}</span>"
            if desc
            else ""
        )
        self.chat_title_label.setText(f"  {icon}  {name}{title_suffix}")
        self._refresh_conversations()

    # ──────────────────────────────────────────────────────────────
    # Add agent from pool
    # ──────────────────────────────────────────────────────────────

    def _open_agent_picker(self) -> None:
        self._open_agent_picker_after_refresh = True
        if self._agent_thread and self._agent_thread.isRunning():
            self.status_bar.showMessage(
                "Agent pool is refreshing…", 3000
            )
            return
        self._refresh_agent_pool()

    def _show_agent_picker(self) -> None:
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
            if self.agent_list.count() > 0:
                self.agent_list.setCurrentRow(0)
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
        item_type = str(item.data(_ROLE_ITEM_TYPE) or "assistant").strip().lower()
        workflow_id = str(item.data(_ROLE_WORKFLOW_ID) or "").strip()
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
            self._hide_tool_approval_panel()
            self.chat_title_label.setText(
                "Select an agent and open a conversation"
            )
            self._render_chat()
        self.conv_list.clear()

        try:
            if item_type == "workflow" and workflow_id:
                delete_workflow(self.user["id"], workflow_id)
            else:
                remove_user_agent(row_id, self.user["id"])
            self._load_my_agents()
            self.status_bar.showMessage(
                "Removed item and all its conversations.", 4000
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
        self._load_my_agents()
        self.status_bar.showMessage(
            f"Agent pool refreshed — {len(agents)} available.", 4000
        )
        if self._open_agent_picker_after_refresh:
            self._open_agent_picker_after_refresh = False
            self._show_agent_picker()

    def _on_pool_error(self, err: str) -> None:
        self._open_agent_picker_after_refresh = False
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

    def _select_conversation_item(self, thread_id: str) -> None:
        for index in range(self.conv_list.count()):
            item = self.conv_list.item(index)
            if item and item.data(Qt.UserRole) == thread_id:
                self.conv_list.setCurrentItem(item)
                return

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
            info = self.client.create_thread(
                metadata={
                    "user_id": self.user["id"],
                    "working_folder": self._working_folder,
                    "user_service_url": get_base_url(),
                }
            )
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
        self._thread_needs_rehydrate = False
        self._hide_tool_approval_panel()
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
            self._thread_needs_rehydrate = False
            self._hide_tool_approval_panel()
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

        self._hide_tool_approval_panel()
        self._messages = [{"role": "system",
                           "content": "⏳  Loading conversation…"}]
        self._render_chat()

        worker = HistoryLoader(self.client, thread_id, self.user["id"])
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

    def _on_history_loaded(self, messages: list, source: str) -> None:
        self._messages = list(messages)
        self._thread_needs_rehydrate = source == "snapshot" and bool(messages)
        if not self._messages:
            self._thread_needs_rehydrate = False
            self._messages = [
                {"role": "system",
                 "content": "No messages yet — start the conversation!"}
            ]
        self._render_chat()
        self._refresh_pending_tool_panel()

    def _on_history_error(self, err: str) -> None:
        self._thread_needs_rehydrate = False
        self._hide_tool_approval_panel()
        self._messages = [
            {"role": "system", "content": f"⚠ Could not load history: {err}"}
        ]
        self._render_chat()

    # ──────────────────────────────────────────────────────────────
    # Send / stream
    # ──────────────────────────────────────────────────────────────

    def _message_with_attachments(
        self,
        text: str,
        attached_files: list[str],
        attached_folder: str = "",
    ) -> str:
        parts: list[str] = []
        if text:
            parts.append(text)
        if attached_folder:
            parts.append(f"Attached folder:\n- {attached_folder}")
        if attached_files:
            file_lines = "\n".join(f"- {path}" for path in attached_files)
            parts.append(f"Attached files:\n{file_lines}")
        return "\n\n".join(parts)

    def _snapshot_thread_messages(self) -> list[dict]:
        snapshot: list[dict] = []
        for msg in self._messages:
            role = str(msg.get("role") or "").strip().lower()
            if role not in {"user", "assistant", "tool"}:
                continue
            content = msg.get("content", "")
            if content is None:
                content = ""
            elif not isinstance(content, (str, list, dict)):
                content = str(content)
            snapshot.append({"role": role, "content": content})
        return snapshot

    def _langgraph_history_messages(self, user_payload: str) -> list[dict]:
        messages: list[dict] = []
        role_map = {"user": "human", "assistant": "ai"}
        for msg in self._messages:
            role = str(msg.get("role") or "").strip().lower()
            mapped_role = role_map.get(role)
            if not mapped_role:
                continue
            content = msg.get("content", "")
            if content is None:
                content = ""
            elif not isinstance(content, (str, list, dict)):
                content = str(content)
            if mapped_role == "ai" and isinstance(content, str) and not content.strip():
                continue
            messages.append({"role": mapped_role, "content": content})
        messages.append({"role": "human", "content": user_payload})
        return messages

    def _create_replacement_thread(self) -> str:
        info = self.client.create_thread(
            metadata={
                "user_id": self.user["id"],
                "working_folder": self._working_folder,
                "user_service_url": get_base_url(),
            }
        )
        new_thread_id = str(info.get("thread_id") or "").strip()
        if not new_thread_id:
            raise RuntimeError("Server returned no replacement thread_id.")
        update_thread_id(self._current_thread_id, new_thread_id, self.user["id"])
        self._current_thread_id = new_thread_id
        self._thread_needs_rehydrate = True
        self._refresh_conversations()
        self._select_conversation_item(new_thread_id)
        return new_thread_id

    def _should_rehydrate_thread(self) -> bool:
        if self._thread_needs_rehydrate:
            return True
        if not self._current_thread_id:
            return False
        local_messages = self._snapshot_thread_messages()
        if not local_messages:
            return False
        try:
            state = self.client.get_thread_state(self._current_thread_id)
        except Exception:
            return True
        remote_messages = get_messages_from_state(state or {})
        return len(remote_messages) < len(local_messages)

    def _persist_current_thread_snapshot(self) -> None:
        if not self._current_thread_id:
            return
        state = {
            "messages": self._snapshot_thread_messages(),
            "user_id": self.user["id"],
            "working_folder": self._working_folder,
        }
        save_thread_state_snapshot(self.user["id"], self._current_thread_id, state)

    def _on_send(self) -> None:
        text = self.input_edit.toPlainText().strip()
        attached_files = list(self._attached_files)
        attached_folder = self._attached_folder
        if not text and not attached_files and not attached_folder:
            return
        if not self._current_agent_id:
            QMessageBox.warning(self, "No Agent", "Please select an agent.")
            return
        if not self._current_thread_id:
            self._new_conversation()
            if not self._current_thread_id:
                return
        if self._maybe_resolve_pending_tool():
            return

        user_payload = self._message_with_attachments(
            text,
            attached_files,
            attached_folder,
        )
        history_messages = None
        if self._should_rehydrate_thread():
            try:
                self.client.get_thread_state(self._current_thread_id)
            except Exception:
                try:
                    self._create_replacement_thread()
                except Exception as exc:
                    QMessageBox.critical(
                        self,
                        "Conversation Recovery",
                        f"Could not recover the conversation thread:\n{exc}",
                    )
                    return
            history_messages = self._langgraph_history_messages(user_payload)
        self.input_edit.clear()
        self._clear_attachments()
        self._messages.append({"role": "user", "content": user_payload})
        self._messages.append({"role": "assistant", "content": ""})
        self._streaming = True
        self._cursor_visible = True
        self._render_chat()
        self._set_busy(True)

        worker = StreamWorker(
            self.client,
            self._current_thread_id,
            self._current_agent_id,
            user_payload,
            user_id=self.user["id"],
            working_folder=self._working_folder,
            user_service_url=get_base_url(),
            attached_files=attached_files,
            attached_folder=attached_folder,
            history_messages=history_messages,
        )
        qthread = QThread(self)
        worker.moveToThread(qthread)
        worker.token_received.connect(self._on_token)
        worker.workflow_message_received.connect(self._on_workflow_message)
        worker.run_finished.connect(self._on_stream_done)
        worker.run_error.connect(self._on_stream_error)
        worker.tool_approval_required.connect(self._on_tool_approval_required)
        qthread.started.connect(worker.run)
        worker.run_finished.connect(qthread.quit)
        worker.run_error.connect(qthread.quit)
        worker.tool_approval_required.connect(qthread.quit)
        self._stream_worker = worker
        self._stream_thread = qthread
        qthread.start()

        # Fire-and-forget: touch + title update in daemon thread
        _tid = self._current_thread_id
        _uid = self.user["id"]
        _title_src = text or ("Attached folder" if attached_folder else "Attached files")
        _title = " ".join(_title_src.split()[:6])[:50] or "Conversation"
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

    def _on_workflow_message(self, message: dict) -> None:
        role = str(message.get("role") or "assistant").strip().lower() or "assistant"
        content = message.get("content", "")
        if content is None:
            content = ""
        elif not isinstance(content, (str, list, dict)):
            content = str(content)

        if (
            role == "assistant"
            and self._messages
            and self._messages[-1]["role"] == "assistant"
            and not str(self._messages[-1].get("content") or "").strip()
        ):
            self._messages[-1]["content"] = content
        else:
            self._messages.append({"role": role, "content": content})
        self._render_chat()

    def _render_tick(self) -> None:
        return

    def _on_stream_done(self) -> None:
        self._pending_tool_request = None
        self._hide_tool_approval_panel(clear_request=False)
        self._streaming = False
        self._render_timer.stop()
        self._cursor_visible = False
        self._render_chat()
        self._cleanup_stream_thread()
        self._set_busy(False)
        try:
            self._persist_current_thread_snapshot()
        except Exception as exc:
            self.status_bar.showMessage(
                f"Warning: Could not persist conversation snapshot: {exc}",
                5000,
            )
        self.status_bar.showMessage("Done.", 3000)
        # Refresh conversation list to show updated title
        self._refresh_conversations()
        if self._current_thread_id:
            self._load_thread_history(self._current_thread_id)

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
        try:
            self._persist_current_thread_snapshot()
        except Exception as exc:
            self.status_bar.showMessage(
                f"Warning: Could not persist conversation snapshot: {exc}",
                5000,
            )

    def _maybe_resolve_pending_tool(self) -> bool:
        if not self._current_thread_id:
            return False
        try:
            pending = self.client.get_pending_tool(self._current_thread_id)
        except Exception:
            return False
        if not pending.get("pending"):
            self._hide_tool_approval_panel()
            return False
        self._pending_tool_request = pending
        self._show_tool_approval_panel(pending)
        self.status_bar.showMessage(
            "This conversation is waiting for tool parameter confirmation.",
            5000,
        )
        return True

    def _on_tool_approval_required(self, pending_tool: dict) -> None:
        self._pending_tool_request = pending_tool
        self._streaming = False
        self._render_timer.stop()
        self._cursor_visible = False
        self._cleanup_stream_thread()
        self._set_busy(False)
        self._render_chat()
        self.status_bar.showMessage("Tool call is waiting for confirmation.", 5000)
        self._show_tool_approval_panel(pending_tool)

    def _show_tool_approval_panel(self, pending_tool: dict) -> None:
        self._pending_tool_request = pending_tool
        self.tool_approval_panel.set_pending_tool(pending_tool)
        self._set_busy(False)

    def _hide_tool_approval_panel(self, clear_request: bool = True) -> None:
        self.tool_approval_panel.clear_pending_tool()
        if clear_request:
            self._pending_tool_request = None
        if not self._streaming:
            self._set_busy(False)

    def _refresh_pending_tool_panel(self) -> None:
        if not self._current_thread_id:
            self._hide_tool_approval_panel()
            return
        try:
            pending = self.client.get_pending_tool(self._current_thread_id)
        except Exception:
            self._hide_tool_approval_panel()
            return
        if pending.get("pending"):
            self._show_tool_approval_panel(pending)
        else:
            self._hide_tool_approval_panel()

    def _resume_tool_call(self, approved_tool_calls: list[dict]) -> None:
        if not self._current_thread_id or not self._current_agent_id:
            return
        self._pending_tool_request = None
        self.tool_approval_panel.clear_pending_tool()
        self._set_busy(True)
        self._streaming = True
        self._cursor_visible = True
        self._render_chat()

        worker = StreamWorker(
            self.client,
            self._current_thread_id,
            self._current_agent_id,
            "",
            user_id=self.user["id"],
            working_folder=self._working_folder,
            user_service_url=get_base_url(),
            attached_files=[],
            attached_folder="",
            history_messages=None,
            resume_tool_calls=approved_tool_calls,
        )
        qthread = QThread(self)
        worker.moveToThread(qthread)
        worker.token_received.connect(self._on_token)
        worker.run_finished.connect(self._on_stream_done)
        worker.run_error.connect(self._on_stream_error)
        worker.tool_approval_required.connect(self._on_tool_approval_required)
        qthread.started.connect(worker.run)
        worker.run_finished.connect(qthread.quit)
        worker.run_error.connect(qthread.quit)
        worker.tool_approval_required.connect(qthread.quit)
        self._stream_worker = worker
        self._stream_thread = qthread
        qthread.start()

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
        ".msg.markdown p { margin:0 0 0.55em 0; }"
        ".msg.markdown p:last-child { margin-bottom:0; }"
        ".msg.markdown ul, .msg.markdown ol { margin:0.35em 0 0.35em 1.2em; padding-left:1.1em; }"
        ".msg.markdown li { margin:0.12em 0; }"
        ".msg.markdown pre { background:#0a0a14; border:1px solid #24243a;"
        " border-radius:6px; padding:8px 10px; overflow-x:auto;"
        " white-space:pre-wrap; word-break:break-word; }"
        ".msg.markdown code { background:#0a0a14; border:1px solid #24243a;"
        " border-radius:4px; padding:0 4px; font-family:Consolas,'Courier New',monospace;"
        " font-size:12px; }"
        ".msg.markdown a { color:#7ab8ff; text-decoration:none; }"
        ".msg.markdown a:hover { text-decoration:underline; }"
        ".msg.markdown blockquote { margin:0.35em 0; padding-left:10px;"
        " border-left:3px solid #2f5f8f; color:#aab8cc; }"
        ".msg.markdown h1, .msg.markdown h2, .msg.markdown h3,"
        ".msg.markdown h4, .msg.markdown h5, .msg.markdown h6 {"
        " margin:0.15em 0 0.35em 0; line-height:1.2; }"
        ".msg.markdown table { border-collapse:collapse; width:100%;"
        " margin:0.45em 0; }"
        ".msg.markdown th, .msg.markdown td { border:1px solid #2b3854;"
        " padding:5px 7px; vertical-align:top; }"
        ".msg.markdown th { background:#18243a; color:#d8e6ff;"
        " font-weight:600; }"
        ".msg.markdown td { background:#111a2d; }"
        ".msg.markdown img { max-width:100%; height:auto;"
        " border:1px solid #26344d; margin:6px 0; }"
        "</style></head><body>"
    )

    def _render_chat(self) -> None:
        sb = self.chat_display.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 30
        old_value = sb.value()

        parts = [self._HTML_HEAD]
        self._file_messages = {}
        self._json_messages = {}
        for i, msg in enumerate(self._messages):
            is_last_streaming = (
                self._streaming
                and i == len(self._messages) - 1
                and msg["role"] == "assistant"
            )
            parts.append(self._msg_html(i, msg, is_last_streaming))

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
        else:
            sb.setValue(min(old_value, sb.maximum()))

    def _msg_html(
        self,
        index: int,
        msg: dict,
        is_streaming: bool = False,
    ) -> str:
        role = msg["role"]
        content = msg.get("content", "")

        file_messages: list[dict] = []
        json_content = ""
        text_content = str(content)
        if not is_streaming:
            file_messages, text_content, json_content = self._split_structured_content(
                content,
                include_json=(role == "tool"),
            )

        file_html = "".join(
            self._file_message_html(f"{index}-{file_index}", file_message)
            for file_index, file_message in enumerate(file_messages)
        )
        json_html = (
            self._json_message_html(index, json_content)
            if json_content.strip()
            else ""
        )
        structured_html = file_html + json_html
        if structured_html and not text_content.strip():
            return structured_html

        esc = _html.escape(text_content).replace("\n", "<br>")

        if role == "user":
            return (
                structured_html +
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
            md = _render_markdown_html(text_content)
            cursor_html = ""
            if is_streaming and self._cursor_visible:
                cursor_html = (
                    "<span style='display:inline-block; width:0.7em; color:#3ab8c8;"
                    " font-weight:600;'>▌</span>"
                )
            return (
                structured_html +
                "<table><tr>"
                "<td width='6'></td>"
                f"<td bgcolor='{bg}' style='padding:10px 14px;"
                " color:#c8d8e8; vertical-align:top;'>"
                f"<div class='lbl' style='color:{lbl_color};'>ASSISTANT</div>"
                f"<div class='msg markdown'>{md}{cursor_html}</div>"
                "</td>"
                "<td width='20%'></td>"
                "</tr></table>"
            )
        elif role == "tool":
            return (
                structured_html +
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
                structured_html +
                f"<p style='color:#404058; font-style:italic; font-size:12px;"
                f" text-align:center; margin:3px 30px;'>{esc}</p>"
            )

    def _split_file_messages(self, content) -> tuple[list[dict], str]:
        file_messages, text_content, _json_content = self._split_structured_content(
            content,
            include_json=False,
        )
        return file_messages, text_content

    def _split_structured_content(
        self,
        content,
        include_json: bool = False,
    ) -> tuple[list[dict], str, str]:
        if not isinstance(content, str):
            return [], str(content), ""

        text = content.strip()
        if not text:
            return [], content, ""

        try:
            payload = json.loads(text)
        except Exception:
            return self._split_embedded_structured_content(content, include_json)

        file_messages, text_content, json_content = self._structured_parts_from_payload(
            payload,
            include_json,
        )
        if file_messages or json_content:
            return file_messages, text_content, json_content
        return [], content, ""

    def _split_embedded_structured_content(
        self,
        content: str,
        include_json: bool,
    ) -> tuple[list[dict], str, str]:
        decoder = json.JSONDecoder()
        file_messages: list[dict] = []
        text_parts: list[str] = []
        json_parts: list[str] = []
        pos = 0

        while pos < len(content):
            start = content.find("{", pos)
            if start < 0:
                text_parts.append(content[pos:])
                break
            text_parts.append(content[pos:start])
            try:
                payload, consumed = decoder.raw_decode(content[start:])
            except Exception:
                text_parts.append(content[start:start + 1])
                pos = start + 1
                continue

            payload_file_messages, payload_text, payload_json = (
                self._structured_parts_from_payload(payload, include_json)
            )
            if payload_file_messages or payload_json:
                file_messages.extend(payload_file_messages)
                if payload_text.strip():
                    text_parts.append(payload_text)
                if payload_json.strip():
                    json_parts.append(payload_json)
            else:
                text_parts.append(content[start:start + consumed])
            pos = start + consumed

        if not file_messages and not json_parts:
            return [], content, ""
        return file_messages, "".join(text_parts).strip(), "\n\n".join(json_parts)

    def _structured_parts_from_payload(
        self,
        payload,
        include_json: bool,
    ) -> tuple[list[dict], str, str]:
        file_messages, stripped_payload = self._strip_file_messages_from_payload(
            payload
        )
        if include_json:
            return file_messages, "", self._json_payload_text(stripped_payload)
        return file_messages, self._text_from_payload(payload), ""

    def _strip_file_messages_from_payload(self, payload) -> tuple[list[dict], object]:
        file_messages: list[dict] = []

        if isinstance(payload, dict):
            stripped = {}
            for key, value in payload.items():
                if key == "file_message":
                    file_message = self._normalize_file_message(value)
                    if file_message:
                        file_messages.append(file_message)
                    continue
                if key == "file_messages":
                    if isinstance(value, list):
                        for item in value:
                            file_message = self._normalize_file_message(item)
                            if file_message:
                                file_messages.append(file_message)
                    continue

                nested_file_messages, stripped_value = (
                    self._strip_file_messages_from_payload(value)
                )
                file_messages.extend(nested_file_messages)
                stripped[key] = stripped_value
            return file_messages, stripped

        if isinstance(payload, list):
            stripped_items = []
            for item in payload:
                nested_file_messages, stripped_item = (
                    self._strip_file_messages_from_payload(item)
                )
                file_messages.extend(nested_file_messages)
                stripped_items.append(stripped_item)
            return file_messages, stripped_items

        return file_messages, payload

    def _text_from_payload(self, payload) -> str:
        text_parts: list[str] = []

        if isinstance(payload, dict):
            for key in ("markdown", "message", "content", "text", "analysis", "summary"):
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    text_parts.append(value.strip())
        elif isinstance(payload, list):
            for item in payload:
                item_text = self._text_from_payload(item)
                if item_text.strip():
                    text_parts.append(item_text.strip())
                elif isinstance(item, str) and item.strip():
                    text_parts.append(item.strip())

        return "\n\n".join(text_parts)

    def _json_payload_text(self, payload) -> str:
        if payload in ({}, [], None, ""):
            return ""
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def _normalize_file_message(self, file_message) -> dict | None:
        if not isinstance(file_message, dict):
            return None

        file_type = file_message.get("file_type")
        if not isinstance(file_type, str) or not file_type.strip():
            return None

        file_names: list[str] = []
        raw_file_names = file_message.get("file_names")
        if isinstance(raw_file_names, list):
            for item in raw_file_names:
                if isinstance(item, str) and item.strip():
                    file_name = item.strip()
                    if file_name not in file_names:
                        file_names.append(file_name)

        file_name = file_message.get("file_name")
        if isinstance(file_name, str) and file_name.strip():
            file_name = file_name.strip()
            if file_name not in file_names:
                file_names.insert(0, file_name)

        if not file_names:
            return None

        normalized = {
            "file_name": file_names[0],
            "file_type": file_type.strip(),
        }
        if len(file_names) > 1:
            normalized["file_names"] = file_names
        return normalized

    def _extract_file_message(self, content) -> dict | None:
        if not isinstance(content, str):
            return None

        text = content.strip()
        if not text:
            return None

        try:
            payload = json.loads(text)
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None

        return self._normalize_file_message(payload.get("file_message"))

    def _file_message_html(self, index: int | str, file_message: dict) -> str:
        file_id = f"file-{index}"
        self._file_messages[file_id] = file_message

        file_names: list[str] = []
        raw_file_names = file_message.get("file_names")
        if isinstance(raw_file_names, list):
            for item in raw_file_names:
                if isinstance(item, str) and item.strip():
                    file_name = item.strip()
                    if file_name not in file_names:
                        file_names.append(file_name)

        file_name = str(file_message.get("file_name") or "")
        if file_name and file_name not in file_names:
            file_names.insert(0, file_name)

        file_type = file_message["file_type"].upper()
        primary_name = file_names[0] if file_names else file_name
        display_name = os.path.basename(primary_name) or primary_name
        if len(file_names) > 1:
            display_name = f"{display_name} (+{len(file_names) - 1})"
        esc_type = _html.escape(file_type)
        esc_name = _html.escape(display_name)
        esc_path = _html.escape(file_names[0] if file_names else file_name)
        if len(file_names) > 1:
            esc_path += f"<br>{_html.escape(f'+{len(file_names) - 1} more files')}"
        href = f"filemsg:{file_id}"

        return (
            "<table><tr>"
            "<td width='8%'></td>"
            "<td bgcolor='#102820' style='padding:10px 14px;"
            " color:#cceee0; vertical-align:top; border:1px solid #245840;'>"
            f"<a href='{href}' style='text-decoration:none; color:#cceee0;'>"
            f"<div class='lbl' style='color:#4bc08a;'>FILE ? {esc_type}</div>"
            f"<div class='msg' style='font-size:13px; color:#d8fff0;'>{esc_name}</div>"
            f"<div class='msg' style='font-size:11px; color:#78a890;'>{esc_path}</div>"
            "</a>"
            "</td>"
            "<td width='8%'></td>"
            "</tr></table>"
        )

    def _json_message_html(self, index: int | str, json_content: str) -> str:
        json_id = f"json-{index}"
        self._json_messages[json_id] = json_content

        expanded = json_id in self._expanded_json_messages
        href = f"jsonmsg:{json_id}"
        label = "[-] TOOL JSON" if expanded else "[+] TOOL JSON"
        esc_label = _html.escape(label)
        esc_json = _html.escape(json_content)
        if expanded:
            body = (
                "<pre style='margin:8px 0 0 0; white-space:pre-wrap;"
                " word-break:break-word; font-family:Consolas,\"Courier New\",monospace;"
                " font-size:12px; line-height:1.45; color:#d8e4ff;'>"
                f"{esc_json}</pre>"
            )
        else:
            compact = " ".join(json_content.split())
            if len(compact) > 180:
                compact = compact[:177] + "..."
            body = (
                "<div class='msg' style='font-size:12px; color:#8fa0c0;"
                " margin-top:4px;'>"
                f"{_html.escape(compact)}</div>"
            )

        return (
            "<table><tr>"
            "<td width='8%'></td>"
            "<td bgcolor='#101828' style='padding:10px 14px;"
            " color:#d8e4ff; vertical-align:top; border:1px solid #273a58;'>"
            f"<a href='{href}' style='text-decoration:none; color:#85b7ff;'>"
            f"<div class='lbl' style='color:#85b7ff;'>{esc_label}</div>"
            "</a>"
            f"{body}"
            "</td>"
            "<td width='8%'></td>"
            "</tr></table>"
        )

    def _file_message_from_url(self, url: str) -> dict | None:
        if not url.startswith("filemsg:"):
            return None
        file_id = url.split(":", 1)[1]
        return self._file_messages.get(file_id)

    def _toggle_json_message_from_url(self, url: str) -> bool:
        if not url.startswith("jsonmsg:"):
            return False
        json_id = url.split(":", 1)[1]
        if json_id not in self._json_messages:
            return False
        if json_id in self._expanded_json_messages:
            self._expanded_json_messages.remove(json_id)
        else:
            self._expanded_json_messages.add(json_id)
        self._render_chat()
        return True

    def _on_chat_anchor_clicked(self, url: QUrl) -> None:
        href = url.toString()
        if self._toggle_json_message_from_url(href):
            return

        file_message = self._file_message_from_url(href)
        if file_message:
            self._view_file_message(file_message)
            return
        if url.isValid() and not url.isEmpty():
            QDesktopServices.openUrl(url)

    def _on_chat_context_menu(self, pos) -> None:
        href = self.chat_display.anchorAt(pos)
        file_message = self._file_message_from_url(href)
        if not file_message:
            menu = self.chat_display.createStandardContextMenu()
            menu.exec_(self.chat_display.mapToGlobal(pos))
            return

        menu = QMenu(self)
        view_act = menu.addAction("View")
        save_act = menu.addAction("Save As...")
        chosen = menu.exec_(self.chat_display.mapToGlobal(pos))
        if chosen == view_act:
            self._view_file_message(file_message)
        elif chosen == save_act:
            self._save_file_message_as(file_message)

    def _view_file_message(self, file_message: dict) -> None:
        file_name = file_message["file_name"]
        if not os.path.isfile(file_name):
            QMessageBox.warning(
                self,
                "File",
                f"File does not exist:\n{file_name}",
            )
            return

        viewer_host = getattr(self, "viewer_host", None)
        if viewer_host is not None and viewer_host.has_viewer_for(file_message):
            try:
                viewer_host.open_file_message(file_message)
                self._ensure_viewer_visible()
                self.status_bar.showMessage(
                    f"Viewing {os.path.basename(file_name) or file_name}",
                    3000,
                )
            except Exception as exc:
                QMessageBox.critical(
                    self,
                    "View File",
                    f"Could not open viewer:\n{exc}",
                )
            return

        QDesktopServices.openUrl(QUrl.fromLocalFile(file_name))

    def _ensure_viewer_visible(self) -> None:
        viewer_host = getattr(self, "viewer_host", None)
        workspace_splitter = getattr(self, "workspace_splitter", None)
        if viewer_host is None or workspace_splitter is None:
            return

        viewer_host.show()
        sizes = workspace_splitter.sizes()
        total = sum(sizes) or workspace_splitter.width()
        if len(sizes) >= 2 and sizes[1] < 260:
            viewer_width = min(520, max(360, total // 3))
            workspace_splitter.setSizes([max(360, total - viewer_width), viewer_width])

    def _save_file_message_as(self, file_message: dict) -> None:
        src = file_message["file_name"]
        if not os.path.isfile(src):
            QMessageBox.warning(
                self,
                "File",
                f"File does not exist:\n{src}",
            )
            return

        suffix = file_message["file_type"].lower().lstrip(".") or "file"
        default_name = os.path.basename(src) or f"download.{suffix}"
        default_path = os.path.join(os.path.expanduser("~"), default_name)
        target, _ = QFileDialog.getSaveFileName(
            self,
            "Save As",
            default_path,
            f"{file_message['file_type']} Files (*.{suffix});;All Files (*)",
        )
        if not target:
            return

        try:
            shutil.copyfile(src, target)
            self.status_bar.showMessage(f"Saved file to {target}", 4000)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Save As",
                f"Could not save file:\n{exc}",
            )

    # ──────────────────────────────────────────────────────────────
    # Busy state
    # ──────────────────────────────────────────────────────────────

    def _set_busy(self, busy: bool) -> None:
        approval_pending = bool(self._pending_tool_request) and self.tool_approval_panel.isVisible()
        self.send_btn.setEnabled(not busy and not approval_pending)
        self.stop_btn.setEnabled(busy)
        self.input_edit.setReadOnly(busy or approval_pending)
        if busy:
            self.spinner.start()
            self.status_bar.showMessage("Agent is thinking…")
        else:
            self.spinner.stop()

    # ──────────────────────────────────────────────────────────────
    # Menu / toolbar actions
    # ──────────────────────────────────────────────────────────────

    def _load_user_settings(self) -> None:
        try:
            settings = get_user_settings(self.user["id"])
            self.user.update(settings)
            self._set_working_folder(settings.get("working_folder", ""))
        except Exception as exc:
            self.status_bar.showMessage(
                f"Error loading user settings: {exc}", 5000
            )

    def _set_working_folder(self, folder: str) -> None:
        self._working_folder = os.path.normpath(folder) if folder else ""
        self.user["working_folder"] = self._working_folder
        self._update_working_folder_label()

    def _update_working_folder_label(self) -> None:
        folder = self._working_folder
        if not folder:
            self.working_folder_label.setText("Work folder: not set")
            self.working_folder_label.setToolTip("No working folder configured")
            return

        display = folder
        if len(display) > 70:
            display = "..." + display[-67:]
        self.working_folder_label.setText(f"Work folder: {display}")
        self.working_folder_label.setToolTip(folder)

    def _choose_working_folder(self) -> None:
        start_dir = self._working_folder
        if not start_dir or not os.path.isdir(start_dir):
            start_dir = os.path.expanduser("~")

        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Working Folder",
            start_dir,
            QFileDialog.ShowDirsOnly,
        )
        if not folder:
            return

        folder = os.path.normpath(folder)
        try:
            settings = update_working_folder(self.user["id"], folder)
            self.user.update(settings)
            self._set_working_folder(settings.get("working_folder", folder))
            self.status_bar.showMessage("Working folder saved.", 4000)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Working Folder",
                f"Could not save the working folder:\n{exc}",
            )

    def _open_tools(self) -> None:
        assistant_id = self._current_agent_id
        if not assistant_id:
            QMessageBox.information(
                self,
                "No Agent Selected",
                "Please select an agent first.",
            )
            return

        try:
            assistant = self.client.get_assistant(assistant_id)
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Tools",
                f"Could not resolve the current agent:\n{exc}",
            )
            return

        graph_id = str(assistant.get("graph_id") or "").strip()
        if not graph_id:
            QMessageBox.warning(
                self,
                "Tools",
                "This agent has no graph_id, so tool lookup cannot be narrowed.",
            )
            return

        tools = scan_tools(_PROJECT_ROOT, graph_id=graph_id)
        if not tools:
            QMessageBox.information(
                self,
                "Tools",
                f"No tools were found for graph '{graph_id}'.",
            )
            return

        agent_name = str(
            assistant.get("name")
            or assistant.get("graph_id")
            or assistant_id
        ).strip()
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
                "Make sure the embedded graph server is running.",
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


_MD_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_URL_PATTERN = r"(<[^>]+>|&lt;.*?&gt;|[^)\s]+)"
_MD_IMAGE_RE = re.compile(rf'!\[([^\]]*)\]\({_MD_URL_PATTERN}(?:\s+"[^"]*")?\)')
_MD_LINK_RE = re.compile(rf'(?<!!)\[([^\]]+)\]\({_MD_URL_PATTERN}(?:\s+"[^"]*")?\)')
_MD_BOLD_RE = re.compile(r'(\*\*|__)(.+?)\1')
_MD_ITALIC_STAR_RE = re.compile(r'(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)')
_MD_ITALIC_UNDERSCORE_RE = re.compile(r'(?<!_)_(?!\s)(.+?)(?<!\s)_(?!_)')
_MD_BLOCK_MATH_RE = re.compile(r"(?<!\\)\$\$([^\n$]+?)(?<!\\)\$\$")
_MD_INLINE_MATH_RE = re.compile(r"(?<!\\)\$([^\n$]+?)(?<!\\)\$")


def _clean_markdown_url(raw_url: str) -> str:
    url = _html.unescape(raw_url.strip())
    if url.startswith("<") and url.endswith(">"):
        url = url[1:-1].strip()
    if os.path.isabs(url):
        return QUrl.fromLocalFile(os.path.normpath(url)).toString()
    return url


def _strip_simple_math_delimiters(text: str) -> str:
    if not text or "$" not in text:
        return text

    text = _MD_BLOCK_MATH_RE.sub(lambda m: m.group(1).strip(), text)
    text = _MD_INLINE_MATH_RE.sub(lambda m: m.group(1).strip(), text)
    return text


def _split_markdown_table_row(line: str) -> list[str]:
    row = line.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|"):
        row = row[:-1]
    return [cell.strip() for cell in row.split("|")]


def _is_markdown_table_separator(line: str) -> bool:
    cells = _split_markdown_table_row(line)
    if not cells:
        return False
    for cell in cells:
        marker = cell.replace(" ", "")
        if not re.match(r"^:?-{3,}:?$", marker):
            return False
    return True


def _markdown_table_alignments(separator_line: str) -> list[str]:
    alignments: list[str] = []
    for cell in _split_markdown_table_row(separator_line):
        marker = cell.replace(" ", "")
        if marker.startswith(":") and marker.endswith(":"):
            alignments.append("center")
        elif marker.endswith(":"):
            alignments.append("right")
        else:
            alignments.append("left")
    return alignments


def _render_markdown_table(
    headers: list[str],
    alignments: list[str],
    rows: list[list[str]],
) -> str:
    def cell_style(index: int, header: bool = False) -> str:
        align = alignments[index] if index < len(alignments) else "left"
        background = "#18243a" if header else "#111a2d"
        color = "#d8e6ff" if header else "#c8d8e8"
        weight = " font-weight:600;" if header else ""
        return (
            "border:1px solid #2b3854; padding:5px 7px; vertical-align:top;"
            f" text-align:{align}; background:{background}; color:{color};{weight}"
        )

    column_count = max([len(headers), *(len(row) for row in rows)] or [0])
    if column_count <= 0:
        return ""

    padded_headers = headers + [""] * (column_count - len(headers))
    html = [
        "<table style='border-collapse:collapse; width:100%; margin:0.45em 0;'>",
        "<thead><tr>",
    ]
    for index, header in enumerate(padded_headers):
        html.append(
            f"<th style='{cell_style(index, True)}'>"
            f"{_render_markdown_inline(header)}</th>"
        )
    html.append("</tr></thead><tbody>")
    for row in rows:
        padded_row = row + [""] * (column_count - len(row))
        html.append("<tr>")
        for index, cell in enumerate(padded_row):
            html.append(
                f"<td style='{cell_style(index)}'>"
                f"{_render_markdown_inline(cell)}</td>"
            )
        html.append("</tr>")
    html.append("</tbody></table>")
    return "".join(html)


def _render_markdown_inline(text: str) -> str:
    if not text:
        return ""

    code_spans: list[str] = []

    def _stash_code(match: re.Match) -> str:
        code_spans.append(_html.escape(match.group(1)))
        return f"@@CODE{len(code_spans) - 1}@@"

    rendered = _MD_INLINE_CODE_RE.sub(_stash_code, text)
    rendered = _strip_simple_math_delimiters(rendered)
    rendered = _html.escape(rendered)
    rendered = _MD_IMAGE_RE.sub(
        lambda m: (
            f'<img src="{_html.escape(_clean_markdown_url(m.group(2)), quote=True)}" '
            f'alt="{_html.escape(m.group(1), quote=True)}" />'
        ),
        rendered,
    )
    rendered = _MD_LINK_RE.sub(
        lambda m: (
            f'<a href="{_html.escape(_clean_markdown_url(m.group(2)), quote=True)}">'
            f"{m.group(1)}</a>"
        ),
        rendered,
    )
    rendered = _MD_BOLD_RE.sub(r"<strong>\2</strong>", rendered)
    rendered = _MD_ITALIC_STAR_RE.sub(r"<em>\1</em>", rendered)
    rendered = _MD_ITALIC_UNDERSCORE_RE.sub(r"<em>\1</em>", rendered)

    for idx, code in enumerate(code_spans):
        rendered = rendered.replace(f"@@CODE{idx}@@", f"<code>{code}</code>")
    return rendered


def _render_markdown_html(text: str) -> str:
    if not isinstance(text, str):
        text = str(text or "")
    text = _strip_simple_math_delimiters(text)

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    html_parts: list[str] = []
    paragraph_lines: list[str] = []
    list_type: str | None = None
    list_items: list[str] = []
    in_code = False
    code_lines: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph_lines
        if not paragraph_lines:
            return
        body = "<br>".join(_render_markdown_inline(line) for line in paragraph_lines)
        html_parts.append(f"<p>{body}</p>")
        paragraph_lines = []

    def flush_list() -> None:
        nonlocal list_type, list_items
        if not list_type or not list_items:
            list_type = None
            list_items = []
            return
        html_parts.append(
            f"<{list_type}>"
            + "".join(f"<li>{item}</li>" for item in list_items)
            + f"</{list_type}>"
        )
        list_type = None
        list_items = []

    i = 0
    while i < len(lines):
        raw_line = lines[i]
        i += 1
        line = raw_line.rstrip()
        stripped = line.strip()

        if in_code:
            if stripped.startswith("```"):
                html_parts.append(
                    "<pre><code>"
                    + _html.escape("\n".join(code_lines))
                    + "</code></pre>"
                )
                in_code = False
                code_lines = []
            else:
                code_lines.append(raw_line)
            continue

        if stripped.startswith("```"):
            flush_paragraph()
            flush_list()
            in_code = True
            code_lines = []
            continue

        if not stripped:
            flush_paragraph()
            flush_list()
            continue

        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            flush_paragraph()
            flush_list()
            level = len(heading.group(1))
            html_parts.append(
                f"<h{level}>{_render_markdown_inline(heading.group(2))}</h{level}>"
            )
            continue

        next_line = lines[i].strip() if i < len(lines) else ""
        if "|" in stripped and _is_markdown_table_separator(next_line):
            flush_paragraph()
            flush_list()
            headers = _split_markdown_table_row(stripped)
            alignments = _markdown_table_alignments(next_line)
            i += 1
            rows: list[list[str]] = []
            while i < len(lines):
                candidate = lines[i].strip()
                if not candidate or "|" not in candidate:
                    break
                if _is_markdown_table_separator(candidate):
                    break
                rows.append(_split_markdown_table_row(candidate))
                i += 1
            html_parts.append(_render_markdown_table(headers, alignments, rows))
            continue

        unordered = re.match(r"^\s*[-*+]\s+(.*)$", raw_line)
        ordered = re.match(r"^\s*\d+\.\s+(.*)$", raw_line)
        if unordered or ordered:
            flush_paragraph()
            item_html = _render_markdown_inline((unordered or ordered).group(1))
            current_type = "ul" if unordered else "ol"
            if list_type and list_type != current_type:
                flush_list()
            list_type = current_type
            list_items.append(item_html)
            continue

        flush_list()
        paragraph_lines.append(stripped)

    if in_code:
        html_parts.append(
            "<pre><code>" + _html.escape("\n".join(code_lines)) + "</code></pre>"
        )

    flush_paragraph()
    flush_list()
    return "".join(html_parts)
