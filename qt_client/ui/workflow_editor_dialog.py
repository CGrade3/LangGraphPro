from __future__ import annotations

import json
from typing import Any

from PyQt5.QtCore import QEvent, QObject, Qt, QMimeData
from PyQt5.QtGui import QDrag
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

try:
    from NodeGraphQt import BaseNode, NodeGraph
except Exception:  # pragma: no cover - optional runtime dependency
    BaseNode = None
    NodeGraph = None


_NODE_TYPE_START = "start"
_NODE_TYPE_END = "end"
_NODE_TYPE_ASSISTANT = "assistant"
_NODE_TYPE_TOOL = "tool"
_NODE_TYPE_BRANCH = "branch"
_WORKFLOW_NODE_MIME = "application/x-langgraph-workflow-node"
_ROLE_NODE_PAYLOAD = Qt.UserRole + 20


class WorkflowPaletteTree(QTreeWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderHidden(True)
        self.setRootIsDecorated(True)
        self.setIndentation(16)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragOnly)
        self.setDefaultDropAction(Qt.CopyAction)
        self.setUniformRowHeights(True)

    def mimeTypes(self) -> list[str]:  # noqa: D401
        return [_WORKFLOW_NODE_MIME]

    def mimeData(self, items: list[QTreeWidgetItem]) -> QMimeData:  # noqa: D401
        mime = QMimeData()
        if not items:
            return mime
        payload = items[0].data(0, _ROLE_NODE_PAYLOAD) or {}
        mime.setData(_WORKFLOW_NODE_MIME, json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        return mime

    def startDrag(self, supportedActions):  # noqa: N802
        item = self.currentItem()
        if item is None:
            return
        drag = QDrag(self)
        drag.setMimeData(self.mimeData([item]))
        drag.exec_(supportedActions or Qt.CopyAction)


class _CanvasDropFilter(QObject):
    def __init__(self, dialog: "WorkflowEditorDialog") -> None:
        super().__init__(dialog)
        self._dialog = dialog

    def eventFilter(self, obj, event):  # noqa: N802
        event_type = event.type()
        if event_type in (QEvent.DragEnter, QEvent.DragMove):
            if self._dialog._accepts_workflow_drop(getattr(event, "mimeData", lambda: None)()):
                event.acceptProposedAction()
                return True
        if event_type == QEvent.Drop:
            if self._dialog._handle_workflow_drop(obj, event):
                return True
        return False


if BaseNode is not None:
    class WorkflowStartNode(BaseNode):
        __identifier__ = "workflow"
        NODE_NAME = "Start"

        def __init__(self):
            super().__init__()
            self.add_output("next")
            self.create_property("workflow_node_type", _NODE_TYPE_START)


    class WorkflowEndNode(BaseNode):
        __identifier__ = "workflow"
        NODE_NAME = "End"

        def __init__(self):
            super().__init__()
            self.add_input("in")
            self.create_property("workflow_node_type", _NODE_TYPE_END)


    class WorkflowAssistantNode(BaseNode):
        __identifier__ = "workflow"
        NODE_NAME = "Assistant"

        def __init__(self):
            super().__init__()
            self.add_input("in")
            self.add_output("out")
            self.create_property("workflow_node_type", _NODE_TYPE_ASSISTANT)
            self.create_property("assistant_id", "")
            self.create_property("prompt_template", "{last_text}")


    class WorkflowToolNode(BaseNode):
        __identifier__ = "workflow"
        NODE_NAME = "Tool"

        def __init__(self):
            super().__init__()
            self.add_input("in")
            self.add_output("out")
            self.create_property("workflow_node_type", _NODE_TYPE_TOOL)
            self.create_property("graph_id", "")
            self.create_property("tool_name", "")
            self.create_property("args_json", "{}")


    class WorkflowBranchNode(BaseNode):
        __identifier__ = "workflow"
        NODE_NAME = "Branch"

        def __init__(self):
            super().__init__()
            self.add_input("in")
            self.add_output("true")
            self.add_output("false")
            self.create_property("workflow_node_type", _NODE_TYPE_BRANCH)
            self.create_property("expression", "False")


class WorkflowEditorDialog(QDialog):
    def __init__(
        self,
        *,
        workflow: dict | None = None,
        assistants: list[dict] | None = None,
        tools_by_graph: dict[str, list[dict]] | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._workflow = workflow or {}
        self._assistants = list(assistants or [])
        self._tools_by_graph = {
            str(key): list(value or [])
            for key, value in (tools_by_graph or {}).items()
        }
        self._graph = None
        self._current_node = None
        self._loading_properties = False
        self._field_rows: dict[str, tuple[QLabel, QWidget]] = {}
        self._canvas_drop_filter: _CanvasDropFilter | None = None

        self.setWindowTitle("Workflow Editor")
        self.resize(1380, 820)
        self.setMinimumSize(1100, 700)
        self._build_ui()
        self._init_graph()
        self._load_workflow()

    def workflow_payload(self) -> dict[str, Any]:
        name = self.name_edit.text().strip()
        if not name:
            raise ValueError("Workflow name is required.")
        return {
            "name": name,
            "description": self.description_edit.toPlainText().strip(),
            "definition": self._serialize_definition(),
        }

    def _build_ui(self) -> None:
        self.setStyleSheet(
            """
            QDialog {
                background: #0b1220;
                color: #dbe7f5;
            }
            QLabel#headingLabel {
                font-size: 22px;
                font-weight: 700;
                color: #f3f7fd;
            }
            QLabel#subtleLabel {
                color: #89a0bb;
                font-size: 12px;
            }
            QFrame#panel {
                background: #101a2c;
                border: 1px solid #1b2a42;
                border-radius: 18px;
            }
            QFrame#palettePanel {
                background: #0e1728;
                border: 1px solid #1b2a42;
                border-radius: 18px;
            }
            QFrame#canvasPanel {
                background: #0f1728;
                border: 1px solid #1b2a42;
                border-radius: 20px;
            }
            QTreeWidget {
                background: transparent;
                border: none;
                outline: none;
                color: #deebf7;
                padding: 2px 0;
            }
            QTreeWidget::item {
                min-height: 28px;
                padding: 4px 8px;
                border-radius: 10px;
            }
            QTreeWidget::item:hover {
                background: rgba(70, 114, 184, 0.16);
            }
            QTreeWidget::item:selected {
                background: rgba(74, 144, 226, 0.22);
                color: #f7fbff;
            }
            QLineEdit, QPlainTextEdit, QComboBox {
                background: #0c1525;
                color: #eef4fb;
                border: 1px solid #22344f;
                border-radius: 12px;
                padding: 8px 10px;
                selection-background-color: #2b6cb0;
            }
            QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus {
                border: 1px solid #4d8dd8;
            }
            QComboBox::drop-down {
                border: none;
                width: 24px;
            }
            QPushButton {
                background: #132238;
                color: #eef4fb;
                border: 1px solid #243754;
                border-radius: 12px;
                padding: 9px 16px;
                font-weight: 600;
            }
            QPushButton:hover {
                background: #1a2e4a;
                border-color: #35517a;
            }
            QPushButton:pressed {
                background: #0f1d31;
            }
            QPushButton#primaryButton {
                background: #2e6fd1;
                border-color: #3b82f6;
            }
            QPushButton#primaryButton:hover {
                background: #3b82f6;
            }
            QPushButton#dangerButton {
                background: #251722;
                border-color: #4e2b45;
            }
            QPushButton#dangerButton:hover {
                background: #352034;
            }
            QLabel#sectionLabel {
                color: #9bb1ca;
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 1px;
            }
            QLabel#fieldLabel {
                color: #d6e2f0;
                font-size: 12px;
                font-weight: 600;
            }
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(14)

        header = QFrame()
        header.setObjectName("panel")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 18, 20, 18)
        header_layout.setSpacing(18)

        title_col = QVBoxLayout()
        title_col.setSpacing(4)
        heading = QLabel("Visual Workflow Builder")
        heading.setObjectName("headingLabel")
        subtitle = QLabel("Drag, connect, and orchestrate assistants or tools.")
        subtitle.setObjectName("subtleLabel")
        title_col.addWidget(heading)
        title_col.addWidget(subtitle)
        header_layout.addLayout(title_col, 1)

        meta_col = QVBoxLayout()
        meta_col.setSpacing(10)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Workflow name")
        self.description_edit = QPlainTextEdit()
        self.description_edit.setPlaceholderText("What this workflow is for.")
        self.description_edit.setFixedHeight(82)
        meta_col.addWidget(self._field_block("Name", self.name_edit))
        meta_col.addWidget(self._field_block("Description", self.description_edit))
        header_layout.addLayout(meta_col, 1)
        root.addWidget(header)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(8)
        splitter.setStyleSheet(
            "QSplitter::handle { background: transparent; }"
        )

        palette_panel = QFrame()
        palette_panel.setObjectName("palettePanel")
        palette_panel.setMinimumWidth(280)
        palette_panel.setMaximumWidth(360)
        palette_layout = QVBoxLayout(palette_panel)
        palette_layout.setContentsMargins(18, 18, 18, 18)
        palette_layout.setSpacing(12)

        palette_label = QLabel("LIBRARY")
        palette_label.setObjectName("sectionLabel")
        palette_title = QLabel("Agents and tools")
        palette_title.setStyleSheet(
            "font-size: 18px; font-weight: 700; color: #f4f7fb;"
        )
        palette_hint = QLabel("Drag a node from the tree and drop it on the canvas.")
        palette_hint.setObjectName("subtleLabel")
        self.palette_tree = WorkflowPaletteTree()
        self.palette_tree.setObjectName("workflowPalette")
        palette_layout.addWidget(palette_label)
        palette_layout.addWidget(palette_title)
        palette_layout.addWidget(palette_hint)
        palette_layout.addWidget(self.palette_tree, 1)
        splitter.addWidget(palette_panel)

        canvas_panel = QFrame()
        canvas_panel.setObjectName("canvasPanel")
        canvas_layout = QVBoxLayout(canvas_panel)
        canvas_layout.setContentsMargins(18, 18, 18, 18)
        canvas_layout.setSpacing(12)

        tools_row = QHBoxLayout()
        tools_row.setSpacing(10)
        canvas_label = QLabel("CANVAS")
        canvas_label.setObjectName("sectionLabel")
        tools_row.addWidget(canvas_label)
        tools_row.addStretch(1)

        self.add_branch_btn = QPushButton("Branch")
        self.delete_node_btn = QPushButton("Delete")
        self.delete_node_btn.setObjectName("dangerButton")
        self.fit_view_btn = QPushButton("Fit View")
        for btn in (
            self.add_branch_btn,
            self.delete_node_btn,
            self.fit_view_btn,
        ):
            tools_row.addWidget(btn)
        canvas_layout.addLayout(tools_row)

        self.canvas_host = QWidget()
        self.canvas_layout = QVBoxLayout(self.canvas_host)
        self.canvas_layout.setContentsMargins(0, 0, 0, 0)
        self.canvas_layout.setSpacing(0)
        canvas_layout.addWidget(self.canvas_host, 1)
        splitter.addWidget(canvas_panel)

        inspector_panel = QFrame()
        inspector_panel.setObjectName("panel")
        inspector_panel.setMinimumWidth(360)
        inspector_panel.setMaximumWidth(440)
        inspector_layout = QVBoxLayout(inspector_panel)
        inspector_layout.setContentsMargins(18, 18, 18, 18)
        inspector_layout.setSpacing(12)

        inspector_label = QLabel("INSPECTOR")
        inspector_label.setObjectName("sectionLabel")
        self.node_title = QLabel("No node selected")
        self.node_title.setStyleSheet(
            "font-size: 18px; font-weight: 700; color: #f4f7fb;"
        )
        self.node_hint = QLabel("Select a node to edit its settings.")
        self.node_hint.setObjectName("subtleLabel")
        inspector_layout.addWidget(inspector_label)
        inspector_layout.addWidget(self.node_title)
        inspector_layout.addWidget(self.node_hint)

        self.node_name_edit = QLineEdit()
        self.assistant_combo = QComboBox()
        self.prompt_edit = QPlainTextEdit()
        self.prompt_edit.setPlaceholderText("{user_input} or {last_text}")
        self.prompt_edit.setFixedHeight(110)
        self.graph_combo = QComboBox()
        self.tool_combo = QComboBox()
        self.args_edit = QPlainTextEdit()
        self.args_edit.setPlaceholderText('{"filename": "{last_text}"}')
        self.args_edit.setFixedHeight(150)
        self.expression_edit = QPlainTextEdit()
        self.expression_edit.setPlaceholderText('contains(last_text, "error")')
        self.expression_edit.setFixedHeight(110)

        inspector_layout.addWidget(self._register_field_row("node_name", "Node Name", self.node_name_edit))
        inspector_layout.addWidget(self._register_field_row("assistant", "Assistant", self.assistant_combo))
        inspector_layout.addWidget(self._register_field_row("prompt", "Prompt Template", self.prompt_edit))
        inspector_layout.addWidget(self._register_field_row("graph", "Graph", self.graph_combo))
        inspector_layout.addWidget(self._register_field_row("tool", "Tool", self.tool_combo))
        inspector_layout.addWidget(self._register_field_row("args", "Tool Args", self.args_edit))
        inspector_layout.addWidget(self._register_field_row("expression", "Branch Expression", self.expression_edit))
        inspector_layout.addStretch(1)
        splitter.addWidget(inspector_panel)
        splitter.setSizes([980, 400])
        root.addWidget(splitter, 1)

        bottom = QHBoxLayout()
        bottom.setSpacing(10)
        bottom.addStretch(1)
        self.cancel_btn = QPushButton("Cancel")
        self.save_btn = QPushButton("Save Workflow")
        self.save_btn.setObjectName("primaryButton")
        bottom.addWidget(self.cancel_btn)
        bottom.addWidget(self.save_btn)
        root.addLayout(bottom)

        self.cancel_btn.clicked.connect(self.reject)
        self.save_btn.clicked.connect(self._on_save)
        self.add_branch_btn.clicked.connect(self._add_branch_node)
        self.delete_node_btn.clicked.connect(self._delete_selected_nodes)
        self.fit_view_btn.clicked.connect(self._fit_view)
        self.node_name_edit.textChanged.connect(self._apply_inspector_changes)
        self.assistant_combo.currentIndexChanged.connect(self._apply_inspector_changes)
        self.prompt_edit.textChanged.connect(self._apply_inspector_changes)
        self.graph_combo.currentIndexChanged.connect(self._on_graph_changed)
        self.tool_combo.currentIndexChanged.connect(self._apply_inspector_changes)
        self.args_edit.textChanged.connect(self._apply_inspector_changes)
        self.expression_edit.textChanged.connect(self._apply_inspector_changes)

        for assistant in self._assistants:
            label = str(
                assistant.get("_display_name")
                or assistant.get("name")
                or assistant.get("assistant_id")
                or "assistant"
            ).strip()
            assistant_id = str(assistant.get("assistant_id") or "").strip()
            if assistant_id:
                self.assistant_combo.addItem(label, assistant_id)

        for graph_id in sorted(self._tools_by_graph.keys()):
            self.graph_combo.addItem(graph_id, graph_id)

        self._populate_palette_tree()

        if NodeGraph is None:
            self.save_btn.setEnabled(False)
            for btn in (
                self.add_branch_btn,
                self.delete_node_btn,
                self.fit_view_btn,
            ):
                btn.setEnabled(False)
            missing = QLabel(
                "NodeGraphQt is not available in the current Python environment."
            )
            missing.setWordWrap(True)
            missing.setStyleSheet("color: #f7b4b4; padding: 18px;")
            self.canvas_layout.addWidget(missing)

    def _field_block(self, title: str, field: QWidget) -> QWidget:
        wrapper = QWidget()
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        label = QLabel(title)
        label.setObjectName("fieldLabel")
        layout.addWidget(label)
        layout.addWidget(field)
        return wrapper

    def _register_field_row(self, key: str, title: str, field: QWidget) -> QWidget:
        wrapper = QWidget()
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        label = QLabel(title)
        label.setObjectName("fieldLabel")
        label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        layout.addWidget(label)
        layout.addWidget(field)
        self._field_rows[key] = (label, wrapper)
        return wrapper

    def _populate_palette_tree(self) -> None:
        self.palette_tree.clear()

        assistant_root = QTreeWidgetItem(["Agents"])
        assistant_root.setFlags(Qt.ItemIsEnabled)
        self.palette_tree.addTopLevelItem(assistant_root)

        for assistant in self._assistants:
            assistant_id = str(assistant.get("assistant_id") or "").strip()
            if not assistant_id:
                continue
            graph_id = str(assistant.get("graph_id") or assistant_id).strip()
            label = str(
                assistant.get("_display_name")
                or assistant.get("name")
                or assistant_id
            ).strip()
            item = QTreeWidgetItem([label])
            item.setToolTip(0, str(assistant.get("description") or assistant_id))
            item.setData(
                0,
                _ROLE_NODE_PAYLOAD,
                {
                    "kind": _NODE_TYPE_ASSISTANT,
                    "assistant_id": assistant_id,
                    "graph_id": graph_id,
                    "name": str(assistant.get("name") or label or assistant_id).strip(),
                    "label": label,
                },
            )
            assistant_root.addChild(item)

            tools = self._tools_by_graph.get(graph_id, [])
            for tool in tools:
                tool_name = str(tool.get("name") or "").strip()
                if not tool_name:
                    continue
                child = QTreeWidgetItem([tool_name])
                child.setToolTip(0, str(tool.get("description") or tool_name))
                child.setData(
                    0,
                    _ROLE_NODE_PAYLOAD,
                    {
                        "kind": _NODE_TYPE_TOOL,
                        "assistant_id": assistant_id,
                        "graph_id": graph_id,
                        "tool_name": tool_name,
                        "name": tool_name,
                        "label": tool_name,
                    },
                )
                item.addChild(child)

        branch_root = QTreeWidgetItem(["Logic"])
        branch_root.setFlags(Qt.ItemIsEnabled)
        branch_item = QTreeWidgetItem(["Branch"])
        branch_item.setToolTip(0, "Condition node with true / false outputs.")
        branch_item.setData(
            0,
            _ROLE_NODE_PAYLOAD,
            {
                "kind": _NODE_TYPE_BRANCH,
                "name": "Branch",
                "label": "Branch",
            },
        )
        branch_root.addChild(branch_item)
        self.palette_tree.addTopLevelItem(branch_root)

        self.palette_tree.expandItem(assistant_root)
        self.palette_tree.expandItem(branch_root)

    def _init_graph(self) -> None:
        if NodeGraph is None:
            return
        self._graph = NodeGraph()
        self._register_node_types()
        selection_signal = getattr(self._graph, "node_selection_changed", None)
        if selection_signal is not None:
            selection_signal.connect(self._on_node_selection_changed)
        graph_widget = self._graph_widget()
        if graph_widget is not None:
            self._install_canvas_drop_support(graph_widget)
            self.canvas_layout.addWidget(graph_widget)

    def _graph_widget(self):
        if self._graph is None:
            return None
        widget = getattr(self._graph, "widget", None)
        if callable(widget):
            try:
                return widget()
            except TypeError:
                pass
        return widget

    def _register_node_types(self) -> None:
        for node_cls, alias in (
            (WorkflowStartNode, "workflow.start"),
            (WorkflowEndNode, "workflow.end"),
            (WorkflowAssistantNode, "workflow.assistant"),
            (WorkflowToolNode, "workflow.tool"),
            (WorkflowBranchNode, "workflow.branch"),
        ):
            try:
                self._graph.register_node(node_cls, alias=alias)
            except TypeError:
                self._graph.register_node(node_cls)

    def _install_canvas_drop_support(self, graph_widget: QWidget) -> None:
        self._canvas_drop_filter = _CanvasDropFilter(self)
        for target in self._graph_drop_targets(graph_widget):
            target.setAcceptDrops(True)
            target.installEventFilter(self._canvas_drop_filter)

    def _graph_drop_targets(self, graph_widget: QWidget) -> list[QWidget]:
        targets: list[QWidget] = []
        if graph_widget is None:
            return targets
        seen: set[int] = set()
        viewer = getattr(self._graph, "viewer", None)
        if callable(viewer):
            try:
                current = viewer()
                if isinstance(current, QWidget):
                    targets.append(current)
            except Exception:
                pass
        for current in [graph_widget, *graph_widget.findChildren(QWidget)]:
            if current is None or id(current) in seen:
                continue
            seen.add(id(current))
            targets.append(current)
        return targets

    def _load_workflow(self) -> None:
        self.name_edit.setText(str(self._workflow.get("name") or ""))
        self.description_edit.setPlainText(str(self._workflow.get("description") or ""))
        if self._graph is None:
            return
        definition = dict(self._workflow.get("definition") or {})
        session = definition.get("node_graph_session")
        if isinstance(session, dict) and session:
            try:
                self._graph.deserialize_session(session)
                self._fit_view()
                return
            except Exception:
                pass
        if self._load_definition_fallback(definition):
            self._fit_view()
            return
        start = self._create_node("workflow.start", (40, 80), "Start")
        end = self._create_node("workflow.end", (440, 80), "End")
        if start is not None and end is not None:
            self._connect_ports(start, "next", end, "in")
        self._fit_view()

    def _load_definition_fallback(self, definition: dict[str, Any]) -> bool:
        nodes = list(definition.get("nodes") or [])
        if not nodes:
            return False

        node_map: dict[str, Any] = {}
        placed = 0
        for index, item in enumerate(nodes):
            node_id = str(item.get("id") or "").strip()
            node_type = str(item.get("type") or "").strip().lower()
            config = dict(item.get("config") or {})
            name = str(item.get("name") or node_type.title() or "Node").strip()
            pos = self._definition_node_pos(definition, node_id, index)

            node = None
            if node_type == _NODE_TYPE_START:
                node = self._create_node("workflow.start", pos, name or "Start")
            elif node_type == _NODE_TYPE_END:
                node = self._create_node("workflow.end", pos, name or "End")
            elif node_type == _NODE_TYPE_ASSISTANT:
                node = self._add_assistant_node(
                    pos=pos,
                    assistant_id=str(config.get("assistant_id") or ""),
                    name=name or "Assistant",
                )
                if node is not None:
                    node.set_property(
                        "prompt_template",
                        str(config.get("prompt_template") or "{last_text}"),
                    )
            elif node_type == _NODE_TYPE_TOOL:
                node = self._add_tool_node(
                    pos=pos,
                    graph_id=str(config.get("graph_id") or ""),
                    tool_name=str(config.get("tool_name") or ""),
                    name=name or "Tool",
                )
                if node is not None:
                    node.set_property(
                        "args_json",
                        json.dumps(config.get("args") or {}, ensure_ascii=False),
                    )
            elif node_type == _NODE_TYPE_BRANCH:
                node = self._add_branch_node(pos=pos, name=name or "Branch")
                if node is not None:
                    node.set_property(
                        "expression",
                        str(config.get("expression") or "False"),
                    )

            if node is None or not node_id:
                continue
            node_map[node_id] = node
            placed += 1

        for edge in list(definition.get("edges") or []):
            source_node = node_map.get(str(edge.get("source") or ""))
            target_node = node_map.get(str(edge.get("target") or ""))
            if source_node is None or target_node is None:
                continue
            self._connect_ports(
                source_node,
                str(edge.get("source_port") or "out"),
                target_node,
                str(edge.get("target_port") or "in"),
            )

        return placed > 0

    @staticmethod
    def _definition_node_pos(
        definition: dict[str, Any],
        node_id: str,
        index: int,
    ) -> tuple[int, int]:
        session = definition.get("node_graph_session")
        if isinstance(session, dict):
            session_nodes = session.get("nodes")
            if isinstance(session_nodes, dict):
                session_node = session_nodes.get(node_id) or {}
                pos = session_node.get("pos")
                if (
                    isinstance(pos, (list, tuple))
                    and len(pos) >= 2
                ):
                    try:
                        return (int(float(pos[0])), int(float(pos[1])))
                    except Exception:
                        pass
        offset = index * 210
        row = index % 3
        return (40 + offset, 80 + row * 150)

    def _selected_nodes(self) -> list[Any]:
        if self._graph is None:
            return []
        selected = getattr(self._graph, "selected_nodes", None)
        if callable(selected):
            result = selected()
        else:
            result = selected or []
        if isinstance(result, dict):
            return list(result.values())
        return list(result or [])

    def _all_nodes(self) -> list[Any]:
        if self._graph is None:
            return []
        all_nodes = getattr(self._graph, "all_nodes", None)
        if callable(all_nodes):
            result = all_nodes()
        else:
            result = all_nodes or []
        if isinstance(result, dict):
            return list(result.values())
        return list(result or [])

    def _on_node_selection_changed(self, selected: list[Any], _deselected: list[Any]) -> None:
        self._current_node = selected[0] if selected else None
        self._refresh_inspector()

    def _refresh_inspector(self) -> None:
        self._loading_properties = True
        try:
            node = self._current_node
            enabled = node is not None
            for widget in (
                self.node_name_edit,
                self.assistant_combo,
                self.prompt_edit,
                self.graph_combo,
                self.tool_combo,
                self.args_edit,
                self.expression_edit,
            ):
                widget.setEnabled(enabled)
            if node is None:
                self.node_title.setText("No node selected")
                self.node_hint.setText("Select a node to edit its settings.")
                self.node_name_edit.setText("")
                self.prompt_edit.setPlainText("")
                self.args_edit.setPlainText("")
                self.expression_edit.setPlainText("")
                self._update_property_visibility("")
                return

            node_type = str(node.get_property("workflow_node_type") or "")
            self.node_title.setText(node.name())
            self.node_hint.setText(node_type.upper())
            self.node_name_edit.setText(node.name())
            self.prompt_edit.setPlainText(str(node.get_property("prompt_template") or ""))
            self.args_edit.setPlainText(str(node.get_property("args_json") or "{}"))
            self.expression_edit.setPlainText(str(node.get_property("expression") or ""))
            self._set_combo_by_data(
                self.assistant_combo,
                str(node.get_property("assistant_id") or ""),
            )
            self._set_combo_by_data(
                self.graph_combo,
                str(node.get_property("graph_id") or ""),
            )
            self._reload_tool_combo(str(node.get_property("graph_id") or ""))
            self._set_combo_by_data(
                self.tool_combo,
                str(node.get_property("tool_name") or ""),
            )
            self._update_property_visibility(node_type)
        finally:
            self._loading_properties = False

    def _update_property_visibility(self, node_type: str) -> None:
        visible_map = {
            "node_name": bool(node_type),
            "assistant": node_type == _NODE_TYPE_ASSISTANT,
            "prompt": node_type == _NODE_TYPE_ASSISTANT,
            "graph": node_type == _NODE_TYPE_TOOL,
            "tool": node_type == _NODE_TYPE_TOOL,
            "args": node_type == _NODE_TYPE_TOOL,
            "expression": node_type == _NODE_TYPE_BRANCH,
        }
        for key, (_, widget) in self._field_rows.items():
            widget.setVisible(bool(visible_map.get(key)))

    def _on_graph_changed(self) -> None:
        if self._loading_properties:
            return
        self._reload_tool_combo(self.graph_combo.currentData() or "")
        self._apply_inspector_changes()

    def _reload_tool_combo(self, graph_id: str) -> None:
        current = self.tool_combo.currentData()
        self.tool_combo.blockSignals(True)
        self.tool_combo.clear()
        for tool in self._tools_by_graph.get(str(graph_id or ""), []):
            name = str(tool.get("name") or "").strip()
            if name:
                self.tool_combo.addItem(name, name)
        self.tool_combo.blockSignals(False)
        if current:
            self._set_combo_by_data(self.tool_combo, current)

    @staticmethod
    def _set_combo_by_data(combo: QComboBox, value: str) -> None:
        for index in range(combo.count()):
            if str(combo.itemData(index) or "") == str(value or ""):
                combo.setCurrentIndex(index)
                return

    def _apply_inspector_changes(self) -> None:
        if self._loading_properties or self._current_node is None:
            return
        node = self._current_node
        current_name = self.node_name_edit.text().strip()
        if current_name:
            node.set_name(current_name)
        node_type = str(node.get_property("workflow_node_type") or "")
        if node_type == _NODE_TYPE_ASSISTANT:
            node.set_property("assistant_id", str(self.assistant_combo.currentData() or ""))
            node.set_property("prompt_template", self.prompt_edit.toPlainText())
        elif node_type == _NODE_TYPE_TOOL:
            node.set_property("graph_id", str(self.graph_combo.currentData() or ""))
            node.set_property("tool_name", str(self.tool_combo.currentData() or ""))
            node.set_property("args_json", self.args_edit.toPlainText().strip() or "{}")
        elif node_type == _NODE_TYPE_BRANCH:
            node.set_property("expression", self.expression_edit.toPlainText().strip() or "False")
        self.node_title.setText(node.name())

    def _create_node(self, alias: str, pos: tuple[int, int], name: str | None = None):
        if self._graph is None:
            return None
        try:
            return self._graph.create_node(alias, name=name, pos=pos)
        except TypeError:
            node = self._graph.create_node(alias, name=name)
            set_pos = getattr(node, "set_pos", None)
            if callable(set_pos):
                try:
                    set_pos(*pos)
                except Exception:
                    pass
            return node

    def _accepts_workflow_drop(self, mime: QMimeData | None) -> bool:
        return bool(mime and mime.hasFormat(_WORKFLOW_NODE_MIME) and self._graph is not None)

    def _handle_workflow_drop(self, target: QObject, event) -> bool:
        mime = getattr(event, "mimeData", lambda: None)()
        if not self._accepts_workflow_drop(mime):
            return False
        try:
            payload = json.loads(bytes(mime.data(_WORKFLOW_NODE_MIME)).decode("utf-8"))
        except Exception:
            return False
        scene_pos = self._scene_pos_from_drop_target(target, event)
        self._create_node_from_payload(payload, scene_pos)
        event.acceptProposedAction()
        return True

    def _scene_pos_from_drop_target(self, target: QObject, event) -> tuple[int, int]:
        position = getattr(event, "pos", None)
        if callable(position):
            pos = position()
        else:
            pos = None

        viewer = getattr(self._graph, "viewer", None)
        viewer_widget = None
        if callable(viewer):
            try:
                viewer_widget = viewer()
            except Exception:
                viewer_widget = None

        if isinstance(target, QWidget) and pos is not None:
            local_pos = pos
            if viewer_widget is not None and target is not viewer_widget:
                try:
                    global_pos = target.mapToGlobal(pos)
                    local_pos = viewer_widget.mapFromGlobal(global_pos)
                except Exception:
                    local_pos = pos
            if viewer_widget is not None:
                map_to_scene = getattr(viewer_widget, "mapToScene", None)
                if callable(map_to_scene):
                    try:
                        scene_point = map_to_scene(local_pos)
                        return (int(scene_point.x()), int(scene_point.y()))
                    except Exception:
                        pass
            if viewer_widget is not None and hasattr(viewer_widget, "width"):
                return (int(local_pos.x()), int(local_pos.y()))
        return self._cursor_pos()

    def _create_node_from_payload(self, payload: dict[str, Any], pos: tuple[int, int]):
        kind = str(payload.get("kind") or "").strip().lower()
        if kind == _NODE_TYPE_ASSISTANT:
            return self._add_assistant_node(
                pos=pos,
                assistant_id=str(payload.get("assistant_id") or ""),
                name=str(payload.get("name") or payload.get("label") or "Assistant"),
            )
        if kind == _NODE_TYPE_TOOL:
            return self._add_tool_node(
                pos=pos,
                graph_id=str(payload.get("graph_id") or ""),
                tool_name=str(payload.get("tool_name") or ""),
                name=str(payload.get("name") or payload.get("tool_name") or "Tool"),
            )
        if kind == _NODE_TYPE_BRANCH:
            return self._add_branch_node(pos=pos, name=str(payload.get("name") or "Branch"))
        return None

    def _cursor_pos(self) -> tuple[int, int]:
        if self._graph is None:
            return (80, 80)
        cursor_pos = getattr(self._graph, "cursor_pos", None)
        if callable(cursor_pos):
            try:
                x, y = cursor_pos()
                return (int(x), int(y))
            except Exception:
                pass
        offset = len(self._all_nodes()) * 40
        return (120 + offset, 100 + offset // 2)

    def _node_id(self, node: Any) -> str:
        raw = getattr(node, "id", "")
        if callable(raw):
            raw = raw()
        return str(raw or "")

    def _output_ports(self, node: Any) -> list[Any]:
        ports = getattr(node, "output_ports", None)
        if callable(ports):
            result = ports()
        else:
            result = ports or []
        return list(result or [])

    def _input_ports(self, node: Any) -> list[Any]:
        ports = getattr(node, "input_ports", None)
        if callable(ports):
            result = ports()
        else:
            result = ports or []
        return list(result or [])

    def _find_port(self, node: Any, port_name: str, *, output: bool) -> Any:
        getter_name = "get_output" if output else "get_input"
        getter = getattr(node, getter_name, None)
        if callable(getter):
            try:
                return getter(port_name)
            except Exception:
                pass
        ports = self._output_ports(node) if output else self._input_ports(node)
        for port in ports:
            name_attr = getattr(port, "name", None)
            current_name = name_attr() if callable(name_attr) else name_attr
            if str(current_name or "") == port_name:
                return port
        return None

    def _connect_ports(
        self,
        source_node: Any,
        source_port_name: str,
        target_node: Any,
        target_port_name: str,
    ) -> None:
        source_port = self._find_port(source_node, source_port_name, output=True)
        target_port = self._find_port(target_node, target_port_name, output=False)
        if source_port is None or target_port is None:
            return
        try:
            source_port.connect_to(target_port)
        except Exception:
            pass

    def _add_assistant_node(
        self,
        *,
        pos: tuple[int, int] | None = None,
        assistant_id: str = "",
        name: str = "Assistant",
    ):
        target_pos = pos or self._cursor_pos()
        node = self._create_node("workflow.assistant", target_pos, name or "Assistant")
        if node is None:
            return None
        resolved_id = assistant_id
        if not resolved_id and self.assistant_combo.count():
            resolved_id = str(self.assistant_combo.itemData(0) or "")
        node.set_property("assistant_id", resolved_id)
        node.set_property("prompt_template", "{last_text}")
        return node

    def _add_tool_node(
        self,
        *,
        pos: tuple[int, int] | None = None,
        graph_id: str = "",
        tool_name: str = "",
        name: str = "Tool",
    ):
        target_pos = pos or self._cursor_pos()
        node = self._create_node("workflow.tool", target_pos, name or "Tool")
        if node is None:
            return None
        resolved_graph_id = graph_id
        if not resolved_graph_id and self.graph_combo.count():
            resolved_graph_id = str(self.graph_combo.itemData(0) or "")
        node.set_property("graph_id", resolved_graph_id)
        tools = self._tools_by_graph.get(resolved_graph_id, [])
        resolved_tool_name = tool_name
        if not resolved_tool_name and tools:
            resolved_tool_name = str(tools[0].get("name") or "")
        node.set_property("tool_name", resolved_tool_name)
        node.set_property("args_json", "{}")
        return node

    def _add_branch_node(
        self,
        *,
        pos: tuple[int, int] | None = None,
        name: str = "Branch",
    ):
        target_pos = pos or self._cursor_pos()
        node = self._create_node("workflow.branch", target_pos, name or "Branch")
        if node is not None:
            node.set_property("expression", "False")
        return node

    def _delete_selected_nodes(self) -> None:
        if self._graph is None:
            return
        nodes = [
            node
            for node in self._selected_nodes()
            if str(node.get_property("workflow_node_type") or "")
            not in {_NODE_TYPE_START, _NODE_TYPE_END}
        ]
        delete_nodes = getattr(self._graph, "delete_nodes", None)
        if callable(delete_nodes):
            delete_nodes(nodes)

    def _fit_view(self) -> None:
        if self._graph is None:
            return
        fit_to_selection = getattr(self._graph, "fit_to_selection", None)
        if callable(fit_to_selection):
            try:
                fit_to_selection()
                return
            except Exception:
                pass
        fit_to_view = getattr(self._graph, "fit_to_view", None)
        if callable(fit_to_view):
            fit_to_view()

    def _serialize_definition(self) -> dict[str, Any]:
        if self._graph is None:
            return {}
        nodes_payload: list[dict[str, Any]] = []
        for node in self._all_nodes():
            node_type = str(node.get_property("workflow_node_type") or "")
            config: dict[str, Any] = {}
            if node_type == _NODE_TYPE_ASSISTANT:
                config = {
                    "assistant_id": str(node.get_property("assistant_id") or ""),
                    "prompt_template": str(node.get_property("prompt_template") or "{last_text}"),
                }
            elif node_type == _NODE_TYPE_TOOL:
                config = {
                    "graph_id": str(node.get_property("graph_id") or ""),
                    "tool_name": str(node.get_property("tool_name") or ""),
                    "args": self._parse_json(str(node.get_property("args_json") or "{}")),
                }
            elif node_type == _NODE_TYPE_BRANCH:
                config = {
                    "expression": str(node.get_property("expression") or "False"),
                }
            nodes_payload.append(
                {
                    "id": self._node_id(node),
                    "type": node_type,
                    "name": node.name(),
                    "config": config,
                }
            )

        edges_payload: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str, str]] = set()
        for node in self._all_nodes():
            for port in self._output_ports(node):
                connected_ports = getattr(port, "connected_ports", None)
                if callable(connected_ports):
                    targets = list(connected_ports() or [])
                else:
                    targets = list(connected_ports or [])
                port_name = getattr(port, "name", None)
                source_port_name = port_name() if callable(port_name) else port_name
                for connected_port in targets:
                    target_node_fn = getattr(connected_port, "node", None)
                    target_node = target_node_fn() if callable(target_node_fn) else None
                    if target_node is None:
                        continue
                    target_name_attr = getattr(connected_port, "name", None)
                    target_port_name = (
                        target_name_attr() if callable(target_name_attr) else target_name_attr
                    )
                    edge = (
                        self._node_id(node),
                        self._node_id(target_node),
                        str(source_port_name or ""),
                        str(target_port_name or ""),
                    )
                    if edge in seen:
                        continue
                    seen.add(edge)
                    edges_payload.append(
                        {
                            "source": edge[0],
                            "target": edge[1],
                            "source_port": edge[2],
                            "target_port": edge[3],
                        }
                    )

        serialize_session = getattr(self._graph, "serialize_session", None)
        if callable(serialize_session):
            try:
                session = serialize_session()
            except Exception:
                session = {}
        else:
            session = {}

        return {
            "version": 1,
            "node_graph_session": session if isinstance(session, dict) else {},
            "nodes": nodes_payload,
            "edges": edges_payload,
        }

    @staticmethod
    def _parse_json(text: str) -> Any:
        raw = text.strip()
        if not raw:
            return {}
        return json.loads(raw)

    def _on_save(self) -> None:
        try:
            self.workflow_payload()
        except Exception as exc:
            QMessageBox.warning(self, "Workflow", str(exc))
            return
        self.accept()
