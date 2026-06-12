from __future__ import annotations

import json

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


class ToolApprovalPanel(QFrame):
    """Inline editable tool-argument approval panel."""

    approved = pyqtSignal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pending_tool: dict = {}
        self._controls: list[dict] = []
        self.setObjectName("toolApprovalPanel")
        self._build_ui()

    def _build_ui(self) -> None:
        self.setFrameShape(QFrame.NoFrame)
        self.setStyleSheet(
            "QFrame#toolApprovalPanel {"
            "  background:#0e1522; border-top:1px solid #22304a; border-bottom:1px solid #22304a;"
            "}"
            "QLabel { color:#dbe6f7; border:none; background:transparent; }"
            "QLineEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox {"
            "  background:#162133; color:#edf4ff; border:1px solid #365074;"
            "  border-radius:10px; padding:6px 10px;"
            "}"
            "QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {"
            "  border:1px solid #78a9e6;"
            "}"
            "QLineEdit[readOnly=\"true\"] { color:#a4b8d6; background:#141d2d; }"
            "QFrame#toolApprovalSurface {"
            "  background:#121c2d; border:1px solid #314968; border-radius:16px;"
            "}"
            "QFrame#toolCallCard {"
            "  background:#121c2d; border:1px solid #314968; border-radius:14px;"
            "}"
            "QWidget#toolScrollContainer, QWidget#toolScrollViewport {"
            "  background:transparent; border:none;"
            "}"
            "QWidget#toolRowsWrap, QWidget#toolParamRow {"
            "  background:transparent; border:none;"
            "}"
            "QPushButton {"
            "  background:#2b5f99; color:#f3f8ff; border:1px solid #4a84c6; border-radius:10px; padding:6px 14px;"
            "}"
            "QPushButton:hover { background:#3573b8; border:1px solid #6aa1df; }"
            "QPushButton:pressed { background:#234f82; }"
            "QCheckBox { color:#dce9ff; spacing:8px; padding-left:2px; border:none; background:transparent; }"
            "QCheckBox::indicator { width:16px; height:16px; }"
            "QToolTip { background:#182438; color:#eef4ff; border:1px solid #42638b; padding:6px 8px; }"
        )

        root = QHBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(0)

        self._surface = QFrame(self)
        self._surface.setObjectName("toolApprovalSurface")
        surface_layout = QVBoxLayout(self._surface)
        surface_layout.setContentsMargins(18, 16, 18, 16)
        surface_layout.setSpacing(12)

        root.addWidget(self._surface, 0, Qt.AlignTop | Qt.AlignLeft)
        root.addStretch(1)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(10)

        title_box = QVBoxLayout()
        title_box.setContentsMargins(0, 0, 0, 0)
        title_box.setSpacing(1)

        title = QLabel("Tool parameters need confirmation")
        title.setStyleSheet("color:#f5f8ff; font-size:15px; font-weight:700;")
        title_box.addWidget(title)

        self._subtitle_label = QLabel("")
        self._subtitle_label.setStyleSheet("color:#9fb6d7; font-size:12px;")
        self._subtitle_label.hide()
        title_box.addWidget(self._subtitle_label)

        header.addLayout(title_box, 1)
        surface_layout.addLayout(header)

        scroll = QScrollArea(self)
        scroll.setObjectName("toolScrollArea")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setStyleSheet(
            "QScrollArea { background:transparent; border:none; }"
            "QScrollArea > QWidget#qt_scrollarea_viewport { background:transparent; border:none; }"
        )
        scroll.viewport().setObjectName("toolScrollViewport")
        scroll.viewport().setAutoFillBackground(False)

        self._container = QWidget()
        self._container.setObjectName("toolScrollContainer")
        self._body = QVBoxLayout(self._container)
        self._body.setContentsMargins(0, 0, 0, 0)
        self._body.setSpacing(10)
        self._body.addStretch(1)

        scroll.setWidget(self._container)
        surface_layout.addWidget(scroll, 1)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 2, 0, 0)
        footer.setSpacing(8)
        footer.addStretch(1)

        self._confirm_btn = QPushButton("Confirm And Run")
        self._confirm_btn.setMinimumHeight(32)
        self._confirm_btn.setMinimumWidth(148)
        self._confirm_btn.clicked.connect(self._on_confirm_clicked)
        footer.addWidget(self._confirm_btn, 0, Qt.AlignRight | Qt.AlignBottom)
        surface_layout.addLayout(footer)

        self.hide()

    def set_pending_tool(self, pending_tool: dict) -> None:
        self._pending_tool = pending_tool or {}
        self._controls = []
        self._clear_body()

        graph_id = str(self._pending_tool.get("graph_id") or "").strip()
        tool_calls = list(self._pending_tool.get("tool_calls") or [])

        if graph_id:
            self._subtitle_label.setText(f"Graph: {graph_id}")
            self._subtitle_label.show()
        else:
            self._subtitle_label.hide()

        for tool_call in tool_calls:
            card = self._build_tool_card(tool_call)
            self._body.insertWidget(self._body.count() - 1, card)

        self.show()

    def clear_pending_tool(self) -> None:
        self._pending_tool = {}
        self._controls = []
        self._clear_body()
        self.hide()

    def approved_tool_calls(self) -> list[dict]:
        approved: dict[tuple[int, str], dict] = {}
        for control in self._controls:
            tool_call = control["tool_call"]
            param_name = control["param_name"]
            key = (int(tool_call.get("index") or 0), str(tool_call.get("id") or ""))
            record = approved.setdefault(
                key,
                {
                    "index": tool_call.get("index"),
                    "id": tool_call.get("id"),
                    "name": tool_call.get("name"),
                    "args": dict(tool_call.get("args") or {}),
                },
            )
            record["args"][param_name] = self._read_control_value(control)
        return list(approved.values())

    def _clear_body(self) -> None:
        while self._body.count() > 1:
            item = self._body.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _build_tool_card(self, tool_call: dict) -> QWidget:
        card = QFrame(self)
        card.setObjectName("toolCallCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(8)

        name = str(tool_call.get("name") or "tool").strip()
        title = QLabel(name)
        title.setFont(QFont("Segoe UI", 12, QFont.Bold))
        title.setStyleSheet("color:#9fd0ff;")
        title_row.addWidget(title)

        title_row.addStretch()
        layout.addLayout(title_row)

        rows_wrap = QWidget(card)
        rows_wrap.setObjectName("toolRowsWrap")
        rows_layout = QVBoxLayout(rows_wrap)
        rows_layout.setContentsMargins(0, 0, 0, 0)
        rows_layout.setSpacing(10)

        args = tool_call.get("args") or {}
        args = args if isinstance(args, dict) else {}
        parameter_map = {
            str(param.get("name") or ""): param
            for param in list(tool_call.get("parameters") or [])
            if isinstance(param, dict)
        }
        handled_names: set[str] = set()

        for param_name, param in parameter_map.items():
            handled_names.add(param_name)
            rows_layout.addWidget(
                self._build_param_row(
                    tool_call,
                    param_name,
                    param,
                    args.get(param_name),
                )
            )

        for extra_name, extra_value in args.items():
            if extra_name in handled_names:
                continue
            rows_layout.addWidget(
                self._build_param_row(
                    tool_call,
                    extra_name,
                    {},
                    extra_value,
                )
            )

        if rows_layout.count() == 0:
            no_args = QLabel("This tool call has no editable parameters.")
            no_args.setStyleSheet("color:#93a6c4; font-style:italic;")
            layout.addWidget(no_args)
        else:
            layout.addWidget(rows_wrap)

        return card

    def _build_param_row(
        self,
        tool_call: dict,
        param_name: str,
        param: dict,
        value,
    ) -> QWidget:
        row = QWidget(self)
        row.setObjectName("toolParamRow")
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        title = QLabel(param_name)
        title.setStyleSheet("color:#e4eefc; font-weight:600; font-size:13px;")
        title.setFixedWidth(180)
        title.setWordWrap(False)
        title.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        description = str(param.get("description") or "").strip()
        if description:
            title.setToolTip(description)
        layout.addWidget(title, 0)

        type_name = str(param.get("type") or "").strip()
        kind = self._infer_control_kind(param_name, type_name, value)
        widget = self._create_control_widget(kind, value)
        if kind == "bool":
            widget.setText("")
        layout.addWidget(widget, 1)

        self._controls.append(
            {
                "tool_call": tool_call,
                "param_name": param_name,
                "kind": kind,
                "widget": widget,
            }
        )
        return row

    def _create_control_widget(self, kind: str, value) -> QWidget:
        if kind == "bool":
            widget = QCheckBox(self)
            widget.setChecked(bool(value))
            return widget

        if kind == "int":
            widget = QSpinBox(self)
            widget.setRange(-2147483648, 2147483647)
            widget.setButtonSymbols(QSpinBox.PlusMinus)
            widget.setValue(0 if value in (None, "") else int(value))
            widget.setMinimumHeight(30)
            return widget

        if kind == "float":
            widget = QDoubleSpinBox(self)
            widget.setRange(-1e15, 1e15)
            widget.setDecimals(8)
            widget.setSingleStep(0.1)
            widget.setButtonSymbols(QDoubleSpinBox.PlusMinus)
            widget.setValue(0.0 if value in (None, "") else float(value))
            widget.setMinimumHeight(30)
            return widget

        if kind == "file":
            widget = QLineEdit(self)
            widget.setReadOnly(True)
            widget.setText("" if value is None else str(value))
            widget.setMinimumHeight(30)
            return widget

        if kind == "json":
            widget = QPlainTextEdit(self)
            widget.setMinimumHeight(56)
            widget.setMaximumHeight(104)
            widget.setMaximumBlockCount(2000)
            widget.setPlainText(self._to_json_text(value))
            return widget

        widget = QLineEdit(self)
        widget.setText("" if value is None else str(value))
        widget.setMinimumHeight(30)
        return widget

    @staticmethod
    def _infer_control_kind(param_name: str, type_name: str, value) -> str:
        type_hint = type_name.lower().replace(" ", "")
        name_hint = param_name.lower()

        if isinstance(value, bool) or "bool" in type_hint:
            return "bool"
        if ToolApprovalPanel._looks_like_file_field(name_hint, type_hint, value):
            return "file"
        if (
            isinstance(value, int)
            and not isinstance(value, bool)
        ) or (
            "int" in type_hint and "print" not in type_hint
        ):
            return "int"
        if isinstance(value, float) or any(token in type_hint for token in ("float", "double", "decimal")):
            return "float"
        if isinstance(value, (dict, list, tuple)):
            return "json"
        return "text"

    @staticmethod
    def _looks_like_file_field(name_hint: str, type_hint: str, value) -> bool:
        tokens = ("file", "path", "folder", "dir", "directory")
        if any(token in name_hint for token in tokens):
            return True
        if "path" in type_hint:
            return True
        return isinstance(value, str) and ("/" in value or "\\" in value)

    @staticmethod
    def _to_json_text(value) -> str:
        if isinstance(value, str):
            return value
        try:
            return json.dumps(value, ensure_ascii=False, indent=2)
        except Exception:
            return str(value)

    def _read_control_value(self, control: dict):
        kind = control["kind"]
        widget = control["widget"]
        param_name = str(control["param_name"])
        tool_name = str(control["tool_call"].get("name") or "tool")

        if kind == "bool":
            return bool(widget.isChecked())
        if kind == "int":
            return int(widget.value())
        if kind == "float":
            return float(widget.value())
        if kind in {"file", "text"}:
            return widget.text()
        if kind == "json":
            text = widget.toPlainText().strip()
            if not text:
                return ""
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                if "\n" not in text:
                    return text
                raise ValueError(
                    f"{tool_name}.{param_name} is not valid JSON. "
                    "Use JSON for objects/lists/numbers/bools/null, or a single-line plain string."
                )
        return None

    def _on_confirm_clicked(self) -> None:
        try:
            approved = self.approved_tool_calls()
        except (TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Invalid Parameter", str(exc))
            return
        self.approved.emit(approved)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        available = max(360, self.width() - 40)
        target = min(920, max(520, available // 2))
        self._surface.setFixedWidth(min(target, available))
