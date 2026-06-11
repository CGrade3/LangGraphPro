from __future__ import annotations

import os

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ui.viewers.registry import ViewerRegistry


class ViewerHost(QWidget):
    closed = pyqtSignal()

    def __init__(self, registry: ViewerRegistry, parent: QWidget | None = None):
        super().__init__(parent)
        self._registry = registry
        self._current_widget: QWidget | None = None

        self.setMinimumWidth(360)
        self.setStyleSheet(
            "QWidget { background:#0b0f18; color:#c8d0e0; }"
            "QLabel { background:transparent; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QWidget()
        header.setFixedHeight(42)
        header.setStyleSheet(
            "background:#08111c; border-left:1px solid #1a2634;"
            " border-bottom:1px solid #1a2634;"
        )
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(12, 0, 8, 0)
        header_layout.setSpacing(8)

        self._title_label = QLabel("Viewer")
        self._title_label.setFont(QFont("Segoe UI", 11, QFont.Bold))
        self._title_label.setStyleSheet("color:#a8c0d8;")
        self._title_label.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Preferred,
        )
        header_layout.addWidget(self._title_label)

        self._close_btn = QPushButton("Close")
        self._close_btn.setFixedHeight(28)
        self._close_btn.setStyleSheet(
            "QPushButton { background:#121a26; color:#9fb0c4;"
            " border:1px solid #26364a; border-radius:6px; padding:0 10px; }"
            "QPushButton:hover { background:#1a2636; color:#d8e8f8; }"
        )
        self._close_btn.clicked.connect(self.close_viewer)
        header_layout.addWidget(self._close_btn)
        root.addWidget(header)

        self._body = QWidget()
        self._body.setStyleSheet(
            "background:#0b0f18; border-left:1px solid #1a2634;"
        )
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(0, 0, 0, 0)
        self._body_layout.setSpacing(0)
        root.addWidget(self._body, 1)

    def has_viewer_for(self, file_message: dict) -> bool:
        return self._registry.has_viewer(str(file_message.get("file_type") or ""))

    def open_file_message(self, file_message: dict) -> bool:
        if not self.has_viewer_for(file_message):
            return False

        viewer = self._registry.create(file_message, parent=self._body)
        self._replace_current(viewer)

        file_type = str(file_message.get("file_type") or "").upper()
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

        primary_name = file_names[0] if file_names else file_name
        base_name = os.path.basename(primary_name) or primary_name
        if len(file_names) > 1:
            base_name = f"{base_name} (+{len(file_names) - 1})"
        self._title_label.setText(f"{file_type}  {base_name}".strip())
        self._title_label.setToolTip(
            "\n".join(file_names) if file_names else file_name
        )
        self.show()
        return True

    def close_viewer(self) -> None:
        self._clear_current()
        self.hide()
        self.closed.emit()

    def _replace_current(self, widget: QWidget) -> None:
        self._clear_current()
        self._current_widget = widget
        self._body_layout.addWidget(widget)

    def _clear_current(self) -> None:
        if self._current_widget is None:
            return
        dispose = getattr(self._current_widget, "dispose", None)
        if callable(dispose):
            try:
                dispose()
            except Exception:
                pass
        self._body_layout.removeWidget(self._current_widget)
        self._current_widget.setParent(None)
        self._current_widget.deleteLater()
        self._current_widget = None
