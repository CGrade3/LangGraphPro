"""LLM Config editor window.

Reads / writes  ../src/config/LLMConfig.json relative to the qt_client folder.
Allows selecting the active provider and editing per-provider settings.
Provides a button to kill + relaunch `langgraph dev` so changes take effect.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

# Path to LLMConfig.json  (qt_client/ → ../src/config/LLMConfig.json)
_CONFIG_PATH = Path(__file__).parent.parent.parent / \
    "src" / "config" / "LLMConfig.json"


def _load_config() -> dict:
    with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_config(cfg: dict) -> None:
    with open(_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


class ProviderTab(QWidget):
    """One tab per provider — edits model / api_key / temperature / max_tokens / base_url."""

    def __init__(
            self,
            provider_name: str,
            settings: dict,
            parent: QWidget | None = None):
        super().__init__(parent)
        self.provider_name = provider_name
        self._build_ui(settings)

    def _build_ui(self, settings: dict) -> None:
        layout = QFormLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(16, 16, 16, 16)

        self.model_edit = QLineEdit(settings.get("model", ""))
        self.model_edit.setPlaceholderText("e.g. gpt-4o")
        layout.addRow("Model:", self.model_edit)

        self.api_key_edit = QLineEdit(settings.get("api_key", ""))
        self.api_key_edit.setPlaceholderText("API key or ${ENV_VAR}")
        self.api_key_edit.setEchoMode(QLineEdit.Password)
        # show / hide toggle
        self.show_key_btn = QPushButton("Show")
        self.show_key_btn.setFixedWidth(54)
        self.show_key_btn.setCheckable(True)
        self.show_key_btn.toggled.connect(self._toggle_key_visibility)
        key_row = QHBoxLayout()
        key_row.addWidget(self.api_key_edit)
        key_row.addWidget(self.show_key_btn)
        layout.addRow("API Key:", key_row)

        self.base_url_edit = QLineEdit(settings.get("base_url") or "")
        self.base_url_edit.setPlaceholderText("Optional base URL override")
        layout.addRow("Base URL:", self.base_url_edit)

        self.temperature_spin = QDoubleSpinBox()
        self.temperature_spin.setRange(0.0, 2.0)
        self.temperature_spin.setSingleStep(0.05)
        self.temperature_spin.setDecimals(2)
        self.temperature_spin.setValue(float(settings.get("temperature", 0.7)))
        layout.addRow("Temperature:", self.temperature_spin)

        self.max_tokens_spin = QSpinBox()
        self.max_tokens_spin.setRange(1, 128000)
        self.max_tokens_spin.setSingleStep(256)
        self.max_tokens_spin.setValue(int(settings.get("max_tokens", 2048)))
        layout.addRow("Max Tokens:", self.max_tokens_spin)

    def _toggle_key_visibility(self, checked: bool) -> None:
        if checked:
            self.api_key_edit.setEchoMode(QLineEdit.Normal)
            self.show_key_btn.setText("Hide")
        else:
            self.api_key_edit.setEchoMode(QLineEdit.Password)
            self.show_key_btn.setText("Show")

    def get_settings(self) -> dict:
        base_url = self.base_url_edit.text().strip() or None
        return {
            "model": self.model_edit.text().strip(),
            "api_key": self.api_key_edit.text().strip(),
            "temperature": round(self.temperature_spin.value(), 2),
            "max_tokens": self.max_tokens_spin.value(),
            "base_url": base_url,
        }


class ConfigWindow(QDialog):
    """LLM configuration editor."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._provider_tabs: dict[str, ProviderTab] = {}
        self._build_ui()

    # ──────────────────────────────────────────
    # UI construction
    # ──────────────────────────────────────────

    def _build_ui(self) -> None:
        self.setWindowTitle("LLM Config Editor")
        self.resize(520, 380)
        self.setWindowFlags(
            self.windowFlags() & ~Qt.WindowContextHelpButtonHint)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        # Active provider row
        active_group = QGroupBox("Active Provider")
        active_layout = QHBoxLayout(active_group)
        self.active_combo = QComboBox()
        self.active_combo.setMinimumWidth(140)
        active_layout.addWidget(QLabel("Active:"))
        active_layout.addWidget(self.active_combo)
        active_layout.addStretch()
        root.addWidget(active_group)

        # Per-provider tabs
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        # Load data
        self._load_into_ui()

        # Bottom buttons
        btn_row = QHBoxLayout()

        self.restart_btn = QPushButton("💾 Save & Restart Server")
        self.restart_btn.setToolTip(
            "Save config then restart `langgraph dev` so the new settings take effect."
        )
        self.restart_btn.clicked.connect(self._on_save_and_restart)
        btn_row.addWidget(self.restart_btn)

        btn_row.addStretch()

        std_buttons = QDialogButtonBox(
            QDialogButtonBox.Save | QDialogButtonBox.Cancel
        )
        std_buttons.accepted.connect(self._on_save)
        std_buttons.rejected.connect(self.reject)
        btn_row.addWidget(std_buttons)

        root.addLayout(btn_row)

    def _load_into_ui(self) -> None:
        try:
            cfg = _load_config()
        except Exception as exc:
            QMessageBox.warning(
                self, "Load Error", f"Cannot load config:\n{exc}")
            return

        providers: dict = cfg.get("providers", {})
        active: str = cfg.get("active", "")

        # Populate active combo
        self.active_combo.clear()
        for pname in providers:
            self.active_combo.addItem(pname)
        idx = self.active_combo.findText(active)
        if idx >= 0:
            self.active_combo.setCurrentIndex(idx)

        # Build tabs
        self.tabs.clear()
        self._provider_tabs.clear()
        for pname, psettings in providers.items():
            tab = ProviderTab(pname, psettings)
            self._provider_tabs[pname] = tab
            self.tabs.addTab(tab, pname.capitalize())

    # ──────────────────────────────────────────
    # Slots
    # ──────────────────────────────────────────

    def _collect_config(self) -> dict:
        """Read all widgets back into a config dict."""
        providers = {}
        for pname, tab in self._provider_tabs.items():
            providers[pname] = tab.get_settings()
        return {
            "active": self.active_combo.currentText(),
            "providers": providers,
        }

    def _on_save(self) -> None:
        cfg = self._collect_config()
        try:
            _save_config(cfg)
            QMessageBox.information(
                self,
                "Saved",
                "LLMConfig.json saved.\n\n"
                "Restart the LangGraph server for changes to take effect.",
            )
            self.accept()
        except Exception as exc:
            QMessageBox.critical(
                self, "Save Error", f"Could not save config:\n{exc}")

    def _on_save_and_restart(self) -> None:
        cfg = self._collect_config()
        try:
            _save_config(cfg)
        except Exception as exc:
            QMessageBox.critical(
                self, "Save Error", f"Could not save config:\n{exc}")
            return

        # Try to find and kill existing langgraph dev process, then restart
        try:
            project_root = _CONFIG_PATH.parent.parent.parent
            self._restart_langgraph(project_root)
            QMessageBox.information(
                self,
                "Restarted",
                "Config saved and `langgraph dev` restarted.\n"
                "Wait a few seconds for the server to be ready.",
            )
            self.accept()
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Restart Failed",
                f"Config was saved but could not restart server:\n{exc}\n\n"
                "Please restart it manually.",
            )

    @staticmethod
    def _restart_langgraph(project_root: Path) -> None:
        """Kill any running `langgraph dev` and start a new one."""
        # Kill existing (best-effort, cross-platform)
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/IM", "langgraph.exe"],
                capture_output=True,
            )
            # Also try killing via port 2024
            subprocess.run(
                "for /f \"tokens=5\" %a in ('netstat -aon ^| findstr :2024') do taskkill /F /PID %a",
                shell=True,
                capture_output=True,
            )
        else:
            subprocess.run(["pkill", "-f", "langgraph dev"],
                           capture_output=True)

        # Start new instance detached
        env = os.environ.copy()
        kwargs: dict = {
            "cwd": str(project_root),
            "env": env,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True

        subprocess.Popen(["langgraph", "dev"], **kwargs)
