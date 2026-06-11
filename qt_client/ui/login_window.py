"""Login / Register window — dark navy theme."""

from __future__ import annotations

import base64

from PyQt5.QtCore import Qt, QSettings
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QCheckBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from api.user_api import login_user, register_user

# QSettings keys
_ORG = "LangGraphPro"
_APP = "LangGraphClient"
_K_REMEMBER = "login/remember"
_K_USERNAME = "login/username"
_K_PASSWORD = "login/password"


def _encode(s: str) -> str:
    """Trivial obfuscation so plain-text password isn't stored verbatim."""
    return base64.b64encode(s.encode()).decode()


def _decode(s: str) -> str:
    try:
        return base64.b64decode(s.encode()).decode()
    except Exception:
        return ""


class LoginWindow(QDialog):
    """
    Modal dialog shown at startup.
    Stores the authenticated user dict in self.current_user on success.
    Remembers username / password across sessions when "Remember me" is checked.
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.current_user: dict | None = None
        self._build_ui()
        self._load_credentials()

    # ──────────────────────────────────────────
    # UI
    # ──────────────────────────────────────────

    def _build_ui(self) -> None:
        self.setWindowTitle("LangGraph Client")
        self.setFixedSize(380, 330)
        self.setWindowFlags(
            self.windowFlags() & ~Qt.WindowContextHelpButtonHint
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(36, 28, 36, 28)
        root.setSpacing(14)

        # ── Title ──────────────────────────────────────────────────
        title = QLabel("LangGraph Client")
        title.setAlignment(Qt.AlignCenter)
        f = QFont("Segoe UI", 16, QFont.Bold)
        title.setFont(f)
        title.setStyleSheet("color: #8ab4e0; letter-spacing: 1px;")
        root.addWidget(title)

        sub = QLabel("Sign in to continue")
        sub.setAlignment(Qt.AlignCenter)
        sub.setStyleSheet(
            "color: #405070; font-size: 12px; margin-bottom: 6px;")
        root.addWidget(sub)

        # ── Form ───────────────────────────────────────────────────
        form = QFormLayout()
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)

        lbl_style = "color: #5a7090; font-size: 12px;"

        user_lbl = QLabel("Username")
        user_lbl.setStyleSheet(lbl_style)
        self.username_edit = QLineEdit()
        self.username_edit.setPlaceholderText("Enter your username")
        self.username_edit.setMinimumHeight(34)
        form.addRow(user_lbl, self.username_edit)

        pw_lbl = QLabel("Password")
        pw_lbl.setStyleSheet(lbl_style)
        self.password_edit = QLineEdit()
        self.password_edit.setPlaceholderText("Enter your password")
        self.password_edit.setEchoMode(QLineEdit.Password)
        self.password_edit.setMinimumHeight(34)
        form.addRow(pw_lbl, self.password_edit)

        root.addLayout(form)

        # ── Remember me ────────────────────────────────────────────
        remember_row = QHBoxLayout()
        remember_row.setContentsMargins(0, 0, 0, 0)
        remember_row.addStretch()
        self.remember_cb = QCheckBox("Remember me")
        self.remember_cb.setStyleSheet(
            "QCheckBox { color: #4a6080; font-size: 12px; }"
            "QCheckBox::indicator { width: 14px; height: 14px; }"
            "QCheckBox::indicator:unchecked { border: 1px solid #2a3a50; "
            "  border-radius: 3px; background: #14142a; }"
            "QCheckBox::indicator:checked  { border: 1px solid #0c5a8e; "
            "  border-radius: 3px; background: #0c5a8e; }"
        )
        remember_row.addWidget(self.remember_cb)
        root.addLayout(remember_row)

        # ── Buttons ────────────────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self.login_btn = QPushButton("  ➤  Login")
        self.login_btn.setMinimumHeight(38)
        self.login_btn.setDefault(True)
        self.login_btn.setStyleSheet("""
            QPushButton {
                background: #0c5a8e;
                color: #e8f4ff;
                border: none;
                border-radius: 7px;
                font-size: 13px;
                font-weight: bold;
            }
            QPushButton:hover  { background: #1070aa; }
            QPushButton:pressed { background: #094470; }
        """)
        btn_row.addWidget(self.login_btn)

        self.register_btn = QPushButton("  ✚  Register")
        self.register_btn.setMinimumHeight(38)
        self.register_btn.setStyleSheet("""
            QPushButton {
                background: transparent;
                color: #6090b8;
                border: 1px solid #203050;
                border-radius: 7px;
                font-size: 13px;
            }
            QPushButton:hover  { border-color: #305878; color: #90c0e8; }
            QPushButton:pressed { background: #0c2030; }
        """)
        btn_row.addWidget(self.register_btn)

        root.addLayout(btn_row)

        # ── Status label ───────────────────────────────────────────
        self.status_label = QLabel("")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet(
            "color: #c05050; font-size: 12px; font-style: italic;"
        )
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

        # ── Signals ────────────────────────────────────────────────
        self.login_btn.clicked.connect(self._on_login)
        self.register_btn.clicked.connect(self._on_register)
        self.password_edit.returnPressed.connect(self._on_login)

    # ──────────────────────────────────────────
    # Credential persistence
    # ──────────────────────────────────────────

    def _load_credentials(self) -> None:
        s = QSettings(_ORG, _APP)
        remember = s.value(_K_REMEMBER, False, type=bool)
        self.remember_cb.setChecked(remember)
        if remember:
            self.username_edit.setText(s.value(_K_USERNAME, "", type=str))
            self.password_edit.setText(
                _decode(s.value(_K_PASSWORD, "", type=str)))
            # Move focus to the login button so Enter fires login immediately
            self.login_btn.setFocus()

    def _save_credentials(self, username: str, password: str) -> None:
        s = QSettings(_ORG, _APP)
        s.setValue(_K_REMEMBER, True)
        s.setValue(_K_USERNAME, username)
        s.setValue(_K_PASSWORD, _encode(password))

    def _clear_credentials(self) -> None:
        s = QSettings(_ORG, _APP)
        s.remove(_K_REMEMBER)
        s.remove(_K_USERNAME)
        s.remove(_K_PASSWORD)

    # ──────────────────────────────────────────
    # Slots
    # ──────────────────────────────────────────

    def _inputs(self) -> tuple[str, str]:
        return self.username_edit.text().strip(), self.password_edit.text()

    def _on_login(self) -> None:
        username, password = self._inputs()
        if not username or not password:
            self.status_label.setText(
                "Please enter both username and password.")
            return

        try:
            user = login_user(username, password)
        except RuntimeError as exc:
            self.status_label.setText(str(exc))
            return

        if user:
            self.current_user = user
            if self.remember_cb.isChecked():
                self._save_credentials(username, password)
            else:
                self._clear_credentials()
            self.accept()
        else:
            self.status_label.setText("Invalid username or password.")
            self.password_edit.clear()
            self.password_edit.setFocus()

    def _on_register(self) -> None:
        username, password = self._inputs()
        if not username or not password:
            self.status_label.setText(
                "Please enter both username and password.")
            return
        if len(password) < 4:
            self.status_label.setText(
                "Password must be at least 4 characters."
            )
            return

        try:
            user = register_user(username, password)
        except RuntimeError as exc:
            self.status_label.setText(str(exc))
            return

        if user:
            self.current_user = user
            # Also remember credentials if the checkbox is ticked
            if self.remember_cb.isChecked():
                self._save_credentials(username, password)
            QMessageBox.information(
                self,
                "Account Created",
                f"✅  Welcome, {username}!\nYour account has been created.",
            )
            self.accept()
        else:
            self.status_label.setText(
                f'Username "{username}" is already taken.'
            )
