"""
LangGraph Qt Client — entry point.

Usage
-----
    cd qt_client
    python main.py [--url http://localhost:2024] [--api-url http://localhost:8000]
"""

# ── sys.path MUST be set up before any local imports ────────────────────
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
# ──────────────────────────────────────────────────────────────────────────────

# ── High-DPI support ─────────────────────────────────────────────────────────
# These env vars must be set BEFORE any Qt object is imported / created.
os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
# PassThrough lets Qt use the exact system scale (e.g. 1.5× for 150 %).
# Without this, Qt rounds to integer multiples and the UI looks huge or tiny
# on fractional-DPI screens (common with 3 K / 4 K panels).
os.environ.setdefault("QT_SCALE_FACTOR_ROUNDING_POLICY", "PassThrough")
# Suppress harmless DirectWrite bitmap-font warnings (e.g. Fixedsys on HiDPI).
os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.fonts=false")
# ─────────────────────────────────────────────────────────────────────────────

from PyQt5.QtCore import Qt, QtMsgType, qInstallMessageHandler  # noqa: E402
from PyQt5.QtGui import QColor, QFont, QPalette  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402


# ── 过滤 DirectWrite / Fixedsys 噪音警告 ─────────────────────────────────────
# Qt 的 DirectWrite 字体后端在遇到 Fixedsys 等位图字体时会输出
# "DirectWrite: CreateFontFaceFromHDC() failed ..." 警告。
# 该消息经由 Qt 内部消息系统发出，通过自定义 handler 按内容屏蔽即可。
_SUPPRESS_PATTERNS = ("DirectWrite", "Fixedsys", "CreateFontFaceFromHDC")


def _qt_message_handler(msg_type: QtMsgType, context, message: str) -> None:  # type: ignore[type-arg]
    if any(p in message for p in _SUPPRESS_PATTERNS):
        return  # 静默丢弃
    # 其他消息保留默认行为：Warning / Critical / Fatal 输出到 stderr
    if msg_type in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg):
        print(message, file=sys.stderr)


qInstallMessageHandler(_qt_message_handler)
# ─────────────────────────────────────────────────────────────────────────────

import api.user_api as user_api  # noqa: E402
from ui.login_window import LoginWindow  # noqa: E402
from ui.main_window import MainWindow  # noqa: E402


# ──────────────────────────────────────────────
# Deep-navy dark palette
# ──────────────────────────────────────────────

def _apply_theme(app: QApplication) -> None:
    palette = QPalette()
    bg = QColor(0x0d, 0x0d, 0x1e)   # #0d0d1e
    mid = QColor(0x14, 0x14, 0x28)   # #141428
    fg = QColor(0xc8, 0xd0, 0xe0)   # #c8d0e0
    base = QColor(0x10, 0x10, 0x22)   # #101022
    accent = QColor(0x0c, 0x5a, 0x8e)   # #0c5a8e
    highlight = QColor(0x16, 0x30, 0x50)   # #163050

    palette.setColor(QPalette.Window, bg)
    palette.setColor(QPalette.WindowText, fg)
    palette.setColor(QPalette.Base, base)
    palette.setColor(QPalette.AlternateBase, mid)
    palette.setColor(QPalette.ToolTipBase, mid)
    palette.setColor(QPalette.ToolTipText, fg)
    palette.setColor(QPalette.Text, fg)
    palette.setColor(QPalette.Button, mid)
    palette.setColor(QPalette.ButtonText, fg)
    palette.setColor(QPalette.BrightText, Qt.red)
    palette.setColor(QPalette.Link, accent)
    palette.setColor(QPalette.Highlight, highlight)
    palette.setColor(QPalette.HighlightedText, QColor(0xc8, 0xe4, 0xff))

    app.setPalette(palette)

    app.setStyleSheet("""
        * { font-family: 'Segoe UI', Arial, sans-serif; }

        QWidget { background: #0d0d1e; color: #c8d0e0; }

        QDialog { background: #0d0d1e; }

        QToolTip {
            background: #1a1a30;
            color: #c8d0e0;
            border: 1px solid #2a2a48;
            padding: 4px 8px;
            font-size: 12px;
        }

        /* ── Scrollbars ─────────────────────────── */
        QScrollBar:vertical {
            background: #0d0d1e;
            width: 8px;
            border: none;
        }
        QScrollBar::handle:vertical {
            background: #2a2a40;
            border-radius: 4px;
            min-height: 24px;
        }
        QScrollBar::handle:vertical:hover { background: #3a3a60; }
        QScrollBar::add-line:vertical,
        QScrollBar::sub-line:vertical { height: 0; }

        /* ── Form widgets ───────────────────────── */
        QLineEdit {
            background: #14142a;
            color: #d0d8ec;
            border: 1px solid #242440;
            border-radius: 6px;
            padding: 6px 10px;
            font-size: 13px;
        }
        QLineEdit:focus  { border-color: #2a4880; }
        QLineEdit:hover  { border-color: #303050; }

        QTextEdit {
            background: #14142a;
            color: #d0d8ec;
            border: 1px solid #242440;
            border-radius: 6px;
            padding: 6px 10px;
        }

        /* ── Buttons ───────────────────────────── */
        QPushButton {
            background: #1a1a30;
            color: #a0b0c8;
            border: 1px solid #2a2a44;
            border-radius: 6px;
            padding: 5px 14px;
            font-size: 13px;
        }
        QPushButton:hover  { background: #1e2040; color: #d0e0f8; border-color: #3a4060; }
        QPushButton:pressed { background: #0c3a60; }
        QPushButton:disabled { background: #101020; color: #303040; border-color: #1a1a28; }

        /* ── GroupBox ──────────────────────────── */
        QGroupBox {
            border: 1px solid #1e1e38;
            border-radius: 6px;
            margin-top: 10px;
            font-size: 12px;
            color: #607090;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 4px;
        }

        /* ── Tabs ──────────────────────────────── */
        QTabWidget::pane  { border: 1px solid #1e1e38; background: #0d0d1e; }
        QTabBar::tab {
            background: #121220;
            color: #6070a0;
            border: 1px solid #1e1e38;
            padding: 7px 18px;
            font-size: 12px;
        }
        QTabBar::tab:selected  { background: #0d0d1e; color: #c8d8f0; border-bottom: none; }
        QTabBar::tab:hover     { background: #181830; color: #a0b8d8; }

        /* ── ComboBox ──────────────────────────── */
        QComboBox {
            background: #14142a;
            color: #c0c8dc;
            border: 1px solid #242440;
            border-radius: 6px;
            padding: 4px 10px;
        }
        QComboBox::drop-down { border: none; }
        QComboBox QAbstractItemView {
            background: #141428;
            color: #c0c8dc;
            selection-background-color: #163050;
            border: 1px solid #2a2a44;
        }

        /* ── SpinBox ───────────────────────────── */
        QDoubleSpinBox, QSpinBox {
            background: #14142a;
            color: #c0c8dc;
            border: 1px solid #242440;
            border-radius: 6px;
            padding: 4px 8px;
        }

        /* ── Menus ─────────────────────────────── */
        QMenuBar { background: #07071a; color: #7080a0; font-size: 13px; }
        QMenuBar::item:selected { background: #163050; color: #c8e0ff; }
        QMenu {
            background: #0e0e24;
            color: #c0c8dc;
            border: 1px solid #1e1e38;
        }
        QMenu::item:selected { background: #163050; color: #c8e0ff; }

        /* ── Status bar ────────────────────────── */
        QStatusBar { background: #07071a; color: #406080; font-size: 12px; }

        /* ── Dialog buttons ────────────────────── */
        QDialogButtonBox QPushButton {
            min-width: 72px;
            min-height: 28px;
        }
    """)


# ──────────────────────────────────────────────
# App loop
# ──────────────────────────────────────────────

def run(api_url: str, langgraph_url: str) -> None:
    """Show Login → Main Window loop. Loops back to login on Logout."""
    while True:
        login = LoginWindow()
        result = login.exec_()
        if result != LoginWindow.Accepted or login.current_user is None:
            break  # window closed → exit

        user = login.current_user
        main_win = MainWindow(user=user, api_url=langgraph_url)

        _logged_out = []

        def _on_logout() -> None:
            _logged_out.append(True)
            main_win.close()

        main_win.logout_requested.connect(_on_logout)
        main_win.show()

        app = QApplication.instance()
        if app is not None:
            app.exec_()

        if not _logged_out:
            break  # window closed via OS × → exit


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph Qt Client")
    parser.add_argument(
        "--url",
        default="http://localhost:2024",
        help="LangGraph server base URL (default: http://localhost:2024)",
    )
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000",
        dest="api_url",
        help="User service (FastAPI) base URL (default: http://localhost:8000)",
    )
    args = parser.parse_args()

    # Configure the HTTP client layer — must happen before LoginWindow opens
    user_api.configure(args.api_url)

    # ── Must be called BEFORE QApplication() ────────────────────────────────
    # AA_EnableHighDpiScaling  – honour the OS DPI setting automatically
    # AA_UseHighDpiPixmaps     – render icons/pixmaps at native resolution
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    # Fractional-scale rounding (PyQt5 ≥ 5.14).  PassThrough = use the exact
    # system scale factor (e.g. 1.75 for 175 %) instead of rounding to 2×.
    try:
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
    except AttributeError:
        pass  # PyQt5 < 5.14 – the two AA_ flags above are enough
    # ────────────────────────────────────────────────────────────────────────

    app = QApplication(sys.argv)
    app.setApplicationName("LangGraph Client")
    app.setOrganizationName("LangGraphPro")
    _apply_theme(app)

    run(api_url=args.api_url, langgraph_url=args.url)
    sys.exit(0)


if __name__ == "__main__":
    main()
