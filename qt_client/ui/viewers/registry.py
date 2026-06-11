from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PyQt5.QtWidgets import QWidget


FileViewerFactory = Callable[[dict, QWidget | None], QWidget]


@dataclass(frozen=True)
class ViewerSpec:
    key: str
    factory: FileViewerFactory
    display_name: str


class ViewerRegistry:
    """Registry for file-message viewers keyed by file_type."""

    def __init__(self) -> None:
        self._specs: dict[str, ViewerSpec] = {}

    def register(
        self,
        key: str,
        factory: FileViewerFactory,
        display_name: str | None = None,
    ) -> None:
        normalized = self.normalize_key(key)
        if not normalized:
            raise ValueError("Viewer key cannot be empty.")
        self._specs[normalized] = ViewerSpec(
            key=normalized,
            factory=factory,
            display_name=display_name or normalized,
        )

    def has_viewer(self, key: str) -> bool:
        return self.normalize_key(key) in self._specs

    def create(self, file_message: dict, parent: QWidget | None = None) -> QWidget:
        key = self.normalize_key(str(file_message.get("file_type") or ""))
        spec = self._specs.get(key)
        if spec is None:
            raise KeyError(f"No viewer registered for file type: {key}")
        return spec.factory(file_message, parent)

    @staticmethod
    def normalize_key(key: str) -> str:
        return key.strip().lstrip(".").upper()


def _create_fbx_viewer(file_message: dict, parent: QWidget | None = None) -> QWidget:
    from ViewTools.CADWidgetPro.widgets.CADWidgetPro import CADWidgetPro

    widget = CADWidgetPro(parent)
    widget.load_file(str(file_message["file_name"]))
    return widget


def _create_cfd_post_viewer(
    file_message: dict,
    parent: QWidget | None = None,
) -> QWidget:
    from ViewTools.PostWidgetPro.widgets.PostWidgetProWidget import PostWidgetPro

    widget = PostWidgetPro(parent)
    file_names: list[str] = []
    raw_file_names = file_message.get("file_names")
    if isinstance(raw_file_names, list):
        for item in raw_file_names:
            if isinstance(item, str) and item.strip():
                file_name = item.strip()
                if file_name not in file_names:
                    file_names.append(file_name)
    if file_names:
        widget.load_files(file_names)
    else:
        widget.load_file(str(file_message["file_name"]))
    return widget

def build_default_viewer_registry() -> ViewerRegistry:
    registry = ViewerRegistry()
    registry.register("FBX", _create_fbx_viewer, display_name="CAD Preview")
    registry.register(
        "CFD_Post_File",
        _create_cfd_post_viewer,
        display_name="CFD Post Preview",
    )
    return registry
