from __future__ import annotations
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

_VIEWTOOLS_DIR = Path(__file__).resolve().parents[2]
if str(_VIEWTOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_VIEWTOOLS_DIR))

import vtk  # noqa: E402
from PostWidgetPro.widgets.vtkWidget.VtkWidget import VtkWidget  # noqa: E402


@dataclass
class _TreePart:
    prop: vtk.vtkProp3D
    world_matrix: vtk.vtkMatrix4x4


class CADWidgetPro(QWidget):
    """Embeddable CAD preview widget for FBX assembly files."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._source_file = ""
        self._assembly: vtk.vtkAssembly | None = None
        self._parts_by_id: dict[int, _TreePart] = {}
        self._items_by_prop_key: dict[str, QTreeWidgetItem] = {}
        self._next_part_id = 1
        self._syncing_tree = False

        self._build_ui()
        self._install_pick_bridge()

    def _build_ui(self) -> None:
        self.setStyleSheet(
            "QWidget { background:#0b0f18; color:#c8d0e0; }"
            "QTreeWidget { background:#0e1622; color:#c8d8e8;"
            " border:none; border-right:1px solid #1a2634; outline:none; }"
            "QTreeWidget::item { padding:5px 6px; }"
            "QTreeWidget::item:selected { background:#1b3a55; color:#e4f2ff; }"
            "QHeaderView::section { background:#0a1320; color:#8ea8c0;"
            " border:none; border-bottom:1px solid #1a2634; padding:6px; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        toolbar = QWidget()
        toolbar.setFixedHeight(38)
        toolbar.setStyleSheet(
            "background:#0a1320; border-bottom:1px solid #1a2634;"
        )
        tools = QHBoxLayout(toolbar)
        tools.setContentsMargins(10, 4, 10, 4)
        tools.setSpacing(8)

        self._file_label = QLabel("CAD Preview")
        self._file_label.setFont(QFont("Segoe UI", 10, QFont.Bold))
        self._file_label.setStyleSheet("color:#a8c0d8; background:transparent;")
        self._file_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tools.addWidget(self._file_label)

        reset_btn = QPushButton("Reset")
        reset_btn.setFixedHeight(28)
        reset_btn.clicked.connect(self._reset_view)
        tools.addWidget(reset_btn)
        root.addWidget(toolbar)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setStyleSheet(
            "QSplitter::handle { background:#1a2634; width:2px; }"
        )

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Assembly", "Type"])
        self.tree.setColumnWidth(0, 210)
        self.tree.currentItemChanged.connect(self._on_tree_current_changed)
        splitter.addWidget(self.tree)

        self.vtk_widget = VtkWidget(self)
        self.vtk_widget.setMinimumWidth(360)
        self.vtk_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        try:
            self.vtk_widget.set_scalar_bar_visible(False)
        except Exception:
            pass
        splitter.addWidget(self.vtk_widget)
        splitter.setSizes([260, 620])
        root.addWidget(splitter, 1)

    def _install_pick_bridge(self) -> None:
        try:
            style = self.vtk_widget.getInteractorStyle()
            style.set_pick_callback(self._on_canvas_pick)
        except Exception:
            pass

    def load_file(self, path: str) -> None:
        suffix = Path(path).suffix.lower()
        if suffix != ".fbx":
            raise ValueError("CADWidgetPro currently loads FBX files.")
        self.load_fbx(path)

    def load_fbx(self, path: str) -> None:
        full_path = os.path.normpath(os.path.abspath(path))
        if not os.path.isfile(full_path):
            raise FileNotFoundError(full_path)

        self._clear_scene()

        reader = vtk.vtkFBXReader()
        reader.SetFileName(full_path)
        reader.Update()
        assembly: vtk.vtkAssembly = reader.GetOutput()
        if assembly is None:
            raise RuntimeError("vtkFBXReader returned no assembly.")

        self._source_file = full_path
        self._assembly = assembly
        self.vtk_widget.add_assembly_actor(assembly)
        self._populate_tree(assembly)
        self._file_label.setText(os.path.basename(full_path) or full_path)
        self._file_label.setToolTip(full_path)
        self.vtk_widget.reset_camera()
        self.vtk_widget.refresh()

    def _clear_scene(self) -> None:
        self.tree.clear()
        self._parts_by_id.clear()
        self._items_by_prop_key.clear()
        self._next_part_id = 1
        self._assembly = None
        try:
            self.vtk_widget.clearHighlight()
            self.vtk_widget.clear_assembly_actors()
            self.vtk_widget.clear_actors()
            self.vtk_widget.refresh()
        except Exception:
            pass

    def _populate_tree(self, assembly: vtk.vtkAssembly) -> None:
        root_matrix = self._prop_matrix(assembly)
        root_label = self._label_for_prop(assembly, 0)
        root_item = self._add_tree_item(None, assembly, root_label, root_matrix)
        self._walk_assembly(assembly, root_item, root_matrix)
        self.tree.expandItem(root_item)
        self.tree.setCurrentItem(root_item)

    def _walk_assembly(
        self,
        assembly: vtk.vtkAssembly,
        parent_item: QTreeWidgetItem,
        parent_world: vtk.vtkMatrix4x4,
    ) -> None:
        parts = assembly.GetParts()
        if parts is None:
            return

        parts.InitTraversal()
        count = parts.GetNumberOfItems()
        for index in range(count):
            prop = parts.GetNextProp3D()
            if prop is None:
                continue

            local_matrix = self._prop_matrix(prop)
            world_matrix = self._multiply_matrix(parent_world, local_matrix)
            label = self._label_for_prop(prop, index)
            item = self._add_tree_item(parent_item, prop, label, world_matrix)

            child_assembly = vtk.vtkAssembly.SafeDownCast(prop)
            if child_assembly is not None:
                self._walk_assembly(child_assembly, item, world_matrix)

    def _add_tree_item(
        self,
        parent_item: QTreeWidgetItem | None,
        prop: vtk.vtkProp3D,
        label: str,
        world_matrix: vtk.vtkMatrix4x4,
    ) -> QTreeWidgetItem:
        item = QTreeWidgetItem([label, self._type_name(prop)])
        part_id = self._next_part_id
        self._next_part_id += 1
        item.setData(0, Qt.UserRole, part_id)
        item.setToolTip(0, self._type_name(prop))

        if parent_item is None:
            self.tree.addTopLevelItem(item)
        else:
            parent_item.addChild(item)

        self._parts_by_id[part_id] = _TreePart(prop=prop, world_matrix=world_matrix)
        self._items_by_prop_key[self._prop_key(prop)] = item
        return item

    def _on_tree_current_changed(
        self,
        current: QTreeWidgetItem | None,
        _previous: QTreeWidgetItem | None,
    ) -> None:
        if self._syncing_tree:
            return
        if current is None:
            self.vtk_widget.clearHighlight()
            self.vtk_widget.refresh()
            return

        part_id = current.data(0, Qt.UserRole)
        tree_part = self._parts_by_id.get(int(part_id)) if part_id else None
        if tree_part is None:
            return
        self.vtk_widget.highlight_part(tree_part.prop, tree_part.world_matrix)

    def _on_canvas_pick(
        self,
        prop: vtk.vtkProp3D | None,
        world_matrix: vtk.vtkMatrix4x4 | None,
    ) -> None:
        self.vtk_widget.highlight_part(prop, world_matrix)
        if prop is None:
            return

        item = self._items_by_prop_key.get(self._prop_key(prop))
        if item is None:
            return

        self._syncing_tree = True
        try:
            self.tree.setCurrentItem(item)
            self.tree.scrollToItem(item)
        finally:
            self._syncing_tree = False

    def _reset_view(self) -> None:
        try:
            self.vtk_widget.reset_camera()
        except Exception:
            pass

    def dispose(self) -> None:
        try:
            self._clear_scene()
        except Exception:
            pass

    @staticmethod
    def _prop_matrix(prop: vtk.vtkProp3D) -> vtk.vtkMatrix4x4:
        matrix = vtk.vtkMatrix4x4()
        prop.GetMatrix(matrix)
        return matrix

    @staticmethod
    def _multiply_matrix(
        left: vtk.vtkMatrix4x4,
        right: vtk.vtkMatrix4x4,
    ) -> vtk.vtkMatrix4x4:
        result = vtk.vtkMatrix4x4()
        vtk.vtkMatrix4x4.Multiply4x4(left, right, result)
        return result

    @staticmethod
    def _prop_key(prop: vtk.vtkProp3D) -> str:
        return str(getattr(prop, "__this__", "")) or repr(prop)

    @staticmethod
    def _type_name(prop: vtk.vtkProp3D) -> str:
        get_class_name = getattr(prop, "GetClassName", None)
        if callable(get_class_name):
            return str(get_class_name())
        return type(prop).__name__

    @staticmethod
    def _object_name(prop: vtk.vtkProp3D) -> str:
        get_object_name = getattr(prop, "GetObjectName", None)
        if not callable(get_object_name):
            return ""
        return str(get_object_name() or "").strip()

    def _label_for_prop(self, prop: vtk.vtkProp3D, index: int) -> str:
        name = self._object_name(prop)
        if name:
            return name

        if vtk.vtkAssembly.SafeDownCast(prop) is not None:
            return f"Assembly {index + 1}"
        return f"Part {index + 1}"
