"""Parameter editors that let wheel gestures scroll their surrounding page."""
from pathlib import Path
from grid_runtime.paths import application_root, resource_path, is_compiled

from PySide6.QtCore import QPointF
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication, QAbstractScrollArea, QComboBox, QDoubleSpinBox, QSpinBox


def _spin_style():
    icons = resource_path("frontend/workbench/icons")
    return "\n".join(
        f"""
        {kind} {{ padding-right: 25px; }}
        {kind}::up-button {{ subcontrol-origin: border; subcontrol-position: top right;
            width: 22px; border: none; }}
        {kind}::down-button {{ subcontrol-origin: border; subcontrol-position: bottom right;
            width: 22px; border: none; }}
        {kind}::up-arrow {{ image: url("{(icons / 'step-up.svg').as_posix()}"); width: 10px; height: 7px; }}
        {kind}::down-arrow {{ image: url("{(icons / 'step-down.svg').as_posix()}"); width: 10px; height: 7px; }}
        """
        for kind in ("QSpinBox", "QDoubleSpinBox")
    )


class _NoWheel:
    def wheelEvent(self, event):
        # Ignore even when focused: scrolling a long form must not edit data.
        parent = self.parentWidget()
        while parent is not None:
            if isinstance(parent, QAbstractScrollArea):
                delta = event.pixelDelta().y() or event.angleDelta().y()
                bar = parent.verticalScrollBar()
                if (delta < 0 and bar.value() < bar.maximum()) or (delta > 0 and bar.value() > bar.minimum()):
                    viewport = parent.viewport()
                    forwarded = QWheelEvent(
                        QPointF(viewport.mapFromGlobal(event.globalPosition().toPoint())),
                        event.globalPosition(), event.pixelDelta(), event.angleDelta(),
                        event.buttons(), event.modifiers(), event.phase(), event.inverted(),
                    )
                    QApplication.sendEvent(viewport, forwarded)
                    event.setAccepted(forwarded.isAccepted())
                    return
            parent = parent.parentWidget()
        event.ignore()


class ParameterSpinBox(_NoWheel, QSpinBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(_spin_style())


class ParameterDoubleSpinBox(_NoWheel, QDoubleSpinBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(_spin_style())


class ParameterComboBox(_NoWheel, QComboBox):
    pass
