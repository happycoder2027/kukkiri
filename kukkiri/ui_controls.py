"""Keep unfocused spin/combo inputs from consuming panel scrolling."""
from PySide6.QtCore import QObject,QEvent,QPointF,Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication,QAbstractSpinBox,QComboBox,QAbstractScrollArea,QWidget


class WheelGuard(QObject):
    def eventFilter(self,watched,event):
        if event.type()==QEvent.Type.Polish and isinstance(watched,(QAbstractSpinBox,QComboBox)):
            watched.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        if event.type()!=QEvent.Type.Wheel or not isinstance(watched,QWidget): return False
        control=watched
        while control is not None and not isinstance(control,(QAbstractSpinBox,QComboBox)):
            control=control.parentWidget()
        if control is None or control.hasFocus(): return False
        if isinstance(control,QComboBox) and control.view().isVisible(): return False
        parent=control.parentWidget()
        while parent is not None and not isinstance(parent,QAbstractScrollArea): parent=parent.parentWidget()
        if parent is not None:
            viewport=parent.viewport()
            local=QPointF(viewport.mapFromGlobal(event.globalPosition().toPoint()))
            forwarded=QWheelEvent(local,event.globalPosition(),event.pixelDelta(),event.angleDelta(),
                                  event.buttons(),event.modifiers(),event.phase(),event.inverted())
            QApplication.sendEvent(viewport,forwarded)
        event.accept()
        return True


def install_wheel_guard(app):
    if not hasattr(app,"_kukkiri_wheel_guard"):
        app._kukkiri_wheel_guard=WheelGuard(app)
        app.installEventFilter(app._kukkiri_wheel_guard)
