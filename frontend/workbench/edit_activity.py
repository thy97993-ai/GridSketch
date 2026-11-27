"""Non-modal feedback for editing operations with unknown duration."""
from PySide6.QtCore import QElapsedTimer, QTimer
from PySide6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QLabel, QProgressBar


class EditActivity(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("editActivity")
        self.title = QLabel()
        self.title.setWordWrap(True)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.elapsed = QLabel()
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        row = QHBoxLayout()
        row.addWidget(self.title, 1)
        row.addWidget(self.elapsed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.addLayout(row)
        layout.addWidget(self.detail)
        layout.addWidget(self.progress)
        self.clock = QElapsedTimer()
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self._tick)
        self.state = "idle"
        self.hide()

    def _tick(self):
        seconds = self.clock.elapsed() // 1000
        self.elapsed.setText(f"已用时 {seconds // 60:02d}:{seconds % 60:02d}")

    def _color(self, background, foreground):
        self.setStyleSheet(
            f"QWidget#editActivity {{background: {background}; border: 1px solid {foreground}; border-radius: 6px;}}"
            f"QWidget#editActivity QLabel {{color: {foreground}; background: transparent; border: none;}}"
            "QProgressBar {border: none; background: #d5e7eb;}"
            "QProgressBar::chunk {background: #008780;}"
        )
        self.title.setStyleSheet("font-weight: bold; font-size: 14px;")

    def start(self, message):
        if self.state != "running":
            self.clock.start()
        self.state = "running"
        self.title.setText("正在处理 · " + message)
        self.detail.setText("任务已受理，请勿重复提交。复杂布局可能需要较长时间，完成后将自动更新图纸。")
        self._color("#e5f4f4", "#006a67")
        self.progress.show()
        self.timer.start()
        self._tick()
        self.show()

    def finish(self, message="处理结束", *, failed=False):
        self.timer.stop()
        self.state = "failed" if failed else "finished"
        self.title.setText("操作未完成" if failed else message)
        summary = " ".join(message.split())
        if len(summary) > 180:
            summary = summary[:180] + "…（完整原因见处理说明）"
        self.detail.setText(summary if failed else "请查看处理说明或编辑助手中的结果；图纸修改需保存后才会写入文件。")
        self._color("#fff0eb" if failed else "#edf7ee", "#a63b20" if failed else "#256a39")
        self.progress.hide()
        self.show()

    def clear(self):
        self.timer.stop()
        self.state = "idle"
        self.hide()
