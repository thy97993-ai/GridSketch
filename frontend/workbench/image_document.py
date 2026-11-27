"""Read-only raster image document for the workbench."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QByteArray, QBuffer, QIODevice, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QImage, QImageReader, QMovie, QPainter, QPixmap
from PySide6.QtWidgets import (
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
)

from .documents import BaseDocument
from .factory import IMAGE_SUFFIXES


_SUPPORTED_SUFFIXES = IMAGE_SUFFIXES

_FORMAT_SUFFIXES = {
    "PNG": {".png"},
    "JPEG": {".jfif", ".jpg", ".jpeg"},
    "JPG": {".jfif", ".jpg", ".jpeg"},
    "BMP": {".bmp"},
    "GIF": {".gif"},
    "WEBP": {".webp"},
    "TIFF": {".tif", ".tiff"},
    "TIF": {".tif", ".tiff"},
    "ICO": {".ico"},
    "CUR": {".cur"},
    "ICNS": {".icns"},
    "PBM": {".pbm"},
    "PGM": {".pgm"},
    "PPM": {".ppm"},
    "TGA": {".tga"},
    "WBMP": {".wbmp"},
    "XBM": {".xbm"},
    "XPM": {".xpm"},
}


@dataclass(frozen=True)
class _LoadedImage:
    raw: bytes
    image: QImage
    format_name: str
    frame_count: int
    animated: bool


def _read_image(path: Path, job) -> _LoadedImage:
    raw = path.read_bytes()
    job.check()

    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    reader.setDecideFormatFromContent(True)
    image = reader.read()
    if image.isNull():
        reason = reader.errorString() or "未知解码错误"
        raise ValueError("图像无法解码：" + reason)
    job.check()

    format_name = bytes(reader.format()).decode("ascii", errors="replace").upper()
    if format_name == "JPG":
        format_name = "JPEG"
    return _LoadedImage(
        raw=raw,
        image=image,
        format_name=format_name or path.suffix.lstrip(".").upper(),
        frame_count=max(1, reader.imageCount()),
        animated=bool(reader.supportsAnimation()),
    )


def _human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{size} B"


class _ImageView(QGraphicsView):
    zoom_requested = Signal(float)
    viewport_resized = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("imageView")
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            steps = event.angleDelta().y() / 120.0
            if steps:
                self.zoom_requested.emit(1.25**steps)
                event.accept()
                return
        super().wheelEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self.viewport_resized.emit()


class ImageDocument(BaseDocument):
    """Display a raster image without modifying its source pixels or bytes."""

    kind = "图片"

    def __init__(self, path: str | Path, parent=None) -> None:
        source = Path(path).expanduser().resolve()
        if source.suffix.lower() not in _SUPPORTED_SUFFIXES:
            raise ValueError("图片查看器不支持该文件扩展名：" + source.suffix)
        super().__init__(source, parent)

        self.original_bytes = b""
        self.image = QImage()
        self.format_name = ""
        self.frame_count = 1
        self.animated = False
        self._zoom_percent = 100.0
        self._fit_mode = True
        self._movie_data: QByteArray | None = None
        self._movie_buffer: QBuffer | None = None
        self._movie: QMovie | None = None

        controls = QHBoxLayout()
        controls.setSpacing(5)
        zoom_out = QPushButton("−", self)
        zoom_out.setToolTip("缩小（Ctrl+滚轮向下）")
        zoom_in = QPushButton("+", self)
        zoom_in.setToolTip("放大（Ctrl+滚轮向上）")
        fit_button = QPushButton("适合窗口", self)
        actual_button = QPushButton("100%", self)
        self.zoom_label = QLabel("—", self)
        self.zoom_label.setMinimumWidth(58)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        controls.addWidget(zoom_out)
        controls.addWidget(zoom_in)
        controls.addWidget(fit_button)
        controls.addWidget(actual_button)
        controls.addStretch(1)
        controls.addWidget(QLabel("缩放", self))
        controls.addWidget(self.zoom_label)
        self.layout.addLayout(controls)

        self.notice = QLabel(self)
        self.notice.setObjectName("DocumentNotice")
        self.notice.setWordWrap(True)
        self.notice.hide()
        self.layout.addWidget(self.notice)

        self.scene = QGraphicsScene(self)
        self.pixmap_item = QGraphicsPixmapItem()
        self.pixmap_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.scene.addItem(self.pixmap_item)
        self.view = _ImageView(self)
        self.view.setScene(self.scene)
        self.view.setToolTip("滚轮滚动；Ctrl+滚轮缩放；按住鼠标拖动平移")
        self.layout.addWidget(self.view, 1)

        zoom_out.clicked.connect(lambda: self._change_zoom(1 / 1.25))
        zoom_in.clicked.connect(lambda: self._change_zoom(1.25))
        fit_button.clicked.connect(self.fit_to_window)
        actual_button.clicked.connect(self.actual_size)
        self.view.zoom_requested.connect(self._change_zoom)
        self.view.viewport_resized.connect(self._refit_after_resize)

        QTimer.singleShot(0, self.reload)

    def reload(self, encoding=None) -> None:
        del encoding
        if not self.path:
            return
        self._stop_movie()
        path = self.path

        def receive(result: _LoadedImage) -> None:
            self.original_bytes = result.raw
            self.image = result.image
            self.format_name = result.format_name
            self.frame_count = result.frame_count
            self.animated = result.animated and self.format_name == "GIF"
            self.notice.hide()
            self.pixmap_item.setPixmap(QPixmap.fromImage(self.image))
            self._sync_scene_rect()
            if self.animated:
                self._start_movie()
            elif self.format_name in {"TIF", "TIFF"} and self.frame_count > 1:
                self.notice.setText(f"该 TIFF 含 {self.frame_count} 页，当前查看器只显示第 1 页。")
                self.notice.show()
            self._fit_mode = True
            self._update_info()
            QTimer.singleShot(0, self.fit_to_window)

        self.start_load(lambda job: _read_image(path, job), receive)

    def _start_movie(self) -> None:
        self._movie_data = QByteArray(self.original_bytes)
        self._movie_buffer = QBuffer(self._movie_data, self)
        self._movie_buffer.open(QIODevice.OpenModeFlag.ReadOnly)
        self._movie = QMovie(self._movie_buffer, QByteArray(b"gif"), self)
        self._movie.frameChanged.connect(self._show_movie_frame)
        if not self._movie.isValid():
            self.animated = False
            self.notice.setText("当前 Qt 图像插件无法播放此 GIF，已显示首帧。")
            self.notice.show()
            self._stop_movie()
            return
        self._movie.start()

    def _show_movie_frame(self, _frame_number: int) -> None:
        if self._movie is None:
            return
        pixmap = self._movie.currentPixmap()
        if pixmap.isNull():
            return
        old_size = self.pixmap_item.pixmap().size()
        self.pixmap_item.setPixmap(pixmap)
        self._sync_scene_rect()
        if self._fit_mode and old_size != pixmap.size():
            self.fit_to_window()

    def _stop_movie(self) -> None:
        if self._movie is not None:
            self._movie.stop()
            self._movie.deleteLater()
        if self._movie_buffer is not None:
            self._movie_buffer.close()
            self._movie_buffer.deleteLater()
        self._movie = None
        self._movie_buffer = None
        self._movie_data = None

    def _sync_scene_rect(self) -> None:
        rect = self.pixmap_item.boundingRect()
        self.scene.setSceneRect(QRectF(rect))

    def _change_zoom(self, factor: float) -> None:
        if self.pixmap_item.pixmap().isNull():
            return
        self.set_zoom(self._zoom_percent * factor)

    def set_zoom(self, percent: float) -> None:
        self._fit_mode = False
        self._zoom_percent = max(10.0, min(800.0, float(percent)))
        self.view.resetTransform()
        scale = self._zoom_percent / 100.0
        self.view.scale(scale, scale)
        self._update_info()

    def actual_size(self) -> None:
        self.set_zoom(100.0)

    def fit_to_window(self) -> None:
        rect = self.pixmap_item.boundingRect()
        if rect.isEmpty():
            return
        self._fit_mode = True
        self.view.resetTransform()
        self.view.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
        self._zoom_percent = self.view.transform().m11() * 100.0
        self._update_info()

    def _refit_after_resize(self) -> None:
        if self._fit_mode and not self.pixmap_item.pixmap().isNull():
            self.fit_to_window()

    def _update_info(self) -> None:
        if self.image.isNull():
            return
        mode = "原始数据 · 只读查看" if self.read_only else "只读查看 · 可另存副本"
        details = [
            mode,
            f"{self.image.width()} × {self.image.height()} px",
            self.format_name,
            _human_size(len(self.original_bytes)),
        ]
        if self.animated:
            frames = f"{self.frame_count} 帧" if self.frame_count > 1 else "动图"
            details.append(frames)
        details.append(f"{self._zoom_percent:.0f}%")
        self.info.setText("  ｜  ".join(details))
        self.zoom_label.setText(f"{self._zoom_percent:.0f}%")

    def supported_actions(self) -> set[str]:
        return {"copy", "save_as", "reload"} if self.loaded and not self.busy else set()

    def perform_edit(self, action: str) -> None:
        if action != "copy" or action not in self.supported_actions():
            return
        pixmap = self.pixmap_item.pixmap()
        if pixmap.isNull():
            return
        QGuiApplication.clipboard().setPixmap(pixmap)
        label = "当前帧" if self.animated else "图片"
        self.message.emit(f"已复制{label}到剪贴板。")

    def find_text(self, text: str) -> None:
        del text

    def save(self, target=None, overwrite_external: bool = False) -> None:
        if target is not None:
            suffix = Path(target).suffix.lower()
            valid_suffixes = _FORMAT_SUFFIXES.get(self.format_name, {self.path.suffix.lower()})
            if suffix not in valid_suffixes:
                choices = "、".join(sorted(valid_suffixes))
                raise ValueError(f"图片副本需保持原格式，请使用 {choices} 扩展名。")
        self.save_bytes(self.original_bytes, target, overwrite_external)
        self._update_info()

    def dispose(self) -> None:
        self._stop_movie()
        super().dispose()
