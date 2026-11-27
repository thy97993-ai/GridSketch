"""Qt transport for the versioned service; never imports layout engine classes."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from uuid import uuid4

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal
from services.svg_layout.contracts import make_request
from .files import REPO_ROOT
from grid_runtime.processes import engine_command


class LayoutTask(QObject):
    progress = Signal(str)
    progress_percent = Signal(int)
    succeeded = Signal(dict)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.process = QProcess(self)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.finished.connect(self._done)
        self.process.errorOccurred.connect(self._error)
        self._buffer = b""
        self._result = None
        self._failure = ""
        self._cancelled = False
        self._finished = False
        self.request_id = None
        self.directory = None

    def start(self, source_name=None, source_bytes=None, parameters=None):
        command = engine_command("svg-layout")
        args = command[1:]
        payload = None
        if source_bytes is None:
            args.append("--describe")
        else:
            request = make_request(source_name, source_bytes, parameters or {})
            self.request_id = request["request_id"]
            self.directory = REPO_ROOT / "temp/svg-layout" / str(uuid4())
            args.extend(["--output-dir", str(self.directory)])
            payload = json.dumps(request, ensure_ascii=False).encode("utf-8")
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        env.remove("GRIDSKETCH_SVG_LAYOUT_CONFIG")
        self.process.setProcessEnvironment(env)
        self.process.setWorkingDirectory(str(REPO_ROOT))
        if payload is not None:
            def send():
                self.process.write(payload)
                self.process.closeWriteChannel()
            self.process.started.connect(send)
        self.process.start(command[0], args)

    def _read(self):
        self._buffer += bytes(self.process.readAllStandardOutput())
        while b"\n" in self._buffer:
            line, self._buffer = self._buffer.split(b"\n", 1)
            if not line.strip():
                continue
            try:
                event = json.loads(line)
                if event["type"] == "progress":
                    self.progress.emit(event["message"])
                    self.progress_percent.emit(
                        max(0, min(100, int(event.get("percent", 0))))
                    )
                elif event["type"] == "result":
                    self._result = event
                elif event["type"] == "error":
                    self._failure = event["message"]
            except (ValueError, KeyError, TypeError):
                self._failure = "处理服务返回了无法识别的消息"

    def _error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._failure = "无法启动处理服务：" + self.process.errorString()
            self._done(-1, QProcess.ExitStatus.CrashExit)

    def _done(self, code, status):
        if self._finished:
            return
        self._finished = True
        self._read()
        if not self._cancelled:
            if code == 0 and self._result and not self._failure:
                if self.request_id and self._result.get("request_id") != self.request_id:
                    self.failed.emit("处理结果与当前请求不匹配")
                else:
                    self.succeeded.emit(self._result)
            else:
                detail = bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace")[-1500:]
                self.failed.emit(self._failure or detail or "处理服务异常退出")
        self.finished.emit()

    def cancel(self):
        self._cancelled = True
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.kill()

    def dispose(self):
        self.cancel()
        self.process.waitForFinished(3000)
