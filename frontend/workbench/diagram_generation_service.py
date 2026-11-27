"""Independent Qt transport for the diagram-generation JSONL worker."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from services.diagram_generation.contracts import make_request

from .files import REPO_ROOT
from grid_runtime.processes import engine_command




class DiagramGenerationTask(QObject):
    """Run exactly one diagram-service request in an isolated process."""

    progress = Signal(str)
    succeeded = Signal(dict)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.process = QProcess(self)
        self.process.readyReadStandardOutput.connect(self._read_stdout)
        self.process.finished.connect(self._process_finished)
        self.process.errorOccurred.connect(self._process_error)
        self.request_id = ""
        self.request: dict = {}
        self._buffer = b""
        self._result: dict | None = None
        self._failure = ""
        self._cancelled = False
        self._finished = False

    def start(self, action: str, **fields) -> str:
        if self.process.state() != QProcess.ProcessState.NotRunning or self.request_id:
            raise RuntimeError("接线图服务任务不能重复启动")
        self.request = make_request(action, **fields)
        self.request_id = self.request["request_id"]
        command = engine_command("diagram")
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONIOENCODING", "utf-8")
        self.process.setProcessEnvironment(environment)
        self.process.setWorkingDirectory(str(REPO_ROOT))
        payload = json.dumps(self.request, ensure_ascii=False).encode("utf-8")

        def send_request() -> None:
            self.process.write(payload)
            self.process.closeWriteChannel()

        self.process.started.connect(send_request)
        self.process.start(command[0], command[1:])
        return self.request_id

    def _read_stdout(self) -> None:
        self._buffer += bytes(self.process.readAllStandardOutput())
        while b"\n" in self._buffer:
            line, self._buffer = self._buffer.split(b"\n", 1)
            self._consume_line(line)

    def _consume_line(self, line: bytes) -> None:
        if not line.strip():
            return
        try:
            event = json.loads(line.decode("utf-8"))
            event_type = event["type"]
            if event_type == "progress":
                self.progress.emit(str(event.get("message", "")))
            elif event_type == "result":
                self._result = event
            elif event_type == "error":
                self._failure = str(event.get("message") or "接线图服务返回错误")
            else:
                self._failure = "接线图服务返回了无法识别的消息"
        except (UnicodeError, ValueError, KeyError, TypeError):
            self._failure = "接线图服务返回了无法识别的消息"

    def _process_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._failure = "无法启动接线图生成服务：" + self.process.errorString()
            self._process_finished(-1, QProcess.ExitStatus.CrashExit)

    def _process_finished(self, code: int, status: QProcess.ExitStatus) -> None:
        del status
        if self._finished:
            return
        self._finished = True
        self._read_stdout()
        if self._buffer.strip():
            self._consume_line(self._buffer)
            self._buffer = b""
        if not self._cancelled:
            if code == 0 and self._result is not None and not self._failure:
                if self._result.get("request_id") == self.request_id:
                    self.succeeded.emit(self._result)
                else:
                    self.failed.emit("接线图服务结果与当前请求不匹配")
            else:
                detail = bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace")[-1500:]
                self.failed.emit(self._failure or detail or "接线图生成服务异常退出")
        self.finished.emit()

    def cancel(self) -> None:
        self._cancelled = True
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.kill()

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def dispose(self) -> None:
        self.cancel()
        self.process.waitForFinished(3000)
