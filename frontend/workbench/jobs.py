"""Small background job wrapper; widgets receive results on the GUI thread."""
from __future__ import annotations

import threading
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot


class Cancelled(Exception):
    pass


class Signals(QObject):
    result = Signal(object)
    failed = Signal(str)
    finished = Signal()
    progress = Signal(str)


class Job(QRunnable):
    def __init__(self, function):
        super().__init__()
        self.function = function
        self.signals = Signals()
        self.cancelled = threading.Event()
        self.setAutoDelete(False)

    def check(self):
        if self.cancelled.is_set():
            raise Cancelled()

    @Slot()
    def run(self):
        try:
            value = self.function(self)
            self.check()
            self.signals.result.emit(value)
        except Cancelled:
            pass
        except Exception as error:
            if not self.cancelled.is_set():
                self.signals.failed.emit(str(error) or type(error).__name__)
        finally:
            self.signals.finished.emit()


def start_job(function):
    job = Job(function)
    return job
