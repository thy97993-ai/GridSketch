from __future__ import annotations

from collections.abc import Callable
import html
import json
import re
import uuid
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QByteArray, QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QScrollArea,
    QLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QInputDialog,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTextBrowser,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
)

from services.svg_edit.intent_contract import (
    PROVIDERS,
    ExplicitlyRejectedIntentError,
    InvalidIntentContractError,
    MissingConstraintsError,
    UnrecognizedIntentError,
    command_review_system_prompt,
    command_system_prompt,
    local_parse_command,
    parse_command_response,
    parse_command_review_response,
    parse_sse_event_line,
    validate_command,
)

from services.svg_edit.entity_resolution import EntityResolver, contextual_reference, command_references, map_command_references

from .llm_settings import LlmApiSettings, LlmSettingsError, load_llm_settings, validate_base_url
from .parameter_inputs import ParameterSpinBox


def resolve_successful_response(
    state: dict[str, object], raw: str
) -> tuple[str, str | None]:
    """Return only a complete answer and explain incomplete streams precisely."""
    content = "".join(str(item) for item in state.get("content", []))
    finish_reason = str(state.get("finish_reason", ""))
    if finish_reason == "length":
        limit = state.get("max_tokens")
        label = f"max_tokens={limit}" if limit else "max_tokens"
        return "", f"模型输出达到 {label} 上限，最终操作意图不完整，本次未执行"
    if finish_reason and finish_reason != "stop":
        return "", f"模型响应因 {finish_reason} 提前结束，最终操作意图未采用"
    if content:
        return content, None
    if state.get("sse_seen"):
        if state.get("reasoning_seen"):
            return "", "模型只返回了分析过程，没有返回最终 JSON 操作意图，本次未执行"
        return "", "模型流式响应没有返回最终 JSON 操作意图，本次未执行"
    try:
        data = json.loads(raw) if raw else {}
        return str(data["choices"][0]["message"]["content"]), None
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        return "", f"无法解析模型响应：{exc}"


class OpenAICompatibleClient(QObject):
    delta = Signal(str, str, str)
    finished = Signal(str, str, object)
    response_metadata = Signal(str, object)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.manager = QNetworkAccessManager(self)
        self._requests: dict[QNetworkReply, dict[str, object]] = {}

    def send(
        self,
        base_url: str,
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
        *,
        timeout_ms: int = 90_000,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        request_id = uuid.uuid4().hex
        endpoint = base_url.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint += "/chat/completions"
        request = QNetworkRequest(QUrl(endpoint))
        request.setHeader(QNetworkRequest.KnownHeaders.ContentTypeHeader, "application/json")
        request.setRawHeader(b"Authorization", QByteArray(f"Bearer {api_key}".encode("utf-8")))
        request.setRawHeader(b"Accept", b"text/event-stream")
        payload_data: dict[str, object] = {
            "model": model,
            "messages": messages,
            "stream": True,
        }
        if temperature is not None:
            payload_data["temperature"] = temperature
        if max_tokens is not None:
            payload_data["max_tokens"] = max_tokens
        payload = json.dumps(payload_data, ensure_ascii=False).encode("utf-8")
        reply = self.manager.post(request, QByteArray(payload))
        timer = QTimer(reply)
        timer.setSingleShot(True)
        self._requests[reply] = {
            "id": request_id,
            "buffer": b"",
            "raw": b"",
            "content": [],
            "sse_seen": False,
            "reasoning_seen": False,
            "done": False,
            "finish_reason": "",
            "max_tokens": max_tokens,
            "timed_out": False,
            "timeout_ms": timeout_ms,
            "timer": timer,
        }
        timer.timeout.connect(lambda reply=reply: self._timeout(reply))
        reply.readyRead.connect(lambda reply=reply: self._read_stream(reply))
        reply.finished.connect(lambda reply=reply: self._complete(reply))
        timer.start(timeout_ms)
        return request_id

    def _timeout(self, reply: QNetworkReply) -> None:
        state = self._requests.get(reply)
        if state is None:
            return
        state["timed_out"] = True
        if reply.isRunning():
            reply.abort()

    def cancel_all(self) -> None:
        """Abort every in-flight reply without emitting a usable completion."""
        replies = list(self._requests)
        self._requests.clear()
        for reply in replies:
            if reply.isRunning():
                reply.abort()
            reply.deleteLater()

    def _read_stream(self, reply: QNetworkReply) -> None:
        state = self._requests.get(reply)
        if state is None:
            return
        chunk = bytes(reply.readAll())
        state["raw"] = bytes(state["raw"]) + chunk
        buffer = bytes(state["buffer"]) + chunk
        lines = buffer.split(b"\n")
        state["buffer"] = lines.pop()
        for raw_line in lines:
            self._consume_line(state, raw_line.decode("utf-8", errors="replace"))

    def _consume_line(self, state: dict[str, object], line: str) -> None:
        try:
            event = parse_sse_event_line(line)
        except (json.JSONDecodeError, TypeError):
            return
        if event["sse"]:
            state["sse_seen"] = True
        if event["done"]:
            state["done"] = True
        if event["finish_reason"]:
            state["finish_reason"] = event["finish_reason"]
        content = str(event["content"])
        reasoning = str(event["reasoning"])
        request_id = str(state["id"])
        if reasoning:
            state["reasoning_seen"] = True
            self.delta.emit(request_id, reasoning, "reasoning")
        if content:
            state["content"].append(content)
            self.delta.emit(request_id, content, "content")

    def _complete(self, reply: QNetworkReply) -> None:
        state = self._requests.get(reply)
        if state is None:
            reply.deleteLater()
            return
        self._read_stream(reply)
        state = self._requests.pop(reply)
        timer = state.get("timer")
        if isinstance(timer, QTimer):
            timer.stop()
        if state["buffer"]:
            self._consume_line(state, bytes(state["buffer"]).decode("utf-8", errors="replace"))
        request_id = str(state["id"])
        raw = bytes(state["raw"]).decode("utf-8", errors="replace")
        error: str | None = None
        content = ""
        if state.get("timed_out"):
            seconds = int(state.get("timeout_ms", 0)) / 1000
            error = f"模型请求超时（{seconds:g} 秒）"
        elif reply.error() != QNetworkReply.NetworkError.NoError:
            try:
                data = json.loads(raw) if raw else {}
                detail = data.get("error", {}).get("message") if isinstance(data, dict) else None
                error = detail or reply.errorString()
            except json.JSONDecodeError:
                error = reply.errorString()
        else:
            content, error = resolve_successful_response(state, raw)
        self.response_metadata.emit(request_id, {
            "finish_reason": state.get("finish_reason", ""),
            "max_tokens": state.get("max_tokens"),
            "http_status": reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute),
        })
        reply.deleteLater()
        self.finished.emit(request_id, content, error)


class ChatInput(QTextEdit):
    send_requested = Signal()

    def keyPressEvent(self, event):
        if event.key() in {Qt.Key.Key_Return, Qt.Key.Key_Enter} and event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.send_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class EditAssistantPanel(QFrame):
    command_submitted = Signal(str)
    busy_changed = Signal(bool)

    def __init__(self, parent=None, *, config_path=None):
        super().__init__(parent)
        self.setObjectName("EditAssistantPanel")
        self.setMinimumWidth(350)
        self.client = OpenAICompatibleClient(self)
        self.client.delta.connect(self._on_delta)
        self.client.finished.connect(self._on_finished)
        self.client.response_metadata.connect(self._record_response_metadata)
        self._diagnostics: dict[str, dict] = {}
        self._diagnostic_secrets: list[str] = []
        self.history: list[dict[str, str]] = []
        self.engineering_context: dict[str, object] = {}
        self._object_records: list[dict] | None = None
        self._entity_resolver: EntityResolver | None = None
        self._command_text = ""
        self._intent_callbacks: dict[
            str,
            tuple[
                Callable[[dict[str, object] | None, str | None], None],
                dict[str, object] | None,
            ],
        ] = {}
        self._command_requests: dict[str, dict[str, object] | None] = {}
        self._command_handler: Callable[[dict[str, object] | None, str | None], None] | None = None
        self._active_stream_id = ""
        self._last_stream_kind = ""
        self._edit_enabled = True
        self._busy = False
        self._llm_consent_confirmed = False
        self._settings_error = ""
        try:
            self.llm_settings = load_llm_settings(config_path)
        except LlmSettingsError as exc:
            self.llm_settings = None
            self._settings_error = str(exc)
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.content_scroll = QScrollArea()
        self.content_scroll.setWidgetResizable(True)
        self.content_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.content_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.content_body = QFrame()
        layout = QVBoxLayout(self.content_body)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.content_scroll.setWidget(self.content_body)
        self.composer_splitter = QSplitter(Qt.Orientation.Vertical)
        self.composer_splitter.setChildrenCollapsible(False)
        self.composer_splitter.setHandleWidth(8)
        self.content_scroll.setMinimumHeight(80)
        self.composer_splitter.addWidget(self.content_scroll)
        outer.addWidget(self.composer_splitter, 1)
        layout.setContentsMargins(10, 10, 10, 10)
        title = QLabel("AI 工程助手")
        title.setObjectName("title")
        layout.addWidget(title)
        self.use_llm = QCheckBox("使用大模型解析")
        self.use_llm.setToolTip("开启后会向配置的外部服务发送提示内容，并消耗 API 额度")
        layout.addWidget(self.use_llm)
        self.usage_notice = QLabel("默认使用本地规则。开启大模型后会调用外部 API，并消耗配置账户的额度。")
        self.usage_notice.setWordWrap(True)
        self.usage_notice.setObjectName("aiNote")
        layout.addWidget(self.usage_notice)
        self.config_toggle = QToolButton()
        self.config_toggle.setText("模型配置 ▸")
        self.config_toggle.setCheckable(True)
        layout.addWidget(self.config_toggle)
        self.config_panel = QFrame()
        config_layout = QVBoxLayout(self.config_panel)
        config_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.config_panel)
        self.config_panel.hide()
        def toggle_config(expanded):
            self.config_panel.setVisible(expanded)
            self.config_toggle.setText("模型配置 ▾" if expanded else "模型配置 ▸")
        self.config_toggle.toggled.connect(toggle_config)
        row = QHBoxLayout()
        self.provider = QComboBox()
        self.provider.addItems(PROVIDERS)
        self.model = QComboBox()
        self.model.setEditable(True)
        row.addWidget(self.provider, 1)
        row.addWidget(self.model, 1)
        config_layout.addLayout(row)
        self.base_url = QLineEdit()
        self.base_url.setPlaceholderText("OpenAI 兼容 Base URL（可编辑）")
        self.api_key = QLineEdit()
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key.setPlaceholderText("可选：临时 API Key（留空则读取下方文件）")
        self.api_key_file = QLineEdit()
        self.api_key_file.setPlaceholderText("相对于 llm_api.json 的 API Key 文件")
        config_layout.addWidget(self.base_url)
        config_layout.addWidget(self.api_key)
        config_layout.addWidget(self.api_key_file)
        token_row = QHBoxLayout()
        token_label = QLabel("最大输出 Token")
        self.max_tokens_input = ParameterSpinBox()
        self.max_tokens_input.setRange(256, 262_144)
        self.max_tokens_input.setSingleStep(256)
        self.max_tokens_input.setValue(32_768)
        self.max_tokens_input.setSuffix(" tokens")
        self.max_tokens_input.setToolTip(
            "模型分析和最终 JSON 共用此输出上限；默认 32768，最多可设为 262144 tokens"
        )
        token_row.addWidget(token_label)
        token_row.addWidget(self.max_tokens_input, 1)
        config_layout.addLayout(token_row)
        self.transcript = QTextBrowser()
        self.transcript.setOpenExternalLinks(True)
        self.text_splitter = QSplitter(Qt.Orientation.Vertical)
        self.text_splitter.setObjectName("assistantTextSplitter")
        self.text_splitter.setHandleWidth(8)
        self.text_splitter.setChildrenCollapsible(False)
        self.text_splitter.setStyleSheet("QSplitter#assistantTextSplitter::handle {background: #c5d8df; border-radius: 3px;}")
        self.transcript.setMinimumHeight(140)
        self.text_splitter.addWidget(self.transcript)
        self.stream_toggle = QToolButton()
        self.stream_toggle.setText("模型响应详情（调试） ▸")
        self.stream_toggle.setCheckable(True)
        self.stream_toggle.setChecked(False)
        self.stream_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.stream_view = QTextBrowser()
        self.stream_view.setVisible(False)
        self.stream_view.setMinimumHeight(70)
        self.stream_view.setPlaceholderText("模型开始响应后将在这里逐字显示；可点击标题折叠。")
        layout.addWidget(self.stream_toggle)
        self.text_splitter.addWidget(self.stream_view)
        self.stream_view.hide()
        self.details_button = QPushButton("查看请求记录…")
        self.details_button.clicked.connect(self._show_request_details)
        layout.addWidget(self.details_button)
        self.feedback_card = QFrame()
        self.feedback_card.setObjectName("commandFeedback")
        feedback_layout = QVBoxLayout(self.feedback_card)
        feedback_layout.setContentsMargins(10, 8, 10, 8)
        self.feedback_title = QLabel()
        self.feedback_text = QLabel()
        self.feedback_text.setWordWrap(True)
        self.feedback_text.setTextFormat(Qt.TextFormat.PlainText)
        self.feedback_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        feedback_layout.addWidget(self.feedback_title)
        feedback_layout.addWidget(self.feedback_text)
        actions = QHBoxLayout()
        self.feedback_details = QToolButton()
        self.feedback_details.setText("查看完整说明")
        self.feedback_details.clicked.connect(self._show_feedback_details)
        self.restore_command = QToolButton()
        self.restore_command.setText("恢复本次指令")
        self.restore_command.clicked.connect(self._restore_command)
        actions.addWidget(self.feedback_details)
        actions.addWidget(self.restore_command)
        actions.addStretch()
        feedback_layout.addLayout(actions)
        layout.addWidget(self.feedback_card)
        self.feedback_card.hide()
        self.input = ChatInput()
        self.input.setPlaceholderText(
            "输入问题或增删设备指令；Enter 换行，Shift+Enter 发送\n"
            "例：删除站房001002；或：新增五间隔站房，分别连接站房A/B/C、一个用户和一个备用"
        )
        self.input.setMinimumHeight(120)
        self.text_splitter.setSizes([320, 140])
        self.text_splitter.setMinimumHeight(140)
        layout.addWidget(self.text_splitter, 1)
        for index in range(1, self.text_splitter.count()):
            self.text_splitter.handle(index).setToolTip("上下拖动，调整文本区域高度")
        bottom = QHBoxLayout()
        note = QLabel("AI 解析增删/沟通意图；本地事务生成 SVG 并校验拓扑")
        note.setWordWrap(True)
        note.setObjectName("aiNote")
        self.send_button = QPushButton("发送")
        self.stop_button = QPushButton("停止")
        self.composer = QFrame()
        composer_layout = QVBoxLayout(self.composer)
        composer_layout.setContentsMargins(10, 0, 10, 10)
        composer_layout.addWidget(self.input, 1)
        composer_layout.addWidget(note)
        bottom.addStretch()
        bottom.addWidget(self.stop_button)
        bottom.addWidget(self.send_button)
        composer_layout.addLayout(bottom)
        self.composer_splitter.addWidget(self.composer)
        self.composer_splitter.setStretchFactor(0, 1)
        self.composer_splitter.setStretchFactor(1, 0)
        self.composer_splitter.setSizes([600, 210])
        self.composer_splitter.handle(1).setToolTip("上下拖动，调整固定输入区高度")
        self.provider.currentTextChanged.connect(self._provider_changed)
        self.send_button.clicked.connect(self.send_chat)
        self.input.send_requested.connect(self.send_chat)
        self.stop_button.clicked.connect(self.cancel_pending)
        self.stream_toggle.toggled.connect(self._toggle_stream)
        self._apply_packaged_settings()
        self.use_llm.toggled.connect(self._llm_toggled)
        self._sync_edit_controls()

    def _apply_packaged_settings(self) -> None:
        settings = self.llm_settings
        if settings is None:
            self._provider_changed(self.provider.currentText())
            self.api_key_file.setText("")
            self.usage_notice.setText(
                "大模型配置不可用，当前只能使用本地规则：" + self._settings_error
            )
            return
        provider = settings.provider if settings.provider in PROVIDERS else "自定义 OpenAI 兼容"
        self.provider.setCurrentText(provider)
        self._provider_changed(provider)
        self.base_url.setText(settings.base_url)
        self.model.setEditText(settings.model)
        self.api_key_file.setText(settings.api_key_file)
        self.max_tokens_input.setValue(settings.max_tokens or 32_768)
        # A packaged credential must never opt the user into a billed request.
        self.use_llm.setChecked(False)

    def _llm_toggled(self, checked: bool) -> None:
        if checked:
            if not self._confirm_llm_usage():
                self.use_llm.blockSignals(True)
                self.use_llm.setChecked(False)
                self.use_llm.blockSignals(False)
                self._llm_consent_confirmed = False
                return
            self._append("assistant", "大模型解析已开启；后续发送会调用外部 API 并消耗额度。")
        else:
            self._llm_consent_confirmed = False
            self.cancel_pending()
            if hasattr(self, "transcript"):
                self._append("assistant", "大模型解析已关闭，后续仅使用本地规则。")
        self._sync_edit_controls()

    def _confirm_llm_usage(self) -> bool:
        if self._llm_consent_confirmed:
            return True
        answer = QMessageBox.question(
            self,
            "启用大模型解析",
            "在线解析需要你自行配置服务地址、模型和 API 密钥；程序不提供共享密钥。\n\n"
            "启用后，程序会把当前指令、必要的工程摘要和近期对话发送到配置的外部大模型接口，并消耗 API 额度。\n\n是否继续启用？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        self._llm_consent_confirmed = answer == QMessageBox.StandardButton.Yes
        return self._llm_consent_confirmed

    def _provider_changed(self, name: str) -> None:
        config = PROVIDERS[name]
        current = self.model.currentText()
        self.model.clear()
        self.model.addItems(config["models"])
        if current and name == "自定义 OpenAI 兼容":
            self.model.setEditText(current)
        self.base_url.setText(config["base_url"])

    def _show_feedback(self, content: str, state: str = "info") -> None:
        titles = {"info": "处理提示", "running": "正在处理指令…",
                  "warning": "需要补充或调整指令", "error": "本次操作未完成",
                  "success": "编辑已完成", "cancelled": "已取消"}
        colors = {"info": ("#edf5ff", "#2463a6"), "running": ("#edf5ff", "#2463a6"),
                  "warning": ("#fff4dc", "#995700"), "error": ("#fff0ef", "#b42318"),
                  "success": ("#eaf7ef", "#237443"), "cancelled": ("#eef1f4", "#475569")}
        background, foreground = colors[state]
        self._feedback_message = content
        self.feedback_card.setProperty("state", state)
        self.feedback_card.setStyleSheet(
            f"QFrame#commandFeedback {{background:{background}; border:1px solid {foreground};"
            f"border-left:5px solid {foreground}; border-radius:5px;}}"
            f"QFrame#commandFeedback QLabel {{color:{foreground}; background:transparent; border:none;}}")
        self.feedback_title.setText(titles[state])
        self.feedback_title.setStyleSheet("font-weight:700; font-size:15px;")
        self.feedback_text.setText(content if len(content) <= 90 else content[:90] + "…")
        self.feedback_details.setVisible(len(content) > 90)
        self.restore_command.setVisible(state in {"warning", "error", "cancelled"} and bool(self._command_text))
        self.feedback_card.show()

    def _show_feedback_details(self) -> None:
        box = QMessageBox(self)
        box.setWindowTitle(self.feedback_title.text())
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(self._feedback_message)
        box.exec()

    def _restore_command(self) -> None:
        if self.input.toPlainText().strip():
            answer = QMessageBox.question(self, "恢复指令", "替换输入框中当前的内容？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel)
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.input.setPlainText(self._command_text)
        self.input.setFocus()

    def _append(self, role: str, content: str, *, state: str = "info") -> None:
        label = "你" if role == "user" else "AI"
        safe = html.escape(content).replace("\n", "<br>")
        self.transcript.append(f"<p><b>{label}</b><br>{safe}</p>")
        if role == "assistant":
            self._show_feedback(content, state)

    def _configuration(self) -> tuple[str, str, str, int, float | None, int | None]:
        if not self.use_llm.isChecked():
            raise ValueError("大模型解析未开启")
        if not self._confirm_llm_usage():
            self.use_llm.blockSignals(True)
            self.use_llm.setChecked(False)
            self.use_llm.blockSignals(False)
            raise ValueError("已取消启用大模型解析，本次未调用外部接口")
        if self.llm_settings is None:
            raise ValueError("大模型配置不可用：" + self._settings_error)
        base_url = self.base_url.text().strip()
        model = self.model.currentText().strip()
        if not base_url or not model:
            raise ValueError("请先填写 Base URL 和模型名")
        try:
            base_url = validate_base_url(base_url)
        except LlmSettingsError as exc:
            raise ValueError(str(exc)) from exc
        key = self.api_key.text().strip()
        if not key:
            try:
                key = self.llm_settings.read_api_key(self.api_key_file.text())
            except LlmSettingsError as exc:
                raise ValueError(str(exc)) from exc
        return (
            base_url,
            key,
            model,
            self.llm_settings.request_timeout_ms,
            self.llm_settings.temperature,
            self.max_tokens_input.value(),
        )

    def _send_model(self, messages: list[dict[str, str]]) -> str:
        base_url, key, model, timeout_ms, temperature, max_tokens = self._configuration()
        request_id = self.client.send(
            base_url,
            key,
            model,
            messages,
            timeout_ms=timeout_ms,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        self._diagnostic_secrets.append(key)
        self._diagnostics[request_id] = {
            "request_id": request_id, "started_at": datetime.now().isoformat(timespec="seconds"),
            "model": model, "max_tokens": max_tokens, "messages": messages,
            "status": "running", "reasoning": "", "content": "",
        }
        self._save_request_record(request_id)
        return request_id

    def _record_response_metadata(self, request_id: str, metadata: dict) -> None:
        if request_id in self._diagnostics:
            self._diagnostics[request_id].update(metadata)

    def _record_text(self, request_id: str) -> str:
        record = self._diagnostics.get(request_id, {})
        text = json.dumps(record, ensure_ascii=False, indent=2)
        for secret in self._diagnostic_secrets:
            if secret:
                text = text.replace(secret, "[REDACTED]")
        return text

    def _save_request_record(self, request_id: str) -> None:
        if self.llm_settings is None:
            return
        path = self.llm_settings.config_path.parent.parent / "logs" / "llm" / f"{request_id}.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(self._record_text(request_id), encoding="utf-8")
        except OSError as exc:
            self._append("assistant", f"请求记录保存失败，可在查看请求记录窗口中导出：{exc}")

    def _show_request_details(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("模型请求记录")
        dialog.resize(850, 620)
        layout = QVBoxLayout(dialog)
        selector = QComboBox()
        for request_id, record in reversed(list(self._diagnostics.items())):
            selector.addItem(f"{record.get('started_at', '')} · {record.get('status', '')} · {request_id[:8]}", request_id)
        layout.addWidget(selector)
        view = QTextBrowser()
        layout.addWidget(view, 1)
        snapshot = {"request_id": None, "text": None}
        def refresh():
            request_id = selector.currentData()
            if request_id:
                text = self._record_text(request_id)
            else:
                text = "暂无请求记录。更新前的请求无法追溯；请重新发送一次指令。"
            if snapshot == {"request_id": request_id, "text": text}:
                return
            view.setPlainText(text)
            snapshot.update(request_id=request_id, text=text)
        selector.currentIndexChanged.connect(refresh)
        refresh()
        refresh_button = QPushButton("刷新记录")
        refresh_button.setObjectName("refreshRequestRecord")
        refresh_button.clicked.connect(refresh)
        layout.addWidget(refresh_button)
        layout.addWidget(QLabel("当前显示记录快照；生成过程中可点击刷新，阅读和选择文字时不会自动更新。"))
        export = QPushButton("导出当前记录…")
        layout.addWidget(export)
        def save():
            request_id = selector.currentData()
            if not request_id:
                return
            path, _ = QFileDialog.getSaveFileName(dialog, "导出请求记录", f"{request_id}.json", "JSON (*.json)")
            if path:
                try:
                    Path(path).write_text(self._record_text(request_id), encoding="utf-8")
                except OSError as exc:
                    QMessageBox.warning(dialog, "导出失败", str(exc))
        export.clicked.connect(save)
        dialog.exec()

    def send_chat(self) -> None:
        if not self._edit_enabled or self._busy or getattr(self, "_execution_busy", False):
            return
        content = self.input.toPlainText().strip()
        if not content:
            return
        self.input.clear()
        self._show_feedback("正在解析对象和连接要求，请稍候。", "running")
        self._set_busy(True)
        try:
            self._process_chat(content)
        finally:
            self._set_busy(bool(self._command_requests or self._intent_callbacks))

    def _process_chat(self, content: str) -> None:
        self._append("user", content)
        self.history.append({"role": "user", "content": content})
        self.command_submitted.emit(content)
        self._command_text = content
        local_candidate: dict[str, object] | None = None
        local_problem: Exception | None = None
        try:
            candidate = local_parse_command(content)
            if candidate.get("action") != "chat":
                local_candidate = validate_command(candidate)
        except (ExplicitlyRejectedIntentError, InvalidIntentContractError) as exc:
            self._append("assistant", str(exc), state="warning" if isinstance(exc, MissingConstraintsError) else "error")
            if self._command_handler is not None:
                self._command_handler(None, str(exc))
            return
        except (MissingConstraintsError, UnrecognizedIntentError) as exc:
            local_problem = exc
        request_context = self._request_context(content, local_candidate)
        if local_candidate:
            local_candidate = self._resolve_existing_references(local_candidate, content, interactive=False)
        if not self.use_llm.isChecked():
            if local_candidate is not None and self._command_handler is not None:
                self._append(
                    "assistant",
                    "大模型解析已关闭：该指令已被本地规则明确识别，将交给本地拓扑事务并继续显示确认对话框。",
                )
                try:
                    resolved = self._resolve_existing_references(local_candidate, content, interactive=True)
                    self._command_handler(resolved, None)
                except MissingConstraintsError as exc:
                    self._append("assistant", str(exc), state="warning" if isinstance(exc, MissingConstraintsError) else "error")
            else:
                detail = f"；本地解析：{local_problem}" if local_problem else ""
                self._append("assistant", "大模型解析已关闭，本地规则无法完成该请求" + detail, state="warning")
            return
        if local_candidate is not None:
            system_content = command_review_system_prompt(
                request_context, local_candidate
            )
            self._append("assistant", "本地规则已生成统一操作候选，正在由大模型复核后再决定是否更新画布。")
        else:
            system_content = command_system_prompt(request_context)
            self._append("assistant", "正在识别指令中的对象与连接关系…")
            if local_problem:
                self._append("assistant", f"本地规则无法完整解析，正在由大模型识别新增、删除或沟通意图：{local_problem}")
        messages = [
            {"role": "system", "content": system_content},
            *self.history[-19:],
        ]
        try:
            request_id = self._send_model(messages)
        except ValueError as exc:
            self._append("assistant", f"未调用大模型：{exc}", state="error")
            if self._command_handler is not None:
                self._command_handler(None, str(exc))
            return
        self._start_stream(request_id)
        self._command_requests[request_id] = local_candidate
        self._set_busy(True)

    def set_command_handler(
        self,
        handler: Callable[[dict[str, object] | None, str | None], None] | None,
    ) -> None:
        self._command_handler = handler

    def report_execution(self, message: str, *, state: str = "info") -> None:
        self._append("assistant", message, state=state)

    def set_engineering_context(self, context: dict[str, object]) -> None:
        self.engineering_context = context

    def set_object_records(self, records: list[dict]) -> None:
        """Build one local catalog per document revision; never send it in full."""
        self._object_records = records
        self._entity_resolver = EntityResolver(records)

    def _lookup_reference(self, query: str, text: str = "") -> dict:
        reference = contextual_reference(query, text)
        selected = self.engineering_context.get("selected") or {}
        result = self._entity_resolver.resolve(reference, selected_uid=selected.get("uid"))
        result["query"] = query
        result["reference"] = reference
        return result

    def _resolve_existing_references(self, command: dict, text: str, *, interactive: bool) -> dict:
        if self._entity_resolver is None:
            return command
        chosen = {}
        def resolve(query):
            if query in chosen:
                return chosen[query]
            result = self._lookup_reference(query, text)
            if result["status"] == "unique":
                chosen[query] = result["matches"][0]["uid"]
                return chosen[query]
            if not interactive:
                return query
            candidates = result["matches"]
            if candidates:
                labels = [f'{item["name"]} · {item["kind"]} · {item["uid"]}' for item in candidates]
                label, accepted = QInputDialog.getItem(
                    self, "选择目标对象", f'“{query}”尚不能唯一定位，请选择实际目标（共 {result["count"]} 个候选，显示前 {len(labels)} 个）：', labels, 0, False)
                if accepted:
                    chosen[query] = candidates[labels.index(label)]["uid"]
                    return chosen[query]
            raise MissingConstraintsError([f'“{query}”的具体目标：请提供名称、所属对象或先在图中选择；当前尚未解析，不代表对象不存在'])
        return map_command_references(command, resolve)

    def _request_context(self, text: str, candidate: dict | None) -> dict:
        context = dict(self.engineering_context)
        if self._entity_resolver is None:
            return context
        # Local candidate references retain complete noun phrases. For an
        # unparsed command, provide nearby evidence; the LLM can supply fuller
        # descriptions which will go through this same resolver afterwards.
        mentions = command_references(candidate) if candidate else list(dict.fromkeys(re.findall(
            r"(?:站房|厂站|用户|母线|负荷开关|开关|断路器|刀闸|配变)[A-Za-z0-9]+"
            r"|(?:TMP|LINE|SUB)[A-Za-z0-9_]+", text)))
        context["object_matches"] = [self._lookup_reference(mention, text) for mention in mentions[:40]]
        context["object_matches_truncated"] = len(mentions) > 40
        return context

    @property
    def is_busy(self) -> bool:
        return self._busy

    def set_edit_enabled(self, enabled: bool) -> None:
        """Enable editing submissions for the active editable document mode."""
        enabled = bool(enabled)
        if self._edit_enabled == enabled:
            return
        self._edit_enabled = enabled
        if not enabled:
            self.cancel_pending()
        self._sync_edit_controls()

    def cancel_pending(self) -> None:
        """Cancel requests and make every late network result non-actionable."""
        for request_id in (*self._command_requests, *self._intent_callbacks):
            if request_id in self._diagnostics:
                self._diagnostics[request_id]["status"] = "cancelled"
                self._save_request_record(request_id)
        had_pending = bool(self._command_requests or self._intent_callbacks)
        self._command_requests.clear()
        self._intent_callbacks.clear()
        self._active_stream_id = ""
        self._last_stream_kind = ""
        self.client.cancel_all()
        if had_pending:
            self._show_feedback("本次模型请求已停止，可以修改指令后重新发送。", "cancelled")
            suffix = "▾" if self.stream_toggle.isChecked() else "▸"
            self.stream_toggle.setText(f"模型输出（已取消） {suffix}")
        self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        busy = bool(busy)
        if self._busy != busy:
            self._busy = busy
            self.busy_changed.emit(busy)
        self._sync_edit_controls()

    def set_execution_busy(self, busy: bool, *, message: str | None = None) -> None:
        """Backend execution is separate from a cancellable model request."""
        was_busy = getattr(self, "_execution_busy", False)
        self._execution_busy = bool(busy)
        if busy and not was_busy:
            self._show_feedback(message or "正在更新图形并校验连接关系，请稍候。", "running")
            if message:
                self.feedback_title.setText(message)
        elif not busy and was_busy and not self._busy and self.feedback_card.property("state") == "running":
            self._show_feedback("操作已结束，可以继续输入指令。", "info")
        self._sync_edit_controls()

    def _sync_edit_controls(self) -> None:
        working = self._busy or getattr(self, "_execution_busy", False)
        active = self._edit_enabled and not working
        self.input.setEnabled(active)
        self.send_button.setEnabled(active)
        self.send_button.setText("处理中…" if working else "发送")
        self.stop_button.setEnabled(self._busy)
        for widget in (
            self.use_llm,
            self.provider,
            self.model,
            self.base_url,
            self.api_key,
            self.api_key_file,
            self.max_tokens_input,
        ):
            widget.setEnabled(not self._busy)

    def interpret_insertion(
        self,
        prompt: str,
        context: dict[str, object],
        callback: Callable[[dict[str, object] | None, str | None], None],
    ) -> None:
        if not self._edit_enabled:
            callback(None, "当前文档处于查看模式，未提交编辑请求。")
            return
        if self._busy:
            callback(None, "AI 工程助手正在处理上一项请求，请稍后重试。")
            return
        self._append("user", f"[新增图元] {prompt}")
        local_candidate: dict[str, object] | None = None
        local_problem: Exception | None = None
        try:
            candidate = local_parse_command(prompt)
            if candidate.get("action") in {"chat", "delete"}:
                raise UnrecognizedIntentError("新增图元入口仅接受新增操作。")
            local_candidate = validate_command(candidate)
        except (ExplicitlyRejectedIntentError, InvalidIntentContractError) as exc:
            self._append("assistant", str(exc), state="warning" if isinstance(exc, MissingConstraintsError) else "error")
            callback(None, str(exc))
            return
        except (MissingConstraintsError, UnrecognizedIntentError) as exc:
            local_problem = exc
        if not self.use_llm.isChecked():
            if local_candidate is not None:
                self._append("assistant", "大模型解析已关闭：已使用本地规则解析结果，准备交给拓扑事务执行。")
                callback(local_candidate, None)
            elif isinstance(local_problem, MissingConstraintsError):
                self._append("assistant", str(local_problem), state="warning")
                callback(None, str(local_problem))
            else:
                callback(None, f"大模型解析已关闭，本地规则无法完整理解该需求：{local_problem}")
            return
        if local_candidate is not None:
            system_prompt = command_review_system_prompt(context, local_candidate)
            self._append("assistant", "本地规则已生成候选意图，正在交给大模型逐项复核；审核通过后才会更新图。")
        else:
            system_prompt = command_system_prompt(context)
            if local_problem:
                self._append("assistant", f"本地规则未能完整解析，正在由大模型补全：{local_problem}")
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        try:
            request_id = self._send_model(messages)
        except ValueError as exc:
            self._append("assistant", f"未调用大模型：{exc}", state="error")
            callback(None, str(exc))
            return
        self._start_stream(request_id)
        self._intent_callbacks[request_id] = (callback, local_candidate)
        self._set_busy(True)

    def _start_stream(self, request_id: str) -> None:
        self._diagnostics.setdefault(request_id, {"status": "running", "reasoning": "", "content": ""})
        self._active_stream_id = request_id
        self._last_stream_kind = ""
        self.stream_view.clear()
        suffix = "▾" if self.stream_toggle.isChecked() else "▸"
        self.stream_toggle.setText(f"模型响应详情（生成中） {suffix}")

    def _toggle_stream(self, expanded: bool) -> None:
        self.stream_view.setVisible(expanded)
        suffix = "▾" if expanded else "▸"
        base = self.stream_toggle.text().rsplit(" ", 1)[0]
        self.stream_toggle.setText(f"{base} {suffix}")

    def _on_delta(self, request_id: str, content: str, kind: str) -> None:
        if request_id != self._active_stream_id:
            return
        if kind in {"reasoning", "content"}:
            record = self._diagnostics[request_id]
            record[kind] = record.get(kind, "") + content
        if kind != self._last_stream_kind:
            heading = "\n【模型分析】\n" if kind == "reasoning" else "\n【模型输出】\n"
            self.stream_view.insertPlainText(heading)
            self._last_stream_kind = kind
        self.stream_view.insertPlainText(content)
        bar = self.stream_view.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _on_finished(self, request_id: str, content: str, error: object) -> None:
        is_command = request_id in self._command_requests
        is_insertion = request_id in self._intent_callbacks
        if not is_command and not is_insertion:
            return
        record = self._diagnostics.setdefault(request_id, {})
        record.update(status="failed" if error else "completed", error=str(error) if error else None)
        if content and not record.get("content"):
            record["content"] = content
        self._save_request_record(request_id)
        if request_id == self._active_stream_id:
            suffix = "▾" if self.stream_toggle.isChecked() else "▸"
            state_label = "失败，可查看请求记录" if error else "已完成"
            self.stream_toggle.setText(f"模型响应详情（{state_label}） {suffix}")
            self._active_stream_id = ""
        if is_command:
            local_candidate = self._command_requests.pop(request_id)
            self._set_busy(bool(self._command_requests or self._intent_callbacks))
            self._finish_command_request(content, error, local_candidate)
            return
        callback_entry = self._intent_callbacks.pop(request_id, None)
        if callback_entry is None:
            return
        self._set_busy(bool(self._command_requests or self._intent_callbacks))
        callback, local_candidate = callback_entry
        self._finish_insertion_request(content, error, callback, local_candidate)

    def _finish_command_request(
        self,
        content: str,
        error: object,
        local_candidate: dict[str, object] | None,
    ) -> None:
        if error:
            self._append("assistant", f"模型请求失败，未更新图：{error}", state="error")
            if self._command_handler is not None:
                self._command_handler(None, f"模型请求失败：{error}")
            return
        try:
            if local_candidate is not None:
                command, decision, issues = parse_command_review_response(
                    content, local_candidate
                )
                if decision == "accept":
                    self._append("assistant", "大模型审核通过统一操作意图；现在交给本地确定性事务处理。")
                else:
                    detail = "；".join(issues) if issues else "模型修正了本地候选"
                    self._append("assistant", f"大模型已修正操作意图：{detail}。")
            else:
                command = parse_command_response(content)
            if command["action"] == "chat":
                message = str(command.get("message", "")).strip()
                if not message:
                    raise ValueError("纯沟通响应缺少 message")
                self.history.append({"role": "assistant", "content": message})
                self._append("assistant", message)
            elif self._command_handler is None:
                self._append("assistant", "已识别编辑意图，但主窗口未注册执行器，因此没有修改 SVG。")
            else:
                self._command_handler(self._resolve_existing_references(command, self._command_text, interactive=True), None)
        except MissingConstraintsError as exc:
            self._append("assistant", str(exc), state="warning" if isinstance(exc, MissingConstraintsError) else "error")
            if self._command_handler is not None:
                self._command_handler(None, str(exc))
        except (ValueError, json.JSONDecodeError) as exc:
            message = f"模型统一意图格式无效，为避免误改 SVG，本次未执行：{exc}"
            self._append("assistant", message, state="error")
            if self._command_handler is not None:
                self._command_handler(None, message)

    def _finish_insertion_request(
        self,
        content: str,
        error: object,
        callback: Callable[[dict[str, object] | None, str | None], None],
        local_candidate: dict[str, object] | None,
    ) -> None:
        if error:
            self._append("assistant", f"模型请求失败，未更新图：{error}", state="error")
            callback(None, f"模型请求失败：{error}")
            return
        try:
            if local_candidate is not None:
                intent, decision, issues = parse_command_review_response(content, local_candidate)
                if decision == "accept":
                    self._append("assistant", "大模型审核通过本地解析结果；现在交给本地拓扑事务生成并校验 SVG。")
                else:
                    detail = "；".join(issues) if issues else "模型发现候选意图与原需求不一致"
                    self._append("assistant", f"大模型已修正本地解析：{detail}。现在交给本地拓扑事务执行。")
            else:
                intent = parse_command_response(content)
                self._append("assistant", "大模型已补全为受约束新增意图；SVG 将由本地事务生成并校验。")
            if intent.get("action") in {"chat", "delete"}:
                raise InvalidIntentContractError("新增图元入口的模型结果必须是新增操作")
            callback(intent, None)
        except MissingConstraintsError as exc:
            self._append("assistant", str(exc), state="warning" if isinstance(exc, MissingConstraintsError) else "error")
            callback(None, str(exc))
        except (ValueError, json.JSONDecodeError) as exc:
            prefix = "模型审核格式无效" if local_candidate is not None else "模型意图格式无效"
            self._append("assistant", f"{prefix}，为避免误改 SVG，本次未执行：{exc}", state="error")
            callback(None, f"{prefix}：{exc}")

    def closeEvent(self, event) -> None:
        self.cancel_pending()
        super().closeEvent(event)


# Compatibility name used by the original SVG editor editor and early workbench wiring.
AiChatPanel = EditAssistantPanel

__all__ = [
    "AiChatPanel",
    "EditAssistantPanel",
    "OpenAICompatibleClient",
    "resolve_successful_response",
]
