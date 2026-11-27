"""Workbench SVG editing orchestration; provider objects stay behind EditSession."""
from pathlib import Path
import re

from PySide6.QtCore import QThreadPool, QEventLoop, Qt
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QInputDialog, QLabel, QMenu,
                              QMessageBox, QPushButton, QToolButton, QVBoxLayout, QWidget, QProgressDialog)

from .files import atomic_write, file_stamp, is_protected
from .jobs import Job
from .edit_activity import EditActivity
from .svg_model_binding import (SvgModelBindingState,
                                next_version_directory, validate_bundle_result)
from .svg_model_picker import SvgModelPicker
from .svg_versions import SvgVersions, saved_copy, identity


class SvgEditingMixin:
    @property
    def handles_managed_save(self):
        """Only bound documents need to replace the shell's file-oriented save flow."""
        return self._model_binding.bound

    def _init_editing(self):
        self.versions = SvgVersions()
        self._edit_mode = False
        self._edit_session = None
        self._edit_busy = False
        self._edit_epoch = 0
        self._edit_jobs = []
        self._edit_records = {}
        self._assistant = None
        self._ai_token = None
        self._insertion = None
        self._edit_baseline = b""
        self._edit_baseline_raw = b""
        self._model_binding = SvgModelBindingState()

    def _build_editing(self, business_bar):
        self.edit_button = QPushButton("编辑模式：关闭")
        self.edit_button.setObjectName("svgPanelToggle")
        self.edit_button.setCheckable(True)
        business_bar.insertWidget(1, self.edit_button)
        self.edit_button.clicked.connect(self._toggle_editing)
        self.edit_tools = QWidget()
        row = QHBoxLayout(self.edit_tools)
        row.setContentsMargins(0, 0, 0, 0)
        self.edit_delete_button = QToolButton()
        self.edit_delete_button.setText("删除所选")
        self.edit_delete_button.clicked.connect(self._delete_selected)
        self.edit_undo_button = QToolButton()
        self.edit_undo_button.setText("撤销")
        self.edit_undo_button.clicked.connect(self._undo_svg)
        self.edit_save_button = QToolButton()
        self.edit_save_button.setText("保存更改")
        self.edit_save_button.clicked.connect(lambda: self._save_svg_dialog())
        self.edit_bind_button = QToolButton()
        self.edit_bind_button.setText("绑定模型")
        self.edit_bind_button.clicked.connect(self._bind_model_dialog)
        self.edit_assistant_button = QToolButton()
        self.edit_assistant_button.setText("编辑助手")
        self.edit_assistant_button.clicked.connect(self._show_edit_assistant)
        for button in (self.edit_delete_button, self.edit_undo_button, self.edit_save_button,
                       self.edit_bind_button, self.edit_assistant_button):
            row.addWidget(button)
        self.edit_binding_status = QLabel("模型：未绑定")
        row.addWidget(self.edit_binding_status)
        row.addWidget(QLabel("线路右键设置串入位置 · Delete 删除 · Ctrl+Z 撤销（最多 20 次）"))
        row.addStretch()
        self.layout.addWidget(self.edit_tools)
        self.edit_tools.hide()
        self.edit_activity = EditActivity(self)
        self.layout.addWidget(self.edit_activity)

    def _connect_editing(self):
        self.bridge.edit_command.connect(self._canvas_edit_command)
        self.bridge.context_requested.connect(self._edit_context_menu)
        self.bridge.selected.connect(self._edit_selection_changed)

    def _sync_editing(self):
        if not hasattr(self, "edit_button"):
            return
        if self._edit_session is None and not self._edit_mode:
            self._model_binding = SvgModelBindingState()
        self.edit_button.setChecked(self._edit_mode)
        self.edit_button.setText("编辑模式：开启" if self._edit_mode else "编辑模式：关闭")
        self.edit_button.setEnabled(
            self.loaded
            and not self.busy
            and not self._edit_jobs
            and not self._optimization
            and not self._global_layout
        )
        self.edit_tools.setVisible(self._edit_mode)
        record = self._edit_records.get(self._selected_id, {})
        self.edit_delete_button.setEnabled(self._edit_mode and not self.busy and bool(record) and record.get("editable", True))
        self.edit_delete_button.setToolTip(record.get("edit_reason", ""))
        self.edit_undo_button.setEnabled(bool(not self.busy and not self._edit_jobs and self._edit_session and self._edit_session.can_undo))
        bound = self._model_binding.bound
        revision = self._edit_session.revision if self._edit_session else 0
        joint_pending = self._model_binding.joint_dirty(revision, self.versions.dirty)
        self.edit_save_button.setEnabled(bool((self.dirty or joint_pending) and not self.busy))
        self.edit_bind_button.setEnabled(bool(self._edit_mode and self._edit_session and not self.busy
                                                and not self._edit_jobs and (bound or (not self.versions.dirty and not self._edit_session.can_undo))))
        self.edit_bind_button.setText("模型设置" if bound else "绑定模型")
        self.edit_binding_status.setText(self._model_binding.label(revision, self.versions.dirty))
        if hasattr(self, "export_result_button"):
            self.export_result_button.setText("仅导出 SVG" if bound else "导出结果")
        if self._assistant:
            self._assistant.set_edit_enabled(self._edit_mode and not self.busy)
            self._assistant.set_execution_busy(self._edit_busy, message=getattr(self, "_edit_execution_message", None))
            self.right_tabs.setTabVisible(self.right_tabs.indexOf(self._assistant), self._edit_mode)

    def _show_edit_assistant(self):
        if self._assistant and self._edit_mode:
            self.properties_button.setChecked(True)
            self.right_tabs.setCurrentWidget(self._assistant)

    def _sync_dirty(self):
        self.dirty = self.versions.dirty
        self.read_only = not self.versions.is_working_copy or is_protected(self.path)
        self.state_changed.emit()
        self._update_info()

    def _resolve_unsaved(self, reason, allow_discard=False):
        revision = self._edit_session.revision if self._edit_session else 0
        if not self.versions.dirty and not self._model_binding.joint_dirty(revision, False):
            return True
        feature = {
            "layout": "标准化美化",
            "global_layout": "全局布局优化",
        }.get(self.versions.operation, "编辑")
        choices = QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel
        if allow_discard:
            choices |= QMessageBox.StandardButton.Discard
        answer = QMessageBox.question(self, "更改尚未保存",
            f"{feature}结果尚未保存。{reason}\n请先保存；取消将保留当前状态。",
            choices, QMessageBox.StandardButton.Save)
        if answer == QMessageBox.StandardButton.Save:
            return self._save_svg_dialog()
        if allow_discard and answer == QMessageBox.StandardButton.Discard:
            self._discard_svg_changes()
            return True
        return False

    def _discard_svg_changes(self):
        self._leave_editing()
        self.versions.discard()
        self._edit_session = None
        self._model_binding = SvgModelBindingState()
        self._result_bytes = self._result_parsed = self._result_info = None
        self._global_result_bytes = self._global_result_parsed = self._global_result_info = None
        self._result_saved = True
        self.svg_bytes = self.versions.saved
        self._source_parsed = self._inspect_and_sanitize(self.svg_bytes)
        self.version_selector.setCurrentIndex(0)
        self._apply_display(self._source_parsed)
        self._sync_dirty()

    def _toggle_editing(self, checked=False):
        if self.busy or not self.loaded or self._optimization or self._global_layout:
            self._sync_editing()
            return
        if self._edit_mode:
            self._leave_editing()
            return
        if self.versions.operation in {"layout", "global_layout"} and not self._resolve_unsaved("保存前不能进入编辑模式。"):
            self._sync_editing()
            return
        if self._edit_session:
            self._enter_editing()
            return
        from services.svg_edit.joint import open_bound_session
        raw = self.versions.working
        def create():
            session = open_bound_session(raw, self.path)
            return session, session.to_bytes(), session.records(), session.model_status()
        def ready(value):
            self._edit_session, self._edit_baseline, records, status = value
            self._edit_baseline_raw = raw
            self._edit_records = {item["uid"]: item for item in records}
            self._model_binding = SvgModelBindingState()
            self._model_binding.replace_status(status)
            self._model_binding.adopt_open_bundle(self.path)
            self._enter_editing()
        self._run_edit_job(create, ready, "正在准备 SVG 编辑…")

    def _enter_editing(self):
        selected = self._selected_id
        if self._assistant is None:
            from .edit_assistant import EditAssistantPanel
            self._assistant = EditAssistantPanel(self)
            self._assistant.setMinimumWidth(330)
            self.right_tabs.addTab(self._assistant, "编辑助手")
            self._assistant.command_submitted.connect(self._capture_edit_command)
            self._assistant.busy_changed.connect(self._assistant_activity_changed)
            self._assistant.set_command_handler(self._apply_assistant_command)
        self._edit_mode = True
        self.right_tabs.setTabVisible(self.right_tabs.indexOf(self._assistant), True)
        self._show_edit_assistant()
        self._edit_epoch += 1
        self._insertion = None
        self.version_selector.setCurrentIndex(0)
        self._apply_display(self._inspect_and_sanitize(self.versions.working))
        self._viewer_call("setEditMode", True, list(self._edit_records))
        if selected in self._edit_records:
            self._viewer_call("selectById", selected, False)
        self._assistant.set_engineering_context({"file": self.path.name,
                                               "element_count": len(self._edit_records)})
        if self._edit_records and not any(record.get("editable", True) for record in self._edit_records.values()):
            self.layout_status.setText("当前生成图支持对象识别与属性查看；缺少编辑所需的连接引用，暂不支持增删改。")
        else:
            self.layout_status.setText("编辑模式已开启。所有修改先保留在内存，保存前不能切换到美化。")
        self.state_changed.emit()

    def _leave_editing(self):
        self.edit_activity.clear()
        self._edit_mode = False
        self._edit_epoch += 1
        self._ai_token = None
        if self._assistant:
            self._assistant.cancel_pending()
            self.right_tabs.setCurrentIndex(0)
            self.right_tabs.setTabVisible(self.right_tabs.indexOf(self._assistant), False)
        if hasattr(self, "bridge"):
            self._viewer_call("setEditMode", False, [])
            self._viewer_call("showEditPreview", [], [])
        self.state_changed.emit()

    def _run_edit_job(self, operation, receive, message="正在处理编辑操作…", failed=None):
        if self._edit_busy or self._disposed:
            return
        epoch = self._edit_epoch
        self._edit_execution_message = message
        self._edit_busy = self.busy = True
        self.layout_status.setText(message)
        self.edit_activity.start(message)
        job = Job(lambda _job: operation())
        self._edit_jobs.append(job)
        def valid():
            return not self._disposed and epoch == self._edit_epoch
        def result(value):
            if valid():
                self._edit_busy = self.busy = False
                try:
                    receive(value)
                except Exception as error:
                    self._edit_failure(str(error))
        def error(text):
            if valid():
                self._edit_busy = self.busy = False
                self.edit_activity.finish(text, failed=True)
                (failed or self._edit_failure)(text)
        def finished():
            if job in self._edit_jobs:
                self._edit_jobs.remove(job)
            if not self._edit_jobs:
                self._edit_busy = self.busy = False
                if not self._disposed and self.edit_activity.state == "running":
                    self.edit_activity.finish()
            if not self._disposed:
                self.state_changed.emit()
        job.signals.result.connect(result)
        job.signals.failed.connect(error)
        job.signals.finished.connect(finished)
        self.state_changed.emit()
        QThreadPool.globalInstance().start(job)

    def _edit_failure(self, text):
        if self._assistant:
            self._assistant.report_execution(text, state="error")
        self.edit_activity.finish(text, failed=True)
        self.layout_status.setText("操作未完成，当前图纸保留：" + text)
        QMessageBox.warning(self, "编辑操作未完成", text)

    def _can_edit(self):
        return self._edit_mode and self._edit_session is not None and not self.busy and not self._disposed

    def _finish_edit(self, value):
        result, raw, records = value
        self._edit_epoch += 1
        if self._assistant:
            self._assistant.cancel_pending()
        current = self._edit_baseline_raw if raw == self._edit_baseline else raw
        self.versions.change(current, "edit")
        self._edit_records = {item["uid"]: item for item in records}
        if hasattr(self._edit_session, "model_status"):
            self._model_binding.replace_status(result.get("model_status"))
        self._result_bytes = self._result_parsed = self._result_info = None
        self._global_result_bytes = self._global_result_parsed = self._global_result_info = None
        self._result_saved = True
        self._insertion = None
        self._document_revision += 1
        self._apply_display(self._inspect_and_sanitize(current))
        self._viewer_call("setEditMode", True, list(self._edit_records))
        created = result.get("created", [])
        if created:
            self._viewer_call("focusObjects", created)
        message = result.get("message", "编辑已完成")
        warnings = result.get("warnings", [])
        if warnings:
            message += "\n" + "\n".join(warnings)
        self.layout_status.setText(message)
        self.edit_activity.finish("编辑已完成")
        if self._assistant:
            self._assistant.report_execution(message, state="success")
        self._sync_dirty()

    def _mutation_result(self, operation):
        session = self._edit_session
        result = operation()
        if hasattr(session, "model_status"):
            result["model_status"] = session.model_status()
        return result, session.to_bytes(), session.records()

    def _delete_selected(self):
        if self._can_edit() and self._selected_id in self._edit_records and self._edit_records[self._selected_id]['layer'].lower() != 'text_layer':
            self._delete_targets([self._selected_id])

    def _delete_targets(self, targets, reconnect="default"):
        if not self._can_edit() or not targets:
            return
        uid = targets[0]
        record = self._edit_records.get(uid, {})
        if not record.get("editable", True):
            self._edit_failure(record.get("edit_reason") or "该对象仅支持查看。")
            return
        if self._edit_records.get(uid, {}).get('layer', '').lower() == 'text_layer':
            self._edit_failure("文字标注随关联设备处理，不提供独立删除入口。")
            return
        revision = self._edit_session.revision
        def preview(plan):
            mode = "network"
            if reconnect == "required":
                mode = "two_port" if plan.get("two_port") else "network"
                endpoints = " ↔ ".join(f"{p['name']}（{p['object_id'] or p['uid']}）" for p in plan['endpoints'])
                choice = QMessageBox.question(self, "确认删除并直连",
                    f"当前图纸：{self.path.name}\n删除：{plan['name']}及关联文字\n两侧直接连通：{endpoints}\n"
                    f"计划删除 {len(plan['delete_uids'])} 个图元。无法完成直连时整体取消修改。",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No)
                if choice != QMessageBox.StandardButton.Yes:
                    return
            elif plan.get("two_port"):
                choice = QMessageBox.question(self, "双出线站房删除方式",
                    "按双端口方式删除并接通外侧馈线？\n是：双端口直连；否：按网络遍历与裁剪规则；取消：不修改。",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel)
                if choice == QMessageBox.StandardButton.Cancel:
                    return
                if choice == QMessageBox.StandardButton.Yes:
                    mode = "two_port"
            if mode == "network" and reconnect != "required":
                self._viewer_call("showEditPreview", plan.get("delete_uids", [uid]), plan.get("trimmed_uids", []))
                count = len(plan.get("delete_uids", [uid]))
                choice = QMessageBox.question(self, "确认拓扑删除",
                    f"删除 {plan.get('name', uid)}？\n计划删除 {count} 个图元。蓝色表示删除，绿色表示裁剪。\n关联线路、文本及引用按拓扑连接关系处理。",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No)
                self._viewer_call("showEditPreview", [], [])
                if choice != QMessageBox.StandardButton.Yes:
                    return
            def done(value):
                self._finish_edit(value)
                remaining = [target for target in targets[1:] if target in self._edit_records]
                if remaining:
                    self._delete_targets(remaining, reconnect)
            self._run_edit_job(lambda: self._mutation_result(lambda: self._edit_session.delete(
                uid, mode=mode, expected_revision=revision, reconnect=reconnect)), done)
        self._run_edit_job(lambda: self._edit_session.deletion_plan(uid, reconnect=reconnect), preview, "正在计算删除范围与两侧连接…")

    def _undo_svg(self):
        if self._can_edit() and self._edit_session.can_undo:
            self._run_edit_job(lambda: self._mutation_result(self._edit_session.undo), self._finish_edit)

    def _canvas_edit_command(self, command):
        if command == "delete":
            self._delete_selected()
        elif command == "undo":
            self._undo_svg()

    def _edit_selection_changed(self, uid):
        if self._edit_mode and self._edit_session and not self.busy:
            if self._assistant:
                context = {"file": self.path.name, "element_count": len(self._edit_records)}
                if uid in self._edit_records:
                    context["selected"] = self._edit_records[uid]
                self._assistant.set_engineering_context(context)
        self._sync_editing()

    def _edit_context_menu(self, uid, x, y):
        if not self._can_edit() or uid not in self._edit_records:
            return
        record = self._edit_records[uid]
        if not record.get("is_line") or not record.get("editable", True):
            return
        menu = QMenu(self)
        choose = menu.addAction("设为串入位置")
        insert = menu.addAction("在此新增设备或站房…")
        selected = menu.exec(QCursor.pos())
        if selected not in (choose, insert):
            return
        self._insertion = {"uid": uid, "x": x, "y": y}
        self.layout_status.setText("串入位置：" + record.get("display_name", uid) + "；可在助手中描述新增内容。")
        if selected is insert:
            text, ok = QInputDialog.getMultiLineText(self, "新增设备或站房", "描述新增内容，例如：串入一台负荷开关")
            if ok and text.strip():
                self._capture_edit_command(text)
                token = self._ai_token
                self._assistant.interpret_insertion(text, {"selected_line": record},
                    lambda intent, error: self._apply_assistant_command(intent, error, token=token))

    def _assistant_activity_changed(self, busy):
        if self._disposed:
            return
        if busy:
            self.edit_activity.start("正在识别指令与连接关系…")
        elif not self._edit_busy and self.edit_activity.state == "running":
            self.edit_activity.finish("指令处理结束，请查看编辑助手")

    def _capture_edit_command(self, _text):
        self._submitted_edit_text = _text
        if self._assistant:
            self._assistant.set_object_records(list(self._edit_records.values()))
        self._ai_token = (self._edit_epoch, self._edit_session.revision, self._selected_id,
                          dict(self._insertion) if self._insertion else None) if self._can_edit() else None

    def _apply_assistant_command(self, command, error=None, *, token=None):
        token = token or self._ai_token
        if not self._can_edit() or not token or token[:2] != (self._edit_epoch, self._edit_session.revision):
            if self._assistant:
                self._assistant.report_execution("文档或编辑模式已变化，本次旧指令未执行。", state="warning")
            return
        if error:
            self._edit_failure(str(error))
            return
        if not command or command.get("action") == "chat":
            return
        if command.get("action") == "delete":
            try:
                from services.svg_edit.intent_contract import local_parse_command, validate_command
                original = local_parse_command(getattr(self, "_submitted_edit_text", ""))
                command = dict(command)
                # A model review must not drop explicit source/connection constraints.
                for key in ("source_name", "reconnect"):
                    if key in original:
                        command[key] = original[key]
                command = validate_command(command)
                source = command.get("source_name")
                if source:
                    names = {self.path.name.casefold()}
                    provenance = identity(self.versions.opened).get("source-name")
                    if provenance:
                        names.add(Path(provenance).name.casefold())
                    # Recognize explicit presentation-version suffixes, never
                    # prefix-match EXAMPLE-B against EXAMPLE-B0 or another feeder.
                    version_pattern = re.escape(Path(source).stem) + r"(?:[（(_ -](?:美化后|优化\d*|更新后|edited|copy)[）)]?)?\.svg"
                    if source.casefold() not in names and not any(re.fullmatch(version_pattern, n, re.IGNORECASE) for n in names):
                        raise ValueError(f"指令要求图纸 {source}，当前打开 {self.path.name}，且未找到匹配的来源标记。请先核对并打开对应图纸，本次未执行删除。")
                targets = self._edit_session.resolve_targets(command, token[2])
                self._delete_targets(targets, command.get("reconnect", "default"))
            except Exception as exc:
                self._edit_failure(str(exc))
            return
        self._apply_add(command, token)

    def _apply_add(self, command, token, allow_tight_space=False):
        def apply():
            from services.svg_edit.service import EditError
            try:
                return self._mutation_result(lambda: self._edit_session.apply(command,
                    selected_uid=token[2], insertion=token[3], expected_revision=token[1],
                    allow_tight_space=allow_tight_space))
            except EditError as exc:
                return exc
        def done(value):
            if isinstance(value, Exception):
                if getattr(value, "code", "") == "corridor_space" and not allow_tight_space:
                    choice = QMessageBox.question(self, "站房引出走廊空间不足",
                        str(value) + "\n是否仍生成并允许连接线暂时穿越站房，之后再整理布局？",
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                        QMessageBox.StandardButton.No)
                    if choice == QMessageBox.StandardButton.Yes:
                        self._apply_add(command, token, True)
                else:
                    self._edit_failure(str(value))
                return
            self._finish_edit(value)
        self._run_edit_job(apply, done, "正在执行新增事务…")

    def _bind_model_dialog(self):
        if not self._can_edit() or (not self._model_binding.bound and (self.versions.dirty or self._edit_session.can_undo)):
            self._edit_failure("只能在尚未修改的编辑会话中绑定模型。")
            return
        bound=self._model_binding.bound
        dialog = SvgModelPicker(self, status=self._model_binding.status)
        if not dialog.exec():
            return
        directory, defaults = dialog.values()
        if not directory:
            return

        def bind():
            status = self._edit_session.configure_defaults(defaults) if bound else self._edit_session.bind_model(directory, defaults=defaults)
            return status, self._edit_session.to_bytes(), self._edit_session.records()

        def ready(value):
            status, raw, records = value
            self._model_binding.replace_status(status)
            if not bound:
                self._edit_baseline = raw
            self._edit_records = {item["uid"]: item for item in records}
            self._viewer_call("setEditMode", True, list(self._edit_records))
            self.layout_status.setText(self._model_binding.label(self._edit_session.revision, self.versions.dirty))
            if self._assistant:
                self._assistant.report_execution(
                    "模型设置已更新，可以继续输入编辑指令。" if bound else
                    f"模型已绑定，匹配 {status.get('matched', 0)} 个设备，可以输入编辑指令。")
            self._sync_editing()

        self._run_edit_job(bind, ready, "正在绑定 SQL 模型…")

    def _save_svg_dialog(self, force_as=False, target=None):
        if self.busy or not self.loaded:
            return False
        target_is_svg = target is not None and Path(target).suffix.lower() == ".svg"
        explicit_export = (hasattr(self, "export_result_button")
                           and self.sender() is self.export_result_button)
        selected_result = (
            self._result_bytes
            if self.version_selector.currentIndex() == 1
            else self._global_result_bytes
            if self.version_selector.currentIndex() == 2
            else None
        )
        svg_only_export = bool(
            force_as
            and selected_result is not None
            and (explicit_export or target_is_svg)
        )
        if self._model_binding.bound and not svg_only_export:
            try:
                update_bound_model = False
                if target is None:
                    mode, accepted = QInputDialog.getItem(
                        self, "保存模型数据",
                        "创建新副本：保留绑定数据不变。\n"
                        "更新绑定数据：写回当前绑定目录并保留覆盖前备份；若它属于联合成果，将同步更新该成果的SVG与记录。\n"
                        "两种方式均保存本次联合成果。更新后旧的内存撤销历史结束。\n\n"
                        "绑定目录：" + str(self._model_binding.status.get("dataset_root", "")),
                        ["创建新副本（默认）", "更新绑定数据"], 0, False)
                    if not accepted:
                        return False
                    update_bound_model = mode == "更新绑定数据"
                if target is not None:
                    destination = Path(target).resolve()
                else:
                    parent = None if force_as else self._model_binding.bundle_parent
                    if parent is None:
                        selected = QFileDialog.getExistingDirectory(
                            self, "选择联合版本父目录", str(self.path.parent))
                        if not selected:
                            return False
                        parent = Path(selected)
                    destination = next_version_directory(parent)
                self._save_bound_bundle(destination, update_bound_model=update_bound_model)
                return True
            except (ValueError, OSError) as error:
                QMessageBox.warning(self, "联合保存失败", str(error))
                return False
        if target is None and (force_as or self.read_only):
            suggested = self.path.with_stem(self.path.stem + "_edited")
            filename, _ = QFileDialog.getSaveFileName(self, "另存 SVG 工作副本", str(suggested), "SVG 文件 (*.svg)")
            if not filename:
                return False
            target = Path(filename)
            if not target.suffix:
                target = target.with_suffix(".svg")
        try:
            if svg_only_export:
                self._save_svg_only(target=target)
            else:
                self.save(target=target)
            return True
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "保存失败", str(error))
            return False

    def save_managed(self):
        return self._save_svg_dialog()

    def save_managed_as(self):
        return self._save_svg_dialog(force_as=True)

    def _save_working_svg(self, target=None, overwrite_external=False):
        if self._model_binding.bound:
            if overwrite_external:
                raise ValueError("联合版本不能覆盖已有目录")
            if target is None:
                if self._model_binding.bundle_parent is None:
                    raise ValueError("请先选择联合版本父目录")
                target = next_version_directory(self._model_binding.bundle_parent)
            return self._save_bound_bundle(target)
        return self._save_svg_only(target, overwrite_external)

    def _save_svg_only(self, target=None, overwrite_external=False):
        if not self.loaded or self.busy:
            raise ValueError("文档仍在处理，不能保存")
        if target is None and self.read_only:
            raise ValueError("源文件需要先另存为工作副本")
        destination = Path(target).resolve() if target is not None else self.path
        if destination.suffix.lower() != ".svg":
            raise ValueError("请选择 .svg 文件")
        from .documents import BaseDocument
        for document in self.window().findChildren(BaseDocument):
            if document is not self and document.path == destination:
                raise ValueError("目标文件已在其他标签页打开")
        raw = saved_copy(self.versions.working, self.versions.saved, self.path.name, self.versions.operation)
        from services.svg_edit.joint import detached_svg
        raw = detached_svg(raw)
        atomic_write(destination, raw, self.stamp, destination == self.path and not overwrite_external)
        self.path = destination
        self.stamp = file_stamp(destination)
        self.versions.accept_save(raw)
        self.svg_bytes = raw
        self._source_parsed = self._inspect_and_sanitize(raw)
        if self._edit_session and not self._edit_jobs:
            self._edit_baseline = self._edit_session.to_bytes()
            self._edit_baseline_raw = raw
        self._edit_epoch += 1
        if self._assistant:
            self._assistant.cancel_pending()
        self._result_saved = True
        self.version_selector.setCurrentIndex(0)
        self._apply_display(self._source_parsed)
        if self._edit_mode:
            self._viewer_call("setEditMode", True, list(self._edit_records))
        self._sync_dirty()
        self.message.emit("已保存 SVG 工作副本：" + str(destination))

    def _save_bound_bundle(self, target, *, update_bound_model=False):
        if not self.loaded or self.busy:
            raise ValueError("文档仍在处理，不能保存")
        if not self._edit_session or not self._model_binding.bound:
            raise ValueError("当前编辑会话尚未绑定模型")
        destination = Path(target).resolve()
        if destination.suffix.lower() == ".svg":
            raise ValueError("模型已绑定，请选择新的联合版本目录，不能保存为单个 SVG")
        if destination.exists():
            raise ValueError("联合版本目录必须是尚不存在的新目录")
        if not destination.parent.is_dir():
            raise ValueError("联合版本父目录不存在")
        raw = saved_copy(self.versions.working, self.versions.saved, self.path.name,
                         self.versions.operation or "edit")
        # Preserve synchronous Save/Close semantics while the SQL copy and
        # public-model reload execute off the GUI thread.
        progress = QProgressDialog("正在保存 SVG 与 SQL 联合版本…", "", 0, 0, self)
        progress.setCancelButton(None)
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)
        loop = QEventLoop(self)
        outcome = {}
        session = self._edit_session
        name = Path(self.path.name).name
        options = {"update_bound_model": True} if update_bound_model else {}
        job = Job(lambda _job: session.save_bundle(destination, svg_bytes=raw, source_name=name, **options))
        job.signals.result.connect(lambda value: outcome.update(value=value))
        job.signals.failed.connect(lambda text: outcome.update(error=text))
        job.signals.finished.connect(loop.quit)
        self._edit_jobs.append(job)
        self.busy = self._edit_busy = True
        self.state_changed.emit()
        try:
            progress.show()
            QThreadPool.globalInstance().start(job)
            loop.exec()
        finally:
            progress.close()
            if job in self._edit_jobs:
                self._edit_jobs.remove(job)
            self.busy = self._edit_busy = False
            self.state_changed.emit()
        if "error" in outcome or "value" not in outcome:
            raise ValueError(outcome.get("error", "联合保存未完成"))
        result = outcome["value"]
        result = validate_bundle_result(result, destination)
        svg_path = Path(result["svg_path"])
        saved_raw = svg_path.read_bytes()
        self.path = svg_path
        self.stamp = file_stamp(svg_path)
        self.versions.accept_save(saved_raw)
        self.svg_bytes = saved_raw
        self._source_parsed = self._inspect_and_sanitize(saved_raw)
        self._edit_baseline = self._edit_session.to_bytes()
        self._edit_baseline_raw = saved_raw
        self._model_binding.replace_status(result.get("model_status") or self._edit_session.model_status())
        self._model_binding.accept_save(result, self._edit_session.revision)
        self._edit_epoch += 1
        if self._assistant:
            self._assistant.cancel_pending()
        self._result_saved = True
        self.version_selector.setCurrentIndex(0)
        self._apply_display(self._source_parsed)
        if self._edit_mode:
            self._viewer_call("setEditMode", True, list(self._edit_records))
        self._sync_dirty()
        self.message.emit("已保存 SVG 与 SQL 联合版本：" + str(destination))
        if result.get("updated_model_directory"):
            self.message.emit("已更新绑定模型：" + result["updated_model_directory"]
                              + "；覆盖前备份：" + result["model_backup_directory"])

    def _prepare_svg_close(self):
        pending_ai = self._assistant is not None and self._assistant.is_busy
        if self.busy or pending_ai:
            answer = QMessageBox.question(self, "处理尚未结束", "关闭将停止接收本次处理结果。是否关闭？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return False
            # A running in-memory editing transaction cannot be saved midway.
            if self._optimization:
                self._optimization.dispose()
            if self._global_layout:
                self._global_layout.dispose()
            self._leave_editing()
            if self._edit_jobs:
                # The worker may finish its isolated memory transaction later.
                # A cancelled close must not reuse that unaccepted session.
                self._edit_session = None
                self._edit_records = {}
            self.busy = False
        return self._resolve_unsaved("是否保存后关闭？", allow_discard=True)

    def _dispose_editing(self):
        self._leave_editing()
        for job in self._edit_jobs:
            job.cancelled.set()
