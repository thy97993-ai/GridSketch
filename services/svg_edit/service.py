"""Stable adapter around the existing SVG editor SVG transaction model.

This module deliberately depends only on the pure-Python model.  Callers pass
and receive bytes and JSON-friendly dictionaries, so the workbench does not
need to import Qt classes or know the model's dataclasses.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import math
from threading import RLock
from typing import Any
import xml.etree.ElementTree as ET

from svg_editor.model import CorridorSpaceError as _CorridorSpaceError
from svg_editor.model import SvgDocument, SvgRecord, local_name


_INSERT_ACTIONS = frozenset({"insert_serial", "insert_chain", "insert_station"})
_ADD_ACTIONS = frozenset({"add_station_network", "add_branch"})


class EditError(ValueError):
    """Public, structured failure raised by the SVG edit service."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "edit_failed",
        details: Mapping[str, Any] | None = None,
        needs_clarification: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = dict(details or {})
        self.needs_clarification = needs_clarification

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "details": dict(self.details),
            "needs_clarification": self.needs_clarification,
        }


class NeedsClarificationError(EditError):
    """The edit can continue after the caller obtains one explicit choice."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "needs_clarification",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code,
            details=details,
            needs_clarification=True,
        )


class StaleRevisionError(EditError):
    """The requested mutation was planned against an older session state."""

    def __init__(self, expected: int, actual: int) -> None:
        super().__init__(
            f"画布版本已变化：请求版本为 {expected}，当前版本为 {actual}",
            code="stale_revision",
            details={"expected_revision": expected, "actual_revision": actual},
        )


class EditSession:
    """One in-memory, revision-guarded SVG editing session.

    Methods are synchronized so a background-job queue may safely serialize
    work against the same instance.  A successful undo advances ``revision``;
    revisions are concurrency tokens rather than document-history positions.
    """

    def __init__(self, source: bytes) -> None:
        if not isinstance(source, bytes):
            raise EditError("SVG source 必须是 bytes", code="invalid_source")
        self._lock = RLock()
        self.revision = 0
        self._undo_depth = 0
        try:
            root = ET.fromstring(source)
            if local_name(root.tag) != "svg":
                raise ValueError("文件根节点不是 SVG")
            self._document = SvgDocument(ET.ElementTree(root))
        except (ET.ParseError, ValueError) as exc:
            raise EditError(
                f"SVG XML 解析失败：{exc}",
                code="invalid_svg",
            ) from exc

    def to_bytes(self) -> bytes:
        with self._lock:
            return self._document.to_bytes()

    def records(self) -> list[dict[str, Any]]:
        with self._lock:
            entities = {item["uid"]: item for item in self._document.entity_records()}
            return [
                {**self._record_dict(self._document.records[uid]), **entities[uid]}
                for uid in sorted(self._document.records)
            ]

    def lookup_entity(self, query: str | dict, selected_uid: str | None = None) -> dict:
        """Read-only candidate lookup; it never mutates the document."""
        with self._lock:
            return self._document.lookup_entity(query, selected_uid)

    def selection(self, uid: str) -> list[str]:
        with self._lock:
            record = self._record(uid)
            if not record.is_station:
                return [record.uid]
            return sorted(
                member_uid
                for member_uid in self._document.station_members(record.uid)
                if self._document.records[member_uid].layer.lower() != "text_layer"
            )

    @property
    def can_undo(self) -> bool:
        with self._lock:
            return self._undo_depth > 0

    def undo(self) -> dict[str, Any]:
        with self._lock:
            if self._undo_depth == 0:
                return self._result(message="没有可撤销的操作", undone=False)
            before = set(self._document.records)
            if not self._document.undo_delete():
                self._undo_depth = 0
                return self._result(message="没有可撤销的操作", undone=False)
            self._undo_depth -= 1
            self.revision += 1
            after = set(self._document.records)
            created = sorted(after - before)
            deleted = sorted(before - after)
            return self._result(
                created=created,
                deleted=deleted,
                affected=sorted(before ^ after),
                message="已撤销上一次 SVG 拓扑操作",
                undone=True,
            )

    def _required_reconnect_preview(self, uid: str):
        """Prove direct reconnection on a disposable copy before any mutation."""
        record = self._record(uid)
        preview = self._clone_document()

        station_outer_uids: set[str] | None = None
        station_sides: tuple[set[str], set[str]] | None = None
        if record.is_station:
            reconnect_plan = preview.two_port_station_reconnect_plan(uid)
            if reconnect_plan is None:
                raise EditError(
                    "无法确认删除后两侧设备能够直接连通，未修改图纸或模型。",
                    code="required_reconnect_unavailable",
                )
            adjacency = preview.topology_adjacency(include_virtual=False)
            station_outer_uids = set(reconnect_plan.outer_line_uids)
            removed = (
                preview.station_members(uid)
                | set(reconnect_plan.boundary_line_uids)
                | reconnect_plan.helper_uids
            )
            station_sides = tuple(
                adjacency.get(outer_uid, set()) - removed - station_outer_uids
                for outer_uid in reconnect_plan.outer_line_uids
            )
            if any(not side for side in station_sides):
                raise EditError(
                    "无法确认删除后两侧设备能够直接连通，未修改图纸或模型。",
                    code="required_reconnect_unavailable",
                )

        result = (
            preview.delete_station_as_two_port(uid)
            if record.is_station
            else preview.delete(uid)
        )
        reconnect_confirmed = len(result.rewired) == 1 and result.geometry_updates >= 1
        if record.is_station and reconnect_confirmed:
            rewired_uids = set(result.rewired[0])
            survivors = rewired_uids & set(preview.records)
            adjacency = preview.topology_adjacency(include_virtual=False)
            reconnect_confirmed = bool(
                rewired_uids == station_outer_uids
                and len(survivors) == 1
                and station_sides is not None
                and all(side <= adjacency[next(iter(survivors))] for side in station_sides)
            )
        if not reconnect_confirmed or result.warnings:
            raise EditError("无法确认删除后两侧设备能够直接连通，未修改图纸或模型。",
                            code="required_reconnect_unavailable")
        return result

    def deletion_plan(self, uid: str, reconnect: str = "default") -> dict[str, Any]:
        with self._lock:
            record = self._record(uid)
            self._require_editable(record, "delete")
            result: dict[str, Any] = {
                "uid": record.uid,
                "name": record.display_name,
                "is_station": record.is_station,
                "two_port": False,
                "delete_uids": [],
                "trimmed_uids": [],
                "orphan_components": 0,
                "powered_components": 0,
                "warnings": [],
            }
            try:
                if reconnect not in {"default", "required"}:
                    raise EditError("不支持的删除连接策略", code="invalid_reconnect")
                if reconnect == "required":
                    verified = self._required_reconnect_preview(record.uid)
                    result.update(
                        two_port=record.is_station,
                        delete_uids=list(verified.deleted),
                        reconnect="required",
                        endpoints=[{"uid": u, "name": self._record(u).display_name,
                                    "object_id": self._record(u).metadata.get("ObjectID", "")}
                                   for u in verified.rewired[0]],
                    )
                    return result
                if record.is_station:
                    plan = self._document.plan_station_delete(record.uid)
                    result.update(
                        two_port=bool(self._document.station_two_port_lines(record.uid)),
                        delete_uids=sorted(plan.delete_uids),
                        trimmed_uids=sorted(plan.trimmed_uids),
                        orphan_components=plan.orphan_components,
                        powered_components=plan.powered_components,
                    )
                    warnings = self._station_plan_warnings(plan)
                    result["warnings"] = warnings
                    if result["two_port"]:
                        preview = self._clone_document()
                        two_port_result = preview.delete_station_as_two_port(record.uid)
                        result["two_port_delete_uids"] = list(two_port_result.deleted)
                    return result

                preview = self._clone_document()
                delete_result = preview.delete(record.uid)
                result["delete_uids"] = list(delete_result.deleted)
                result["warnings"] = delete_result.messages
                result["notices"] = list(delete_result.notices)
                return result
            except Exception as exc:
                raise self._translate_error(exc) from exc

    def delete(
        self,
        uid: str,
        mode: str = "network",
        expected_revision: int | None = None,
        reconnect: str = "default",
    ) -> dict[str, Any]:
        with self._lock:
            self._guard_revision(expected_revision)
            record = self._record(uid)
            self._require_editable(record, "delete")
            if reconnect not in {"default", "required"}:
                raise EditError("不支持的删除连接策略", code="invalid_reconnect")
            if reconnect == "required":
                self._required_reconnect_preview(record.uid)
                mode = "two_port" if record.is_station else "network"
            normalized_mode = str(mode).strip().lower()
            if normalized_mode not in {"network", "two_port"}:
                raise EditError(
                    "删除模式仅支持 network 或 two_port",
                    code="invalid_delete_mode",
                    details={"mode": mode},
                )
            if normalized_mode == "two_port" and not record.is_station:
                raise EditError(
                    "two_port 删除模式只适用于可直接连通的双出线站房",
                    code="invalid_delete_mode",
                    details={"uid": record.uid, "mode": normalized_mode},
                )
            try:
                result = (
                    self._document.delete_station_as_two_port(record.uid)
                    if normalized_mode == "two_port"
                    else self._document.delete(record.uid)
                )
            except Exception as exc:
                raise self._translate_error(exc) from exc
            self._record_mutation()
            affected = set(result.deleted)
            affected.update(uid for pair in result.rewired for uid in pair)
            message = (
                f"已删除 {len(result.deleted)} 个图元；重连 {len(result.rewired)} 组；"
                f"坐标更新 {result.geometry_updates} 处。"
            )
            return self._result(
                deleted=list(result.deleted),
                affected=sorted(affected),
                # Keep the legacy UI display field while exposing typed notices.
                warnings=result.messages,
                notices=list(result.notices),
                message=message,
                mode=normalized_mode,
                rewired=[list(pair) for pair in result.rewired],
                geometry_updates=result.geometry_updates,
                powered_components=result.powered_components,
                orphan_components=result.orphan_components,
            )

    def apply(
        self,
        command: dict[str, Any],
        selected_uid: str | None = None,
        insertion: dict[str, Any] | None = None,
        expected_revision: int | None = None,
        allow_tight_space: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            self._guard_revision(expected_revision)
            if not isinstance(command, dict):
                raise EditError("编辑命令必须是字典", code="invalid_command")
            action = str(command.get("action", "")).strip()
            if action in {"delete", "chat"}:
                raise EditError(
                    "delete 请调用 delete()，chat 由界面直接处理",
                    code="non_add_command",
                    details={"action": action},
                )
            if action not in _INSERT_ACTIONS | _ADD_ACTIONS:
                raise EditError(
                    f"不支持的 SVG 编辑动作：{action or '空'}",
                    code="unsupported_action",
                    details={"action": action},
                )
            if action in _ADD_ACTIONS:
                self._require_editable_document(action)

            try:
                if action in _INSERT_ACTIONS:
                    line, point = self._insertion_target(
                        action, command, selected_uid, insertion
                    )
                    result = self._apply_insertion(
                        action,
                        command,
                        line.uid,
                        point,
                        allow_tight_space=allow_tight_space,
                    )
                elif action == "add_station_network":
                    result = self._document.add_station_network(
                        str(command.get("station_name", "")),
                        self._dict_list(command.get("bays"), "bays"),
                        self._dict_value(command.get("placement", {}), "placement"),
                        str(command.get("busbar_position", "top")),
                    )
                else:
                    result = self._document.add_branch_network(
                        str(command.get("origin", "")),
                        self._dict_list(command.get("devices"), "devices"),
                        self._dict_value(command.get("termination", {}), "termination"),
                        str(command.get("direction", "auto")),
                        command.get("station_device_count"),
                    )
            except _CorridorSpaceError as exc:
                raise NeedsClarificationError(
                    str(exc),
                    code="corridor_space",
                    details={
                        "retry_parameter": "allow_tight_space",
                        "retry_value": True,
                    },
                ) from exc
            except EditError:
                raise
            except Exception as exc:
                raise self._translate_error(exc) from exc

            self._record_mutation()
            deleted = [result.replaced_uid] if result.replaced_uid else []
            affected = sorted(set(result.created) | set(deleted))
            operation_name = {
                "add_station_network": "多端站房",
                "add_branch": "母线设备支路",
            }.get(action, "串入计划")
            message = (
                f"已创建{operation_name}：新增 {len(result.created)} 个拓扑图元，"
                f"完成 {result.topology_checks} 项检查。"
            )
            return self._result(
                created=list(result.created),
                deleted=deleted,
                affected=affected,
                warnings=list(result.warnings),
                message=message,
                action=action,
                replaced_uid=result.replaced_uid,
                topology_checks=result.topology_checks,
            )

    def resolve_targets(
        self,
        command: dict[str, Any],
        selected_uid: str | None = None,
    ) -> list[str]:
        with self._lock:
            if not isinstance(command, dict) or command.get("action") != "delete":
                raise EditError(
                    "resolve_targets() 只接受 delete 命令",
                    code="invalid_command",
                )
            raw_targets = command.get("targets", [])
            targets = raw_targets if isinstance(raw_targets, list) else [raw_targets]
            if not targets or all(not str(target).strip() for target in targets):
                raise NeedsClarificationError(
                    "需要删除的图元名称、ObjectID 或 SVG ID",
                    details={"missing_constraints": ["删除目标"]},
                )
            resolved: list[str] = []
            try:
                for target in targets:
                    uid = self._document.resolve_edit_target(
                        str(target), selected_uid
                    ).uid
                    if uid not in resolved:
                        resolved.append(uid)
            except Exception as exc:
                raise self._translate_error(exc, code="target_resolution_failed") from exc
            return resolved

    def summary(self, selected_uid: str | None = None) -> dict[str, Any]:
        with self._lock:
            layer_counts = Counter(
                record.layer for record in self._document.records.values()
            )
            result: dict[str, Any] = {
                "revision": self.revision,
                "element_count": len(self._document.records),
                "layer_counts": dict(sorted(layer_counts.items())),
                "can_undo": self._undo_depth > 0,
            }
            if selected_uid:
                record = self._record(selected_uid)
                result["selected"] = {
                    "uid": record.uid,
                    "layer": record.layer,
                    "instance_id": record.instance_id or record.uid,
                    "business_id": record.metadata.get("ObjectID") or None,
                    "kind": record.kind,
                    "members": list(record.members),
                    "generated": record.generated,
                    "aggregate": record.aggregate,
                    "editable": record.editable,
                    "edit_reason": record.edit_reason,
                    "properties": dict(record.properties),
                    "metadata": dict(record.metadata),
                    "resolved_ref_count": sum(
                        1
                        for ref in record.refs
                        if self._document.record_for_alias(ref) is not None
                    ),
                }
            return result

    def _record(self, uid: str) -> SvgRecord:
        record = self._document.records.get(uid) or self._document.record_for_alias(uid)
        if record is None:
            raise EditError(
                f"找不到 SVG 图元：{uid}",
                code="unknown_uid",
                details={"uid": uid},
            )
        return record

    @staticmethod
    def _record_dict(record: SvgRecord) -> dict[str, Any]:
        bounds = None
        if record.bounds is not None:
            bounds = {
                "x": record.bounds.left,
                "y": record.bounds.top,
                "w": record.bounds.width,
                "h": record.bounds.height,
            }
        return {
            "uid": record.uid,
            "display_name": record.display_name,
            "instance_id": record.instance_id or record.uid,
            "business_id": record.metadata.get("ObjectID") or None,
            "kind": record.kind,
            "layer": record.layer,
            "is_station": record.is_station,
            "is_line": record.is_line,
            "members": list(record.members),
            "generated": record.generated,
            "aggregate": record.aggregate,
            "editable": record.editable,
            "edit_reason": record.edit_reason,
            "properties": dict(record.properties),
            "metadata": dict(record.metadata),
            "bounds": bounds,
        }

    @staticmethod
    def _require_editable(record: SvgRecord, action: str) -> None:
        if record.editable:
            return
        raise EditError(
            record.edit_reason or "所选图元当前仅支持查看",
            code="read_only_object",
            details={
                "uid": record.uid,
                "action": action,
                "kind": record.kind,
                "generated": record.generated,
                "reason": record.edit_reason,
            },
        )

    def _require_editable_document(self, action: str) -> None:
        generated = next(
            (record for record in self._document.records.values() if record.generated),
            None,
        )
        if generated is not None:
            self._require_editable(generated, action)

    def _clone_document(self) -> SvgDocument:
        return SvgDocument(ET.ElementTree(ET.fromstring(self._document.to_bytes())))

    @staticmethod
    def _station_plan_warnings(plan: Any) -> list[str]:
        warnings: list[str] = []
        if plan.powered_components:
            warnings.append(
                f"将保留 {plan.powered_components} 个有源网络分支，"
                f"并裁剪 {len(plan.trimmed_uids)} 个站间走廊图元。"
            )
        if plan.orphan_components:
            warnings.append(
                f"将删除 {plan.orphan_components} 个无 LINExxx 外部电源标记的"
                f"悬空网络分支，共 {len(plan.orphan_uids)} 个图元。"
            )
        return warnings

    def _guard_revision(self, expected_revision: int | None) -> None:
        if expected_revision is None:
            return
        if isinstance(expected_revision, bool) or not isinstance(expected_revision, int):
            raise EditError(
                "expected_revision 必须是整数或 None",
                code="invalid_revision",
            )
        if expected_revision != self.revision:
            raise StaleRevisionError(expected_revision, self.revision)

    def _record_mutation(self) -> None:
        self._undo_depth = min(20, self._undo_depth + 1)
        self.revision += 1

    def _insertion_target(
        self,
        action: str,
        command: dict[str, Any],
        selected_uid: str | None,
        insertion: dict[str, Any] | None,
    ) -> tuple[SvgRecord, tuple[float, float]]:
        if insertion is not None:
            if not isinstance(insertion, dict):
                raise EditError("insertion 必须是字典", code="invalid_insertion")
            uid = str(insertion.get("uid", "")).strip()
            x = insertion.get("x")
            y = insertion.get("y")
            if (
                not uid
                or isinstance(x, bool)
                or isinstance(y, bool)
                or not isinstance(x, (int, float))
                or not isinstance(y, (int, float))
                or not math.isfinite(float(x))
                or not math.isfinite(float(y))
            ):
                raise EditError(
                    "insertion 需要有效的 uid、x、y",
                    code="invalid_insertion",
                )
            record = self._record(uid)
            self._require_editable(record, action)
            return record, (float(x), float(y))

        line_target = str(command.get("line_target", "")).strip()
        if line_target:
            line = self._document.resolve_edit_target(line_target, selected_uid)
        else:
            endpoint_names = command.get("endpoint_names", [])
            if action == "insert_station" and isinstance(endpoint_names, list) and len(endpoint_names) == 2:
                line = self._document.infer_insertion_line(
                    [str(name) for name in endpoint_names]
                )
            elif selected_uid:
                line = self._record(selected_uid)
            else:
                raise NeedsClarificationError(
                    "无法确定串入线路；请提供两个既有端点、具体馈线段/母线名称，或先选中线路",
                    details={"missing_constraints": ["串入线路"]},
                )
        self._require_editable(line, action)
        return line, self._document.line_point(
            line.uid, command.get("position", "middle")
        )

    def _apply_insertion(
        self,
        action: str,
        command: dict[str, Any],
        line_uid: str,
        point: tuple[float, float],
        *,
        allow_tight_space: bool,
    ) -> Any:
        if action == "insert_serial":
            return self._document.insert_serial_device(
                line_uid,
                point,
                str(command.get("device_type", "")),
                str(command.get("object_name", "")),
            )
        if action == "insert_chain":
            devices = [
                {
                    "device_type": str(item.get("device_type", "")),
                    "object_name": str(item.get("object_name", "")),
                }
                for item in self._dict_list(command.get("devices"), "devices")
            ]
            return self._document.insert_device_chain(line_uid, point, devices)

        bays: list[dict[str, Any]] = []
        for item in self._dict_list(command.get("bays"), "bays"):
            bay: dict[str, Any] = {
                "device_type": str(item.get("device_type", "")),
                "object_name": str(item.get("object_name", "")),
                "role": str(item.get("role", "")),
            }
            attachment = item.get("attachment")
            if isinstance(attachment, dict):
                bay["attachment"] = {
                    "kind": str(attachment.get("kind", "")),
                    "object_name": str(attachment.get("object_name", "")),
                }
            bays.append(bay)
        endpoint_names = command.get("endpoint_names", [])
        if not isinstance(endpoint_names, list):
            raise EditError("endpoint_names 必须是列表", code="invalid_command")
        return self._document.insert_station(
            line_uid,
            point,
            str(command.get("station_name", "")),
            [],
            [str(item) for item in endpoint_names],
            bays,
            str(command.get("busbar_position", "top")),
            allow_corridor_crossing=allow_tight_space,
        )

    @staticmethod
    def _dict_list(value: Any, field: str) -> list[dict[str, Any]]:
        if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
            raise EditError(
                f"{field} 必须是对象列表",
                code="invalid_command",
                details={"field": field},
            )
        return [dict(item) for item in value]

    @staticmethod
    def _dict_value(value: Any, field: str) -> dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise EditError(
                f"{field} 必须是字典",
                code="invalid_command",
                details={"field": field},
            )
        return dict(value)

    def _result(
        self,
        *,
        created: list[str] | None = None,
        deleted: list[str] | None = None,
        affected: list[str] | None = None,
        warnings: list[str] | None = None,
        message: str,
        **extra: Any,
    ) -> dict[str, Any]:
        result = {
            "revision": self.revision,
            "created": created or [],
            "deleted": deleted or [],
            "affected": affected or [],
            "warnings": warnings or [],
            "message": message,
        }
        result.update(extra)
        return result

    @staticmethod
    def _translate_error(exc: Exception, code: str | None = None) -> EditError:
        if isinstance(exc, EditError):
            return exc
        if isinstance(exc, KeyError):
            return EditError(
                f"找不到 SVG 图元：{exc.args[0] if exc.args else ''}",
                code=code or "unknown_uid",
            )
        if isinstance(exc, ValueError):
            return EditError(str(exc), code=code or "invalid_edit")
        return EditError(str(exc), code=code or "edit_failed")
