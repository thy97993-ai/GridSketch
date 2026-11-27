"""Revision-guarded SVG/model transactions and portable result bundles."""
from datetime import datetime, timezone
import json
import getpass
from pathlib import Path
from grid_runtime.paths import application_root, resource_path, is_compiled
import shutil
import sys
import tempfile
from uuid import uuid4
import xml.etree.ElementTree as ET

from .service import EditSession, EditError
from .model_projection import (EQUIPMENT, TERMINAL, ROOM, oid, reserve_ids,
                               terminal_binding, plan_model_change, unique)

NS='urn:gridsketch-workbench:joint-edit:1'
MANIFEST='joint-edit.json'


def _file_state(directory):
    """Ordinary file stamps detect external writes while a model is bound."""
    root=Path(directory)
    return {str(path.relative_to(root)):(path.stat().st_mtime_ns,path.stat().st_size)
            for path in root.rglob('*') if path.is_file()}


def detached_svg(raw):
    """A standalone SVG export must not advertise a missing adjacent bundle."""
    root=ET.fromstring(raw)
    for parent in root.iter():
        for child in list(parent):
            if child.tag=='{'+NS+'}binding':parent.remove(child)
    return ET.tostring(root,encoding='utf-8',xml_declaration=True)


def _public():
    # Same installed public package for CLI and desktop consumers.
    public=str(application_root()/'public'/'src')
    if public not in sys.path:sys.path.insert(0,public)
    from grid_model import load_project_context
    return load_project_context


class JointEditSession(EditSession):
    def __init__(self, source: bytes):
        super().__init__(source)
        self._workspace=None
        self._defaults={}
        self._joint_history=[]
        self._journal=[]
        self._inherited_operations=[]
        self._parent_version=None
        self._status_cache=None
        self._source_stamp=None
        self._bound_root=None
        self._bound_root_stamp=None

    def bind_model(self, directory, defaults=None):
        with self._lock:
            if self._undo_depth or self._journal:
                raise EditError('请保存或撤销当前编辑后再绑定模型',code='model_binding_dirty')
            directory=Path(directory).resolve()
            bound_root=directory.parent if (directory.parent/MANIFEST).is_file() else directory
            root_stamp=_file_state(bound_root)
            stamp=_file_state(directory)
            context=_public()(directory,strict=False)
            if stamp!=_file_state(directory):
                raise EditError('模型读取期间发生外部修改，请重新绑定',code='model_changed')
            from services.model_edit import SqlWorkspace
            workspace=SqlWorkspace(context)
            devices,groups,pins,terms=terminal_binding(self._document,workspace.tables)
            existing=set(unique(workspace.tables.get(EQUIPMENT,[]),'EQUIP_ID'))
            matched=sum(oid(r) in existing for r in devices.values())
            if not matched:
                raise EditError('所选模型没有与当前SVG匹配的设备，请检查数据版本',code='model_binding_mismatch')
            self._workspace=workspace
            self._source_stamp=stamp
            self._bound_root=bound_root
            self._bound_root_stamp=root_stamp
            self._defaults={k:str(v) for k,v in (defaults or {}).items() if v not in (None,'')}
            self.revision+=1
            return self.model_status()

    def configure_defaults(self, values):
        """Future-operation defaults; changing them never rewrites old devices."""
        with self._lock:
            self._defaults={k:str(v) for k,v in values.items() if v not in (None,'')}
            self.revision+=1
            return self.model_status()

    def model_status(self):
        with self._lock:
            if self._workspace is None:return {'bound':False,'changes':0,'revision':self.revision}
            if self._status_cache and self._status_cache['revision']==self.revision:
                return dict(self._status_cache)
            tables=self._workspace.tables
            devices,groups,pins,terms=terminal_binding(self._document,tables)
            existing=set(unique(tables.get(EQUIPMENT,[]),'EQUIP_ID'))
            matched=sum(oid(r) in existing for r in devices.values())
            self._status_cache={'bound':True,'dataset_root':str(self._workspace.context.metadata.dataset_root),
                    'matched':matched,'unresolved':len(devices)-matched,
                    'unresolved_terminal_sides':sum(len(g) for g in groups)-len(pins),
                    'changes':len(self._workspace.changes()),'revision':self.revision,
                    'version_id':self._parent_version,'defaults':dict(self._defaults)}
            return dict(self._status_cache)

    def _joint_operation(self, operation, description):
        if self._workspace is None:return operation()
        old_doc=self._document;old_workspace=self._workspace
        old_revision=self.revision;old_depth=self._undo_depth
        old_journal=list(self._journal)
        candidate=self._clone_document()
        candidate_workspace=old_workspace.clone()
        reserve_ids(candidate,candidate_workspace.tables)
        self._document=candidate
        try:
            result=operation()
            summary=plan_model_change(old_doc,candidate,candidate_workspace,self._defaults)
            # Resolve physical row targets before accepting either half.
            candidate_workspace.changes()
        except Exception as exc:
            self._document=old_doc;self.revision=old_revision;self._undo_depth=old_depth
            if isinstance(exc,EditError):raise
            raise EditError(str(exc),code='joint_edit_rejected') from exc
        self._workspace=candidate_workspace
        self._joint_history.append((old_doc,type(old_workspace),old_workspace.snapshot(),old_journal))
        self._joint_history=self._joint_history[-20:]
        self._undo_depth=len(self._joint_history)
        self._journal.append({'transaction_id':uuid4().hex,'operation':description,'editor':self._defaults.get('EDITOR',getpass.getuser()),'time':datetime.now(timezone.utc).isoformat(),
                              'revision':self.revision,'summary':summary})
        result['model_changes']=summary
        result['message']+='；图形与后台模型已同步更新'
        if summary['archived_measurements']:
            result['warnings'].append(f"已归档 {len(summary['archived_measurements'])} 条被删设备运行记录，随成果包保存。")
        return result

    def apply(self, command, selected_uid=None, insertion=None, expected_revision=None, allow_tight_space=False):
        with self._lock:
            return self._joint_operation(lambda:super(JointEditSession,self).apply(
                command,selected_uid,insertion,expected_revision,allow_tight_space),dict(command))

    def delete(self, uid, mode='network', expected_revision=None, reconnect='default'):
        with self._lock:
            return self._joint_operation(lambda:super(JointEditSession,self).delete(
                uid,mode,expected_revision,reconnect),{'action':'delete','uid':uid,'mode':mode,'reconnect':reconnect})

    def deletion_plan(self,uid,reconnect='default'):
        with self._lock:
            plan=super().deletion_plan(uid,reconnect)
            if self._workspace is not None:
                ids={oid(self._document.records[u]) for u in plan['delete_uids'] if u in self._document.records}
                history=sum(r.get('TRAN_ID') in ids for r in self._workspace.tables.get('JBS_PWREAL',[]))
                plan['warnings'].append('同时更新后台设备、端子及连接关系。')
                if history:plan['warnings'].append(f'{history} 条运行记录将归档至成果包。')
            return plan

    def undo(self):
        with self._lock:
            if self._workspace is None:return super().undo()
            if not self._joint_history:return self._result(message='没有可撤销的操作',undone=False)
            before=set(self._document.records)
            doc,workspace_type,snapshot,journal=self._joint_history[-1]
            workspace=workspace_type.from_snapshot(snapshot)
            self._joint_history.pop()
            self._document,self._workspace,self._journal=doc,workspace,journal
            self._undo_depth=len(self._joint_history);self.revision+=1
            after=set(self._document.records)
            return self._result(created=sorted(after-before),deleted=sorted(before-after),
                                affected=sorted(before^after),undone=True,
                                message='已同时撤销图形与后台模型修改')

    def save_bundle(self,target_dir,svg_bytes=None,source_name='diagram.svg',*,update_bound_model=False):
        with self._lock:
            if self._workspace is None:raise ValueError('尚未绑定后台模型')
            target=Path(target_dir).resolve()
            source=Path(self._workspace.context.metadata.dataset_root).resolve()
            if target.exists() or target==source or source in target.parents:
                raise ValueError('请选择源模型目录之外的新成果版本目录')
            repo=application_root()
            protected=(repo/'dataset').resolve()
            if target==protected or protected in target.parents:raise ValueError('原始数据目录不可写')
            if update_bound_model and self._source_stamp!=_file_state(source):
                raise ValueError('绑定模型已被外部修改，请重新加载后再更新；未覆盖任何数据')
            update_root=source
            # A model in an existing joint bundle must travel with its SVG and
            # manifest; writing its sql/ alone would break that bundle.
            if update_bound_model and (source.parent/MANIFEST).is_file():
                previous=json.loads((source.parent/MANIFEST).read_text(encoding='utf-8'))
                if previous.get('schema')!=1 or previous.get('sql')!='sql' or source.name!='sql':
                    raise ValueError('绑定模型的联合成果结构无法识别，请创建新副本')
                previous_svg=previous.get('svg','')
                if not previous_svg or Path(previous_svg).name!=previous_svg or Path(previous_svg).suffix.lower()!='.svg':
                    raise ValueError('绑定成果中的SVG路径无效，请创建新副本')
                update_root=source.parent
                if target==update_root or update_root in target.parents:
                    raise ValueError('新成果目录必须位于待更新的联合成果目录之外')
            if update_bound_model and (update_root!=self._bound_root or self._bound_root_stamp!=_file_state(update_root)):
                raise ValueError('绑定数据或关联成果已被外部修改，请重新加载后再更新')
            name=Path(source_name).name
            if Path(name).suffix.lower()!='.svg':name='diagram.svg'
            target.parent.mkdir(parents=True,exist_ok=True)
            stage=Path(tempfile.mkdtemp(prefix='.joint-',dir=target.parent))
            version=uuid4().hex
            replacement=None
            backup=update_root.with_name(update_root.name+'.before-edit-'+version) if update_bound_model else None
            source_moved=False
            rebased=None
            try:
                self._workspace.write_copy(stage/'sql')
                _public()(stage/'sql',strict=False)
                root=ET.fromstring(svg_bytes if svg_bytes is not None else self.to_bytes())
                # Save only the accepted model graph, even when the workbench
                # adds its independent document/version metadata.
                actual=ET.fromstring(self.to_bytes())
                def references(tree):
                    return sorted(tuple(sorted(n.attrib.items())) for n in tree.iter()
                                  if n.tag.rsplit('}',1)[-1] in {'PSR_Ref','GLink_Ref'})
                if references(root)!=references(actual):
                    raise ValueError('待保存SVG的设备与连接关系不属于当前联合编辑版本')
                actual_by_id={n.get('id'):n for n in actual.iter() if n.get('id')}
                supplied_by_id={n.get('id'):n for n in root.iter() if n.get('id')}
                for uid,node in actual_by_id.items():
                    if node.get('data-model-terminals') and uid in supplied_by_id:
                        supplied_by_id[uid].set('data-model-terminals',node.get('data-model-terminals'))
                for parent in root.iter():
                    for child in list(parent):
                        if child.tag=='{'+NS+'}binding':parent.remove(child)
                metadata=ET.SubElement(root,'{http://www.w3.org/2000/svg}metadata')
                ET.SubElement(metadata,'{'+NS+'}binding',{'manifest':MANIFEST,'version':version})
                (stage/name).write_bytes(ET.tostring(root,encoding='utf-8',xml_declaration=True))
                changes=self._workspace.changes()
                (stage/'changes.json').write_text(json.dumps({'changes':changes,'operations':self._inherited_operations+self._journal},ensure_ascii=False,indent=2),encoding='utf-8')
                archived=[row for event in self._inherited_operations+self._journal for row in event['summary'].get('archived_measurements',[])]
                (stage/'archived-measurements.json').write_text(json.dumps(archived,ensure_ascii=False,indent=2),encoding='utf-8')
                manifest={'schema':1,'version_id':version,'parent_version_id':self._parent_version,
                          'svg':name,'sql':'sql','changes':'changes.json','defaults':self._defaults,
                          'created_at':datetime.now(timezone.utc).isoformat(),'revision':self.revision}
                if update_bound_model:
                    manifest['model_save_mode']='update_bound_model'
                    manifest['updated_model_directory']=str(source)
                    manifest['model_backup_directory']=str(backup)
                (stage/MANIFEST).write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
                if update_bound_model:
                    # A same-volume staged replacement makes the model switch a
                    # pair of renames. The previous directory is retained intact.
                    replacement=Path(tempfile.mkdtemp(prefix='.model-edit-',dir=update_root.parent))
                    if update_root!=source:
                        shutil.copytree(update_root,replacement,dirs_exist_ok=True)
                        shutil.copytree(stage/'sql',replacement/'sql',dirs_exist_ok=True)
                        for record_name in ('changes.json','archived-measurements.json'):
                            shutil.copy2(stage/record_name,replacement/record_name)
                        shutil.copy2(stage/name,replacement/previous_svg)
                        (replacement/MANIFEST).write_text(json.dumps(
                            dict(manifest,svg=previous_svg),ensure_ascii=False,indent=2),encoding='utf-8')
                    else:
                        shutil.copytree(stage/'sql',replacement,dirs_exist_ok=True)
                    if self._bound_root_stamp!=_file_state(update_root):
                        raise ValueError('保存期间绑定模型发生外部修改，已停止覆盖')
                    update_root.rename(backup)
                    source_moved=True
                    replacement.rename(update_root)
                    from services.model_edit import SqlWorkspace
                    rebased=SqlWorkspace(_public()(source,strict=False))
                    stamp=_file_state(source)
                    root_stamp=_file_state(update_root)
                stage.rename(target)
            except Exception:
                if source_moved:
                    try:
                        if update_root.exists():
                            update_root.rename(replacement)
                        backup.rename(update_root)
                    except OSError as rollback_error:
                        raise RuntimeError(f'恢复绑定模型失败，请保留并从备份恢复：{backup}；{rollback_error}') from rollback_error
                # Only the newly created staging directory belongs to this call.
                shutil.rmtree(stage,ignore_errors=True)
                if replacement is not None and replacement.exists():
                    shutil.rmtree(replacement,ignore_errors=True)
                raise
            if rebased is not None:
                self._workspace=rebased
                self._source_stamp=stamp
                self._bound_root_stamp=root_stamp
                self._inherited_operations+=self._journal
                self._journal=[]
                self._joint_history=[]
                self._undo_depth=0
            self._parent_version=version
            self._status_cache=None
            return {'svg_path':str(target/name),'manifest_path':str(target/MANIFEST),
                    'dataset_root':str(target/'sql'),'version_id':version,'model_status':self.model_status(),
                    'updated_model_directory':str(source) if update_bound_model else '',
                    'model_backup_directory':str(backup) if backup else ''}


def open_bound_session(raw,svg_path):
    session=JointEditSession(raw)
    root=ET.fromstring(raw)
    marker=next((n for n in root.iter() if n.tag=='{'+NS+'}binding'),None)
    if marker is None:return session
    base=Path(svg_path).resolve().parent
    if marker.get('manifest')!=MANIFEST:raise EditError('联合成果关联文件无效',code='broken_bundle')
    try:
        manifest=json.loads((base/MANIFEST).read_text(encoding='utf-8'))
        sql=(base/manifest['sql']).resolve()
        if manifest.get('schema')!=1 or manifest['version_id']!=marker.get('version') or base not in sql.parents:
            raise ValueError('版本或SQL路径不匹配')
        if manifest['svg']!=Path(svg_path).name:raise ValueError('SVG文件名与成果版本不匹配')
        session.bind_model(sql,manifest.get('defaults'))
        session._parent_version=manifest['version_id']
        operations=json.loads((base/'changes.json').read_text(encoding='utf-8')).get('operations',[])
        if not isinstance(operations,list):raise ValueError('修改记录格式错误')
        session._inherited_operations=operations
        session._status_cache=None
    except (OSError,ValueError,KeyError) as exc:
        raise EditError(f'联合成果无法恢复模型绑定：{exc}',code='broken_bundle') from exc
    return session
