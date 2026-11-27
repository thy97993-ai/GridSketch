"""Behavior checks for the independent public functions and input policies."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gridsketch_api import generate_diagram, open_edit_session, standardize_svg


class CoreFunctions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT/'output').mkdir(exist_ok=True)

    def test_four_diagram_types(self):
        for kind, target in [('single_line', 'DEMO-A'), ('tie_relation', 'DEMO-A'),
                             ('station_total', 'DEMO-SUB'), ('supply_trace', 'TX-A1')]:
            with self.subTest(kind=kind):
                result = generate_diagram(ROOT/'examples/demo/project.json', kind, target)
                svg = Path(result['svg_path'])
                self.assertGreater(svg.stat().st_size, 1000)
                self.assertTrue(ElementTree.parse(svg).getroot().tag.endswith('svg'))
                self.assertTrue(Path(result['json_path']).is_file())

    def test_delete_and_undo(self):
        session = open_edit_session(ROOT/'examples/demo/editable-network.svg')
        before = {record['uid'] for record in session.records()}
        session.delete('SW-DEMO')
        self.assertNotIn('SW-DEMO', {record['uid'] for record in session.records()})
        self.assertTrue(session.undo()['undone'])
        self.assertEqual(before, {record['uid'] for record in session.records()})

    def test_insert_device_and_undo(self):
        session = open_edit_session(ROOT/'examples/demo/editable-network.svg')
        result = session.apply(
            {'action': 'insert_serial', 'device_type': 'breaker', 'object_name': '新增示例开关'},
            selected_uid='LINE-A', insertion={'uid': 'LINE-A', 'x': 240.0, 'y': 210.0})
        self.assertTrue(result['created'])
        self.assertTrue(any(record['display_name'] == '新增示例开关' for record in session.records()))
        self.assertTrue(session.undo()['undone'])

    def test_svg_standardization(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'output') as temporary:
            target = Path(temporary)/'standardized.svg'
            result = standardize_svg(ROOT/'examples/demo/editable-network.svg', target)
            self.assertTrue(Path(result['path']).is_file())
            self.assertTrue(ElementTree.parse(target).getroot().tag.endswith('svg'))

    def test_missing_telemetry_stays_unknown(self):
        from grid_model.switch_state import resolve_switch_operating_state_rows
        state = resolve_switch_operating_state_rows('EXAMPLE-SW', [])
        self.assertEqual('unknown', state.operating_state)
        self.assertFalse(state.assumed)

    def test_model_without_telemetry_can_generate(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'output') as temporary:
            model = Path(temporary)/'model'
            shutil.copytree(ROOT/'examples/demo', model)
            (model/'sql/JBS_PWREAL.sql').write_text('-- No telemetry supplied.\n', encoding='utf-8')
            result = generate_diagram(model/'project.json', 'single_line', 'DEMO-A')
            self.assertTrue(Path(result['svg_path']).is_file())

    def test_input_type_code_is_preserved(self):
        from grid_model import load_canonical_tables
        with tempfile.TemporaryDirectory(dir=ROOT/'output') as temporary:
            model = Path(temporary)/'sql'
            shutil.copytree(ROOT/'examples/demo/sql', model)
            path = model/'JBS_ZWEQUIPINFO.sql'
            path.write_text(path.read_text(encoding='utf-8').replace("'1301'", "'1312'"), encoding='utf-8')
            result = load_canonical_tables(model)
            table = next(table for table in result.tables.tables if table.name == 'JBS_ZWEQUIPINFO')
            row = next(table.iter_rows())
            self.assertEqual('1312', row.get('EQUIP_TYPE'))


if __name__ == '__main__':
    (ROOT/'output').mkdir(exist_ok=True)
    unittest.main()
