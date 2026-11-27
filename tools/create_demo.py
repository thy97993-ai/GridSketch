"""Create synthetic, redistributable data without reading external datasets."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def create_demo():
    destination = ROOT / 'examples/demo'
    sql = destination / 'sql'
    sql.mkdir(parents=True, exist_ok=True)
    registry = json.loads((ROOT / 'public/src/grid_model/resources/schema_registry.v1.json').read_text(encoding='utf-8'))
    rows = {table['name']: [] for table in registry['tables']}
    def add(table, **values):
        rows[table].append(values)
    add('JBS_ZWSUBSTATION', ST_ID='DEMO-SUB', ST_NAME='示例变电站', TOP_AC_VOLTAGE_TYPE='V110')
    for code, name in [('V10', '10kV'), ('V110', '110kV')]:
        add('JBS_VOLTAGETYPE', VOLTAGE_ID=code, VOLTAGE_NAME=name)
    for index, (code, name) in enumerate([('1710', '母线'), ('1705', '断路器'), ('1706', '负荷开关'), ('1708', '隔离开关'), ('1703', '配电变压器'), ('1301', '主网母线')]):
        add('JBS_ZD_OBJECT', OBJ_ID=str(index + 1), OBJ_CODE=code, OBJ_CNNAME=name, OBJ_ENNAME='SyntheticDevice')
    for feeder, label in [('DEMO-A', '示例馈线A'), ('DEMO-B', '示例馈线B')]:
        add('JBS_PWFEEDERLINE', LINE_ID=feeder, LINE_NAME=label, START_ST_ID='DEMO-SUB', VOLTAGE_TYPE='V10')
        add('JBS_ZWLINEEND', LINEEND_ID=feeder, LINEEND_NAME=label+'出口', VOLTAGE_TYPE='V10', ST_ID='DEMO-SUB')
    add('JBS_ZWEQUIPINFO', EQUIP_ID='SUB-BUS', EQUIP_NAME='示例主网母线', EQUIP_TYPE='1301', ST_ID='DEMO-SUB', VOLTAGE_TYPE='V110')
    for ident, equipment in [('Z1', 'SUB-BUS'), ('Z2', 'DEMO-A'), ('Z3', 'DEMO-B')]:
        add('JBS_ZWTERMINAL', ID=ident, EQUIP_ID=equipment, CONNECTIVITYNODE_ID='SUB-N1')
    devices = [
        ('BUS-A', '示例A母线', '1710', 'DEMO-A', ['A0']),
        ('SW-A', '示例A出线开关', '1705', 'DEMO-A', ['A0', 'A1']),
        ('SW-A1', '示例A分支开关', '1706', 'DEMO-A', ['A1', 'A2']),
        ('TX-A1', '示例A配变一', '1703', 'DEMO-A', ['A2', 'A3']),
        ('SW-A2', '示例A备用开关', '1706', 'DEMO-A', ['A1', 'A4']),
        ('TX-A2', '示例A配变二', '1703', 'DEMO-A', ['A4', 'A5']),
        ('BUS-B', '示例B母线', '1710', 'DEMO-B', ['B0']),
        ('SW-B', '示例B出线开关', '1705', 'DEMO-B', ['B0', 'B1']),
        ('SW-B1', '示例B分支开关', '1706', 'DEMO-B', ['B1', 'B2']),
        ('TX-B1', '示例B配变一', '1703', 'DEMO-B', ['B2', 'B3']),
        ('SW-TIE', '示例联络开关', '1706', 'DEMO-A', ['A1', 'B1']),
    ]
    for suffix in ('A', 'B'):
        add('JBS_PWROOM', ROOM_ID='ROOM-'+suffix, ROOM_NAME='示例'+suffix+'开关站', TOP_VOLTAGE_TYPE='V10', FEEDER_ID='DEMO-'+suffix, TYPE='1')
    for equipment, name, kind, feeder, nodes in devices:
        room = ('ROOM-A' if equipment in {'SW-A1', 'SW-A2', 'TX-A1', 'TX-A2'} else
                'ROOM-B' if equipment in {'SW-B1', 'TX-B1'} else None)
        add('JBS_PWEQUIPINFO', EQUIP_ID=equipment, EQUIP_NAME=name, EQUIP_TYPE=kind, VOLTAGE_TYPE='V10', FEEDER_ID=feeder, DSUBSTATION_ID=room)
        for index, node in enumerate(nodes):
            add('JBS_PWTERMINAL', ID=f'{equipment}-T{index+1}', EQUIP_ID=equipment, CONNECTIVITYNODE_ID=node)
        if kind in {'1705', '1706', '1708'}:
            add('JBS_PWREAL', NUM=equipment, TRAN_ID=equipment, DATA_DATE='2026-01-01 00:00:00', POINT='0' if equipment == 'SW-TIE' else '1', FEEDER_ID=feeder, BDZ_ID='DEMO-SUB')
    def literal(value):
        return 'NULL' if value is None else "'" + str(value).replace("'", "''") + "'"
    schema_statements = []
    for table in registry['tables']:
        columns = table['columns']
        definitions = ',\n'.join('  "'+column['name']+'" '+column['sql_type']+(' NOT NULL' if not column['nullable'] else '') for column in columns)
        for key in table.get('keys', []):
            if key['kind'] == 'declared_primary':
                definitions += ',\n  PRIMARY KEY (' + ', '.join(chr(34)+c+chr(34) for c in key['columns']) + ')'
        text = '-- Synthetic example data, MIT licensed.\nCREATE TABLE "EQUIP"."'+table['name']+'" (\n'+definitions+'\n);\n'
        schema_statements.append(text)
        text = '-- Synthetic example rows, MIT licensed.\n'
        names = ', '.join('"'+column['name']+'"' for column in columns)
        for record in rows[table['name']]:
            values = ', '.join(literal(record.get(column['name'])) for column in columns)
            text += f'INSERT INTO "EQUIP"."{table["name"]}" ({names}) VALUES ({values});\n'
        (sql / f'{table["name"]}.sql').write_text(text, encoding='utf-8')
    (sql/'schema.sql').write_text('\n'.join(schema_statements), encoding='utf-8')
    def side(node, feeder, adjacent, bus):
        return {'node_id': node, 'adjacent_equipment_ids': adjacent,
                'feeder_ids': [feeder], 'source_node_ids': [bus],
                'representative_path': ['N:'+node, 'E:'+adjacent[0], 'N:'+bus]}
    catalog = {
        'schema_name': 'gridsketch.feeder-ties', 'schema_version': '1.0.0',
        'run_id': 'demo', 'snapshot_id': 'v1', 'source_status': 'synthetic',
        'feeders': [dict(feeder_id=feeder, feeder_name=name, station_id='DEMO-SUB', station_name='示例变电站') for feeder, name in [('DEMO-A', '示例馈线A'), ('DEMO-B', '示例馈线B')]],
        'relations': [{
            'relation_id': 'DEMO-TIE', 'switch_id': 'SW-TIE', 'switch_name': '示例联络开关', 'switch_type': '1706',
            'room_id': None, 'room_name': None,
            'feeder_a': {'feeder_id': 'DEMO-A', 'feeder_name': '示例馈线A'},
            'feeder_b': {'feeder_id': 'DEMO-B', 'feeder_name': '示例馈线B'},
            'side_a': side('A1', 'DEMO-A', ['SW-A'], 'A0'),
            'side_b': side('B1', 'DEMO-B', ['SW-B'], 'B0'),
            'operating_state': 'open', 'operating_basis': 'telemetry',
            'classification': 'confirmed_open_tie', 'display_eligible': True, 'confirmed_identity': True,
            'identity_basis': 'Explicit synthetic connection between two feeders',
            'state_evidence': {'source': 'synthetic_telemetry', 'conflict': False, 'defaulted': False, 'observation_time': None, 'source_row_ids': [], 'raw_values': ['0']},
        }],
    }
    (destination/'feeder-ties.json').write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest = {'schema_version': 1, 'name': '自建示例配电网',
                'selection': {'run_id': 'demo', 'snapshot_id': 'v1', 'run_status': 'synthetic'},
                'paths': {'sql_dir': 'sql', 'feeder_tie_catalog': 'feeder-ties.json'}}
    (destination/'project.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Synthetic example created:', destination)


if __name__ == '__main__':
    create_demo()
