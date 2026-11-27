# Python API

在项目根目录运行脚本或将该目录加入 Python 搜索路径。

## 生成图形

```python
from gridsketch_api import generate_diagram

result = generate_diagram("examples/demo/project.json", "single_line", "DEMO-A")
print(result["svg_path"], result["json_path"])
```

图形类型：`single_line`、`tie_relation`、`station_total`、`supply_trace`。示例目标分别可用 `DEMO-A`、`DEMO-A`、`DEMO-SUB`、`TX-A1`。

## 编辑与撤销

```python
from pathlib import Path
from gridsketch_api import open_edit_session

session = open_edit_session("examples/demo/editable-network.svg")
session.apply(
    {"action": "insert_serial", "device_type": "breaker", "object_name": "新增示例开关"},
    selected_uid="LINE-A",
    insertion={"uid": "LINE-A", "x": 240.0, "y": 210.0},
)
session.undo()
session.delete("SW-DEMO")
Path("output").mkdir(exist_ok=True)
Path("output/edited.svg").write_bytes(session.to_bytes())
```

结构化接口使用英文设备类型，例如 `breaker`；中文编辑指令由界面的本地解析器转换。仅对可编辑记录执行操作，可先调用 `session.records()` 查询。

## 标准化

```python
from gridsketch_api import standardize_svg

result = standardize_svg("examples/demo/editable-network.svg", "output/standardized.svg")
print(result)
```

输出必须与输入使用不同文件。处理失败会抛出异常，不返回成功状态。
