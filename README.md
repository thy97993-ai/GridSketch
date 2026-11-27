# GridSketch 配电图工坊

GridSketch 是面向配电网模型和 SVG 图纸的桌面工具，提供模型驱动绘图、交互式设备编辑和布局优化。基础功能在本地运行，不需要账号或 API 密钥。

## 三项核心功能

| 功能 | 输入 | 输出 |
| --- | --- | --- |
| 模型驱动绘图 | 公开说明的 SQL 表结构；联络图另需关系文件 | 单馈线图、馈线联络图、全站联络图、电源追溯图及 JSON |
| 交互式设备编辑 | 带显式双向 GLink 连接和设备元数据的电气 SVG | 增删设备、撤销操作、另存图纸；绑定匹配模型后可联合保存 |
| SVG 布局优化 | 支持的电气图纸 | 标准化结果、布局结果及处理提示 |

本工具不承诺对任意 SVG 或任意数据库表结构自动适配。生成图与带连接信息的可编辑图属于不同输入格式，支持范围见 [使用说明](docs/usage.md)。

## 快速开始

Windows 独立程序包：完整解压后双击 `GridSketch.exe`。请保留 `_internal` 和所有同级文件。

源码运行：使用 Python 3.11，在本目录执行：

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe launch.py
```

也可依次运行 `setup.cmd`、`start.cmd`。安装依赖需要联网，安装后的基础功能可离线使用。

## 自建示例

- 工具栏“布局示例”：打开自建的电气 SVG，点击“标准化美化”并另存结果。
- 工具栏“编辑示例”：开启编辑模式，选择“示例开关”，执行删除和撤销；也可在线路中设置串入点后新增设备。
- 工具栏“模型绘图”：选择“自建示例配电网”，选择图形类型和对象，点击“生成 SVG”。

示例数据位于 `examples/demo`，使用虚构设备、站名和连接，不包含外部提供的运行数据。可以运行 `python tools/create_demo.py` 重建 SQL 和关系文件。

## 给其他程序调用

```python
from gridsketch_api import generate_diagram, open_edit_session, standardize_svg

result = generate_diagram("examples/demo/project.json", "single_line", "DEMO-A")
print(result["svg_path"])

session = open_edit_session("examples/demo/editable-network.svg")
session.delete("SW-DEMO")
session.undo()

standardize_svg("examples/demo/editable-network.svg", "output/standardized.svg")
```

详见 [输入格式](docs/input-format.md) 和 [API 使用](docs/api.md)。

## 许可与依赖

本项目发布的自有代码及自建示例采用 MIT 许可证；第三方库和运行时按各自许可证分发，不纳入 MIT 再许可。完整说明见 [LICENSE](LICENSE)、[第三方声明](THIRD_PARTY_NOTICES.md) 和 `THIRD_PARTY_LICENSES`。

可选在线解析功能需要自行配置服务和密钥；项目不附带任何可用密钥。使用情况说明见 [AI 辅助使用说明](docs/ai-usage.md)。

## 开发与验证

```powershell
python -m unittest discover -s tests -v
python -m pip install pyinstaller==6.22.3
python tools/build_windows.py
```

当前发布版本为 `0.1.1`。已知限制、验证范围与版本变化见 [使用说明](docs/usage.md) 和 [版本记录](CHANGELOG.md)。
