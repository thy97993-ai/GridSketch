# 输入格式

## 项目文件

路径相对于项目文件所在目录解析，可将整个示例目录复制到其他位置后使用。

```json
{
  "schema_version": 1,
  "name": "我的配电网",
  "selection": {"run_id": "my-project", "snapshot_id": "v1"},
  "paths": {"sql_dir": "sql", "feeder_tie_catalog": "feeder-ties.json"}
}
```

`run_id` 和 `snapshot_id` 是项目及数据版本标签，用于将关系文件与输入版本对应，不要求存在历史运行、评分结果或快照目录。

## SQL 模型

SQL 目录中使用 `schema.sql` 存放建表语句，其他 `.sql` 文件存放 INSERT。也接受以 `date.sql` 命名的建表文件。声明的表可以为空。

完整表结构见 `examples/demo/sql/schema.sql` 和 `public/src/grid_model/resources/schema_registry.v1.json`。主要表包括设备 `JBS_PWEQUIPINFO`、端子 `JBS_PWTERMINAL`、馈线 `JBS_PWFEEDERLINE`、站房 `JBS_PWROOM` 和遥信 `JBS_PWREAL`。主网与类型字典表的字段以示例结构为准。

设备 ID、端子连接节点、馈线和站房引用需保持一致。遥信 POINT 使用 `0` 表示分位、`1` 表示合位；没有观测不等于合位。工具不改写输入的设备类型编码，不合并原始观测记录。

## 联络关系

馈线联络图、全站图另读 `feeder-ties.json`。采用 `gridsketch.feeder-ties` 格式，示例完整列出两端馈线、联络开关、连接节点和状态证据。关系文件的项目及版本标签须与项目文件一致。

该文件是用户显式提供的关系，不是工具对任意输入自动识别的结果。请从有权使用的模型信息构建，参照随附自建示例填写。

## 可编辑 SVG

使用独立电气图层、设备组、PSR_Ref 元数据、双向 GLink_Ref 和 terminal-index 端子位置。最小工作示例为 `examples/demo/editable-network.svg`。普通图形元素或缺少连接证据的生成对象可以查看，不能据此执行事务式拓扑编辑。
