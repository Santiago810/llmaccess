# 常见问题

[返回 README](../README.md) · [English](troubleshooting.en.md)

| 问题 | 处理方法 |
|---|---|
| 找不到 `llmaccess` 命令 | 确认已激活安装包的虚拟环境；也可使用 `python -m llmaccess --help`。 |
| `init` 提示配置已存在 | 直接编辑已有配置；初始化命令不会覆盖文件，也无需每次运行前执行。 |
| YAML 引用变量缺失 | 为 `${VAR}` 提供 `environment` 值或环境变量，或改为直接写字段值。 |
| 修改 YAML 后仍使用旧地址或模型 | 检查 `LLMACCESS_CONFIG`、`LLMACCESS_MODEL_<alias>` 和同名进程变量是否覆盖文件配置。 |
| 列得出别名，但请求失败 | 别名查询不验证连接和鉴权；检查实际模型名、端点、密钥及协议是否匹配。 |
| 项目 `.env` 中的密钥没有生效 | 从项目目录运行，确保变量名与 YAML 引用一致；检查同名进程变量是否覆盖 `.env`，以及是否传入了隔离环境的 `env={}`。 |
