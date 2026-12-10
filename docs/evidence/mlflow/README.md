# MLflow 证据归档

来源：`assignment1-basics/mlflow.db`（原始 SQLite，18 MB，**未入库**，本地备份于 `~/backups/`）
生成时间：2026-12-10
生成方式：只读连接 `mlflow.db`，导出表内容

| 文件 | 内容 | 行数 |
|---|---|---|
| `mlflow_runs.csv` | runs 表 | 43 |
| `mlflow_params.csv` | params 表 | 2,243 |
| `mlflow_metrics.csv.gz` | metrics 表（gzip） | 61,199 |
| `mlflow_artifacts_manifest.csv` | artifact 清单（含 sha256） | 211 |

**边界声明**：
- 这些 CSV 是**可审阅的实验记录**，不等于完整可恢复的 MLflow 数据库。
- `mlflow.db` 与 `mlartifacts/` 不入 git；原始数据库保留在本地并已备份。
