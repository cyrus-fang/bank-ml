# Bank-ML Project

银行机器学习全栈演示项目：覆盖**信用评分**、**交易欺诈检测**、**投诉文本分类**三条业务线，并提供 ONNX 推理 API 与 Spring Boot 业务集成示例。

## 功能概览

| 业务场景 | 模型 | 标签 | 推理端点 |
|---------|------|------|----------|
| 信用评分 | LightGBM | `has_defaulted`（是否违约） | `POST /predict/credit` |
| 欺诈检测 | Random Forest + SMOTE | `is_fraudulent`（是否欺诈） | `POST /predict/fraud` |
| 投诉分类 | BERT (`bert-base-chinese`) | 5 类中文投诉 | `POST /predict/complaint` |

## 架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        数据与训练 (Python)                        │
├─────────────────────────────────────────────────────────────────┤
│  data_loader → cleaner → feature_engine → 模型训练 → export_onnx │
└────────────────────────────┬────────────────────────────────────┘
                             │ ONNX + preprocessor
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Flask API (gunicorn / Docker)                  │
│   /predict/credit  /predict/fraud  /predict/complaint          │
└────────────────────────────┬────────────────────────────────────┘
                             │ HTTP REST
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│              Spring Boot Client (可选，信用评分集成)              │
│   POST /api/customers → POST /api/customers/{id}/assess         │
└─────────────────────────────────────────────────────────────────┘
```

## 环境要求

- **Python** 3.12+（推荐 3.12）
- **Java** 17+（仅 Spring Boot 客户端）
- **Maven** 3.9+（仅 Spring Boot 客户端）
- 磁盘：BERT 训练约需 4GB+ 模型空间

## 快速开始

### 1. 克隆并安装依赖

```bash
git clone https://github.com/cyrus-fang/bank-ml.git
cd bank-ml

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 一键训练流水线（推荐顺序）

```bash
# 生成合成数据 → 清洗 → 训练信用模型 → 训练欺诈模型
python -m src.etl.data_loader
python -m src.etl.cleaner
python -m src.models.credit_scoring
python -m src.models.fraud_detection

# BERT 投诉分类（需下载预训练模型，耗时较长）
python -m src.models.text_classifier

# 导出 ONNX（API 推理依赖此步骤）
python -m src.deployment.export_onnx
```

### 3. 启动推理 API

```bash
# 开发模式
python api/app.py

# 生产模式
gunicorn -w 4 -b 0.0.0.0:5000 --timeout 120 api.app:app
```

服务默认监听 `http://0.0.0.0:5000`。

### 4. Docker 部署（推荐）

Dockerfile 会在构建阶段自动导出 ONNX，运行时镜像不含 PyTorch：

```bash
docker build -t bank-ml-api .
docker run -p 5000:5000 bank-ml-api
```

> **注意**：Docker 构建需要本地已存在 `models/lgb_credit_scoring.pkl`、`models/rf_fraud_detection.pkl` 和 `models/bert_complaint_classifier/`。若未训练 BERT，可先完成训练或修改 Dockerfile 仅导出表格模型。

---

## API 使用说明

### 健康检查

```bash
curl http://localhost:5000/health
```

### 信用评分

```bash
curl -X POST http://localhost:5000/predict/credit \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST_000001",
    "age": 35,
    "income": 75000.0,
    "employment_years": 10,
    "credit_history_months": 84,
    "num_existing_loans": 2,
    "loan_amount": 25000.0,
    "loan_purpose": "home",
    "education_level": "bachelor",
    "marital_status": "married",
    "housing_type": "own",
    "debt_to_income_ratio": 0.35,
    "num_late_payments": 1,
    "num_credit_inquiries": 2
  }'
```

**响应示例：**

```json
{
  "request_id": "uuid",
  "default_probability": 0.1234,
  "risk_level": "low",
  "will_default": false,
  "threshold": 0.42,
  "latency_ms": 12.5
}
```

| 字段 | 说明 |
|------|------|
| `default_probability` | 违约概率 (0–1) |
| `risk_level` | `low` / `medium` / `high`（<0.3 / 0.3–0.6 / ≥0.6） |
| `will_default` | 是否判定违约（基于训练时调优的阈值） |

### 欺诈检测

```bash
curl -X POST http://localhost:5000/predict/fraud \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "TXN_00000001",
    "customer_id": "CUST_000001",
    "amount": 150.0,
    "transaction_type": "purchase",
    "merchant_category": "grocery",
    "time_of_day": 14,
    "day_of_week": 3,
    "distance_from_home_km": 5.0,
    "is_foreign_transaction": 0
  }'
```

### 投诉分类

```bash
curl -X POST http://localhost:5000/predict/complaint \
  -H "Content-Type: application/json" \
  -d '{"text": "我的银行账户无法登录，请尽快处理。"}'
```

**响应示例：**

```json
{
  "request_id": "uuid",
  "category": "ACCOUNT",
  "confidence": 0.95,
  "probabilities": {
    "ACCOUNT": 0.95,
    "TRANSACTION": 0.02,
    "LOAN": 0.01,
    "FRAUD": 0.01,
    "SERVICE": 0.01
  },
  "latency_ms": 45.2
}
```

投诉类别：`ACCOUNT`（账户）、`TRANSACTION`（交易）、`LOAN`（贷款）、`FRAUD`（欺诈）、`SERVICE`（服务）。

### 查看已加载模型

```bash
curl http://localhost:5000/models
```

---

## Spring Boot 客户端

位于 `bank-ml-project/spring-boot-client/`，演示业务系统如何调用 Python ML 服务（信用评分场景）。

### 启动

```bash
# 先确保 Flask API 在 5000 端口运行
cd bank-ml-project/spring-boot-client
mvn spring-boot:run
```

服务监听 `http://localhost:8080`，使用 H2 内存数据库。

### API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/api/customers` | 创建客户 |
| `GET` | `/api/customers/{id}` | 查询客户 |
| `POST` | `/api/customers/{id}/assess` | 调用 ML 服务做信用评估并入库 |
| `GET` | `/api/customers/{id}/assessments` | 查询历史评估记录 |

### 示例

```bash
# 创建客户
curl -X POST http://localhost:8080/api/customers \
  -H "Content-Type: application/json" \
  -d '{
    "name": "张三",
    "age": 35,
    "income": 75000,
    "employmentYears": 10,
    "creditHistoryMonths": 84,
    "numExistingLoans": 2,
    "loanAmount": 25000,
    "loanPurpose": "home",
    "educationLevel": "bachelor",
    "maritalStatus": "married",
    "housingType": "own",
    "debtToIncomeRatio": 0.35,
    "numLatePayments": 1,
    "numCreditInquiries": 2
  }'

# 触发信用评估（假设返回 id=1）
curl -X POST http://localhost:8080/api/customers/1/assess

# 查看评估历史
curl http://localhost:8080/api/customers/1/assessments
```

ML 服务地址在 `application.yml` 的 `ml.service.base-url` 中配置（默认 `http://127.0.0.1:5000`），支持重试（最多 3 次）。

---

## 探索性数据分析

```bash
jupyter notebook notebooks/eda.ipynb
```

Notebook 对信用与交易原始数据做分布、缺失值、相关性等可视化分析。

---

## A/B 测试（信用模型对比）

对比 LightGBM（基线）与 Random Forest（挑战者）：

```bash
python -m src.evaluation.ab_test
```

报告输出至 `models/reports/ab_test_report.md` 和 `ab_model_comparison.md`。

---

## 项目目录结构

```
bank-ml/
├── api/                          # Flask API 入口
│   ├── app.py                    # 应用工厂、CORS、错误处理、模型预热
│   └── requirements.txt          # API 运行时精简依赖
├── src/
│   ├── utils/
│   │   └── config.py             # 全局配置（路径、端口、模型文件名）
│   ├── etl/
│   │   ├── data_loader.py        # 合成银行数据生成
│   │   ├── cleaner.py            # 清洗：去重、填充、异常值、类型转换
│   │   └── feature_engine.py     # 特征工程 Pipeline（衍生特征 + 编码）
│   ├── models/
│   │   ├── credit_scoring.py     # LightGBM 信用评分训练
│   │   ├── fraud_detection.py    # RandomForest + SMOTE 欺诈检测
│   │   ├── text_classifier.py    # BERT 中文投诉分类
│   │   └── eval_utils.py         # 共享评估指标与绘图
│   ├── evaluation/
│   │   ├── evaluator.py          # 统一评估框架、子群体分析
│   │   └── ab_test.py            # Bootstrap A/B 测试
│   └── deployment/
│       ├── export_onnx.py        # 模型导出 ONNX + 数值校验
│       └── inference_service.py  # ONNX 推理 Blueprint
├── data/
│   ├── raw/                      # 原始 CSV（data_loader 生成）
│   └── processed/                # 清洗后 CSV
├── models/                       # 训练产物（部分大文件需本地训练）
│   ├── lgb_credit_scoring.pkl
│   ├── rf_fraud_detection.pkl
│   ├── onnx/                     # ONNX 推理文件
│   ├── plots/                    # 评估图表
│   └── reports/                  # Markdown 评估报告
├── notebooks/
│   └── eda.ipynb                 # 探索性数据分析
├── bank-ml-project/
│   └── spring-boot-client/       # Java 业务集成示例
├── Dockerfile                    # 多阶段构建（导出 ONNX + 运行 API）
└── requirements.txt              # 完整开发/训练依赖
```

---

## 各模块代码说明

### 配置 — `src/utils/config.py`

使用 dataclass 集中管理：
- 数据路径（`data/raw`、`data/processed`）
- 模型路径与文件名
- API 监听地址（`0.0.0.0:5000`）

提供 `config` 单例，全项目统一引用。

### 数据生成 — `src/etl/data_loader.py`

生成两类合成数据（带可复现随机种子 `42`）：
- **信用客户** 10,000 条，违约率约 12%，违约样本在收入、DTI、逾期等维度与正常样本统计分离
- **交易** 50,000 条，欺诈率约 3%，欺诈样本倾向大额、深夜、远距离、境外

### 数据清洗 — `src/etl/cleaner.py`

流水线：`去重 → 缺失值填充 → IQR 截断异常值 → 类型优化`  
为演示效果会故意注入约 2% 缺失和重复行。输出 `CleaningStats` 统计每步变化。

### 特征工程 — `src/etl/feature_engine.py`

| 数据集 | 衍生特征 |
|--------|----------|
| 信用 | DTI 分桶、信用历史分段、贷款收入比 |
| 交易 | 是否深夜、是否周末 |

Pipeline：`衍生特征 → StandardScaler（数值）+ OneHotEncoder（类别）`

### 信用评分 — `src/models/credit_scoring.py`

- 模型：LightGBM，`scale_pos_weight` 处理不平衡
- 验证集 early stopping + F1 最优阈值调优
- 输出：ROC、混淆矩阵、特征重要性、SHAP 报告
- 保存：`models/lgb_credit_scoring.pkl`（含 `threshold_` 属性）

### 欺诈检测 — `src/models/fraud_detection.py`

- 模型：Random Forest + SMOTE（仅训练时过采样）
- 评估侧重 PR 曲线（更适合极度不平衡）
- 保存：`models/rf_fraud_detection.pkl`

### 投诉分类 — `src/models/text_classifier.py`

- 基座：`bert-base-chinese`
- 5 类中文投诉模板合成 1000 条训练数据
- HuggingFace Trainer 微调 3 epoch
- 保存：`models/bert_complaint_classifier/`（体积较大，未纳入 Git）

### ONNX 导出 — `src/deployment/export_onnx.py`

| 模型 | 工具 | 产物 |
|------|------|------|
| LightGBM | onnxmltools | `credit_model.onnx` + preprocessor |
| RandomForest | skl2onnx | `fraud_model.onnx` + preprocessor |
| BERT | torch.onnx.export | `bert/model.onnx` + tokenizer |

导出后用 ONNX Runtime 与原始模型对比验证数值一致性。

### 推理服务 — `src/deployment/inference_service.py`

- `ModelCache` 单例：启动时加载全部 ONNX 模型
- `warmup_models()`：_dummy 推理预热会话
- 每个请求生成 `request_id`，记录延迟日志

### 评估 — `src/evaluation/`

- `evaluator.py`：整体指标 + 按收入分段的子群体分析 + Markdown 报告
- `ab_test.py`：LightGBM vs RandomForest，Bootstrap 95% CI 判断显著性

### Flask 入口 — `api/app.py`

注册推理 Blueprint、CORS、全局错误处理，启动时预热模型。

### Spring Boot — `bank-ml-project/spring-boot-client/`

| 类 | 职责 |
|----|------|
| `CustomerController` | REST 客户与评估接口 |
| `CreditAssessmentService` | 组装 payload → 调用 ML API → 持久化结果 |
| `CreditRequestPayload` | snake_case JSON 映射 |
| `RestTemplateConfig` | 连接/读取超时 |
| `GlobalExceptionHandler` | 统一错误响应 |

---

## 模型产物说明

| 文件 | 大小（约） | 是否纳入 Git | 获取方式 |
|------|-----------|-------------|----------|
| `lgb_credit_scoring.pkl` | 20 KB | ✅ | `python -m src.models.credit_scoring` |
| `rf_fraud_detection.pkl` | 3 MB | ✅ | `python -m src.models.fraud_detection` |
| `bert_complaint_classifier/` | ~4 GB | ❌ | `python -m src.models.text_classifier` |
| `models/onnx/` | 视模型而定 | 部分 | `python -m src.deployment.export_onnx` |

BERT 模型超过 GitHub 单文件 100MB 限制，需在本地训练后使用。

---

## 常见问题

**Q: API 启动报模型文件找不到？**  
A: 先运行 `python -m src.deployment.export_onnx`，确保 `models/onnx/` 目录存在。

**Q: BERT 训练很慢？**  
A: 首次运行会下载 `bert-base-chinese`（约 400MB）。有 GPU 时会自动加速。

**Q: Spring Boot 调用 ML 服务失败？**  
A: 确认 Flask API 在 `ml.service.base-url` 配置的地址可访问；检查防火墙与端口。

**Q: Docker 构建失败？**  
A: 确保已训练并存在 `models/lgb_credit_scoring.pkl`、`models/rf_fraud_detection.pkl` 和 BERT 目录。

---

## 技术栈

- **Python**: pandas, scikit-learn, LightGBM, imbalanced-learn, PyTorch, Transformers, SHAP
- **推理**: Flask, gunicorn, ONNX Runtime
- **可视化**: matplotlib, seaborn, Jupyter
- **Java**: Spring Boot 3.3, Spring Data JPA, H2, Spring Retry

---

## License

MIT（可按需修改）
