"""BERT-based bank complaint text classifier using HuggingFace Trainer API."""

from __future__ import annotations  # Enable postponed evaluation of type hints

import sys  # Access sys.path for module imports in __main__
from pathlib import Path  # Handle file system paths
from typing import Any  # Generic dict value type

import matplotlib.pyplot as plt  # Plotting library
import numpy as np  # Numerical arrays
import pandas as pd  # Tabular data manipulation
import seaborn as sns  # Statistical visualization
import torch  # PyTorch backend for transformers
from datasets import Dataset  # HuggingFace Dataset abstraction
from sklearn.metrics import (  # Classification metrics
  accuracy_score,
  classification_report,
  confusion_matrix,
  f1_score,
)
from sklearn.model_selection import train_test_split  # Train/test splitting
from tqdm import tqdm  # Progress bar for data generation and training
from transformers import (  # HuggingFace transformers API
  AutoModelForSequenceClassification,
  AutoTokenizer,
  Trainer,
  TrainingArguments,
)

# Add project root to path when running as script
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # Resolve project root two levels up
if str(PROJECT_ROOT) not in sys.path:  # Check if root is already on path
  sys.path.insert(0, str(PROJECT_ROOT))  # Insert project root for local imports

from src.utils.config import Config, config  # Project configuration


# Complaint category labels and integer mappings
COMPLAINT_LABELS: list[str] = ["ACCOUNT", "TRANSACTION", "LOAN", "FRAUD", "SERVICE"]  # Five complaint classes
LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(COMPLAINT_LABELS)}  # String-to-int mapping
ID2LABEL: dict[int, str] = {idx: label for label, idx in LABEL2ID.items()}  # Int-to-string mapping

# Chinese complaint templates per category (varied for realistic diversity)
COMPLAINT_TEMPLATES: dict[str, list[str]] = {  # Template pools keyed by category
  "ACCOUNT": [  # Account-related complaint templates
    "我的银行账户突然无法登录，提示密码错误，但我没有修改过密码。",
    "申请开通网银功能已经一周了，至今没有收到任何回复。",
    "账户余额显示不正确，昨天存入的{amount}元没有到账。",
    "想要注销长期不用的储蓄账户，但柜台说需要本人到场，我在外地无法办理。",
    "手机银行APP绑定新手机号时一直验证失败，客服也无法解决。",
    "我的定期存款到期后没有自动转存，导致利息损失。",
    "账户被无故冻结，没有收到任何通知，影响了正常工资发放。",
    "修改账户预留信息时系统提示信息不匹配，但我确认信息是正确的。",
    "两个同名账户之间转账失败，显示账户状态异常。",
    "开户时承诺的免年费政策没有兑现，仍然扣除了账户管理费。",
  ],  # End ACCOUNT templates
  "TRANSACTION": [  # Transaction-related complaint templates
    "昨天用银行卡消费{amount}元，但账单显示扣款了两次。",
    "跨行转账{amount}元已经三天了，对方仍未收到款项。",
    "ATM取款时机器故障，卡被吞了但钱没有吐出来。",
    "信用卡还款后额度没有恢复，影响了后续消费。",
    "支付宝快捷支付绑定银行卡时提示银行系统繁忙。",
    "境外汇款手续费比柜台告知的费用高出很多。",
    "交易记录中有一笔{amount}元的支出不是我本人操作的。",
    "手机银行转账限额设置后仍然无法完成大额转账。",
    "POS机刷卡支付成功但商户说没有收到款项。",
    "定期自动扣款日期与约定不符，导致账户余额不足。",
  ],  # End TRANSACTION templates
  "LOAN": [  # Loan-related complaint templates
    "申请个人消费贷款已经审批通过，但迟迟未放款。",
    "房贷利率调整后月供金额与银行通知的不一致。",
    "提前还款时被告知需要支付高额违约金，之前没有说明。",
    "征信报告显示有一笔已结清的贷款仍显示为未结清。",
    "贷款逾期一天就被收取了全额罚息，认为不合理。",
    "申请房贷时要求的收入证明标准反复变更，耽误审批。",
    "车贷还款账户扣款失败导致逾期，但账户余额充足。",
    "想要申请贷款展期，但银行拒绝了且没有给出理由。",
    "助学贷款毕业后的还款计划与签约时说明的不符。",
    "抵押贷款评估价格明显低于市场价值，影响贷款额度。",
  ],  # End LOAN templates
  "FRAUD": [  # Fraud-related complaint templates
    "收到冒充银行客服的诈骗电话，差点泄露银行卡密码。",
    "账户出现异常转账{amount}元，怀疑遭遇了电信诈骗。",
    "手机收到银行验证码短信，但我并没有进行任何操作。",
    "银行卡在异地被盗刷{amount}元，银行拒绝赔付。",
    "有人冒用我的身份信息在其他银行开设了账户。",
    "钓鱼网站伪装成银行官网，骗取了我的登录密码。",
    "账户资金被转入不明第三方账户，请求银行协助追查。",
    "收到虚假的贷款催收短信，威胁不还钱就上门。",
    "信用卡被盗用后银行要求我本人承担全部损失。",
    "发现有人使用我的银行卡信息进行网络购物。",
  ],  # End FRAUD templates
  "SERVICE": [  # Customer service complaint templates
    "拨打客服热线等待超过{wait}分钟仍无人接听。",
    "柜台工作人员态度恶劣，对客户的问题不耐烦。",
    "在线客服机器人无法解决我的问题，转人工也失败。",
    "投诉后承诺{days}个工作日内回复，但超时未处理。",
    "VIP客户专属经理更换频繁，服务缺乏连续性。",
    "网点排队时间过长，办理简单业务等了两个小时。",
    "客服提供的解决方案与实际情况不符，浪费了我多次往返。",
    "银行发送的营销短信过于频繁，取消订阅后仍然收到。",
    "对处理结果不满意，但投诉渠道被互相推诿。",
    "残障人士通道承诺的无障碍服务在网点并未落实。",
  ],  # End SERVICE templates
}  # End template dictionary


def generate_complaint_texts(
  n_per_class: int = 200,
  random_state: int = 42,
) -> pd.DataFrame:
  """
  Generate synthetic Chinese bank complaint texts across five categories.

  Args:
    n_per_class: Number of complaint texts per category.
    random_state: Random seed for reproducibility.

  Returns:
    DataFrame with columns: text, label, label_id.
  """
  rng: np.random.Generator = np.random.default_rng(random_state)  # Seeded random generator
  records: list[dict[str, Any]] = []  # Accumulate generated records

  amounts: list[str] = ["500", "1200", "3500", "8000", "15000", "28000"]  # Random amount placeholders
  waits: list[str] = ["15", "20", "30", "45", "60"]  # Random wait-time placeholders
  days_list: list[str] = ["3", "5", "7", "10"]  # Random reply-day placeholders

  for label in tqdm(COMPLAINT_LABELS, desc="Generating complaints"):  # Progress over categories
    templates: list[str] = COMPLAINT_TEMPLATES[label]  # Get templates for this category
    for _ in range(n_per_class):  # Generate n_per_class samples per category
      template: str = templates[rng.integers(0, len(templates))]  # Randomly pick a template
      text: str = template.format(  # Fill template placeholders with random values
        amount=rng.choice(amounts),  # Random monetary amount
        wait=rng.choice(waits),  # Random wait time
        days=rng.choice(days_list),  # Random reply days
      )  # End template formatting
      records.append({  # Append one complaint record
        "text": text,  # Complaint text content
        "label": label,  # String category label
        "label_id": LABEL2ID[label],  # Integer category id
      })  # End record

  df: pd.DataFrame = pd.DataFrame(records)  # Convert records to DataFrame
  return df.sample(frac=1, random_state=random_state).reset_index(drop=True)  # Shuffle and reset index


def _tokenize_dataset(
  dataset: Dataset,
  tokenizer: AutoTokenizer,
  max_length: int = 128,
) -> Dataset:
  """
  Tokenize a HuggingFace Dataset for BERT input.

  Args:
    dataset: HuggingFace Dataset with a 'text' column.
    tokenizer: Pre-trained BERT tokenizer.
    max_length: Maximum sequence length for padding/truncation.

  Returns:
    Tokenized Dataset ready for Trainer.
  """
  def tokenize_fn(batch: dict[str, list[str]]) -> dict[str, Any]:  # Batch tokenization function
    return tokenizer(  # Tokenize text batch
      batch["text"],  # Input text strings
      padding="max_length",  # Pad to max_length
      truncation=True,  # Truncate long sequences
      max_length=max_length,  # Maximum token length
    )  # End tokenizer call

  return dataset.map(tokenize_fn, batched=True)  # Apply tokenization to full dataset


def _compute_metrics(eval_pred) -> dict[str, float]:  # noqa: ANN001
  """
  Compute evaluation metrics for HuggingFace Trainer callback.

  Args:
    eval_pred: EvalPrediction with predictions and label_ids.

  Returns:
    Dictionary with accuracy and weighted F1 score.
  """
  logits, labels = eval_pred  # Unpack predictions and true labels
  predictions: np.ndarray = np.argmax(logits, axis=-1)  # Convert logits to class predictions
  return {  # Return metric dictionary
    "accuracy": accuracy_score(labels, predictions),  # Overall accuracy
    "f1_weighted": f1_score(labels, predictions, average="weighted", zero_division=0),  # Weighted F1
  }  # End metrics dict


def train_bert_classifier(cfg: Config | None = None) -> tuple[Trainer, dict[str, Any]]:
  """
  Fine-tune bert-base-chinese for bank complaint classification using Trainer API.

  Args:
    cfg: Project configuration; uses default if None.

  Returns:
    Tuple of (Trainer instance, evaluation metrics dictionary).
  """
  if cfg is None:  # Use default config when none provided
    cfg = config  # Fall back to module-level singleton

  cfg.ensure_directories()  # Create required directories
  plots_dir: Path = cfg.model.plots_dir / "bert"  # Output directory for BERT plots
  model_name: str = "bert-base-chinese"  # Pre-trained Chinese BERT model identifier

  # Step 1: Generate complaint data
  df: pd.DataFrame = generate_complaint_texts(n_per_class=200, random_state=cfg.data.random_seed)  # 1000 total
  data_path: Path = cfg.data.processed_dir / "complaints.csv"  # Processed complaints CSV path
  cfg.data.processed_dir.mkdir(parents=True, exist_ok=True)  # Ensure processed directory exists
  df.to_csv(data_path, index=False)  # Save generated complaints to CSV
  print(f"Generated {len(df)} complaints, saved to {data_path}")  # Print data info

  # Step 2: Split into train (70%), validation (15%), test (15%)
  train_df, temp_df = train_test_split(  # First split: 70% train, 30% temp
    df, test_size=0.30, random_state=cfg.data.random_seed, stratify=df["label_id"],
  )  # End first split
  val_df, test_df = train_test_split(  # Second split: 15% val, 15% test
    temp_df, test_size=0.50, random_state=cfg.data.random_seed, stratify=temp_df["label_id"],
  )  # End second split
  print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")  # Print split sizes

  # Step 3: Load tokenizer and create HuggingFace datasets
  tokenizer: AutoTokenizer = AutoTokenizer.from_pretrained(model_name)  # Load BERT tokenizer

  train_dataset: Dataset = Dataset.from_pandas(train_df.reset_index(drop=True))  # Convert train split
  val_dataset: Dataset = Dataset.from_pandas(val_df.reset_index(drop=True))  # Convert val split
  test_dataset: Dataset = Dataset.from_pandas(test_df.reset_index(drop=True))  # Convert test split

  train_dataset = train_dataset.rename_column("label_id", "labels")  # Rename target for Trainer
  val_dataset = val_dataset.rename_column("label_id", "labels")  # Rename target for Trainer
  test_dataset = test_dataset.rename_column("label_id", "labels")  # Rename target for Trainer

  keep_cols: set[str] = {"input_ids", "attention_mask", "labels"}  # Columns needed by Trainer

  def _prepare_dataset(ds: Dataset) -> Dataset:  # Helper to tokenize and strip columns
    tokenized = _tokenize_dataset(ds, tokenizer)  # Tokenize text column
    drop_cols: list[str] = [c for c in tokenized.column_names if c not in keep_cols]  # Extra columns
    tokenized.set_format(type="torch", columns=list(keep_cols))  # Set torch tensor format
    return tokenized.remove_columns(drop_cols) if drop_cols else tokenized  # Drop unused columns

  train_dataset = _prepare_dataset(train_dataset)  # Prepare training dataset
  val_dataset = _prepare_dataset(val_dataset)  # Prepare validation dataset
  test_dataset = _prepare_dataset(test_dataset)  # Prepare test dataset

  # Step 4: Load pre-trained BERT model with classification head
  model = AutoModelForSequenceClassification.from_pretrained(  # Load BERT for sequence classification
    model_name,  # Pre-trained model name
    num_labels=len(COMPLAINT_LABELS),  # Five complaint categories
    id2label=ID2LABEL,  # Integer-to-label mapping
    label2id=LABEL2ID,  # Label-to-integer mapping
  )  # End model loading

  # Step 5: Configure Trainer training arguments
  training_args = TrainingArguments(  # HuggingFace training configuration
    output_dir=str(cfg.bert_model_path),  # Model checkpoint output directory
    num_train_epochs=3,  # Number of training epochs
    per_device_train_batch_size=16,  # Training batch size per device
    per_device_eval_batch_size=16,  # Evaluation batch size per device
    learning_rate=2e-5,  # AdamW learning rate
    warmup_steps=500,  # Linear warmup steps
    weight_decay=0.01,  # L2 regularization coefficient
    eval_strategy="epoch",  # Evaluate at end of each epoch
    save_strategy="epoch",  # Save checkpoint at end of each epoch
    load_best_model_at_end=True,  # Reload best checkpoint after training
    metric_for_best_model="f1_weighted",  # Select best model by weighted F1
    logging_steps=50,  # Log training metrics every 50 steps
    report_to="none",  # Disable external experiment tracking
    disable_tqdm=False,  # Enable built-in tqdm progress bars
  )  # End TrainingArguments

  # Step 6: Initialize and run Trainer
  trainer: Trainer = Trainer(  # HuggingFace Trainer API
    model=model,  # BERT classification model
    args=training_args,  # Training hyperparameters
    train_dataset=train_dataset,  # Training dataset
    eval_dataset=val_dataset,  # Validation dataset
    compute_metrics=_compute_metrics,  # Metric computation callback
  )  # End Trainer init

  trainer.train()  # Fine-tune BERT (progress bar shown by Trainer)

  # Step 7: Evaluate on test set
  test_predictions = trainer.predict(test_dataset)  # Run inference on test set
  y_pred: np.ndarray = np.argmax(test_predictions.predictions, axis=-1)  # Predicted class ids
  y_true: np.ndarray = test_predictions.label_ids  # True class ids

  accuracy: float = accuracy_score(y_true, y_pred)  # Compute test accuracy
  f1_per_class: np.ndarray = f1_score(  # Per-class F1 scores
    y_true, y_pred, average=None, zero_division=0, labels=list(range(len(COMPLAINT_LABELS))),
  )  # End F1 computation
  cm: np.ndarray = confusion_matrix(y_true, y_pred)  # Confusion matrix

  metrics: dict[str, Any] = {  # Assemble evaluation results
    "accuracy": accuracy,  # Overall test accuracy
    "f1_per_class": dict(zip(COMPLAINT_LABELS, f1_per_class.tolist())),  # Per-class F1 dict
    "confusion_matrix": cm,  # Confusion matrix array
    "classification_report": classification_report(  # Full sklearn classification report
      y_true, y_pred, target_names=COMPLAINT_LABELS, zero_division=0,
    ),  # End classification report
  }  # End metrics dict

  # Print evaluation results
  print(f"\n=== BERT Complaint Classifier — Test Set ===")  # Section header
  print(f"Accuracy: {accuracy:.4f}")  # Print accuracy
  print("\nF1 per class:")  # Per-class F1 header
  for label, f1_val in metrics["f1_per_class"].items():  # Iterate per-class F1
    print(f"  {label:12s}: {f1_val:.4f}")  # Print label and F1
  print(f"\nConfusion Matrix:\n{cm}")  # Print confusion matrix
  print(f"\n{classification_report(y_true, y_pred, target_names=COMPLAINT_LABELS, zero_division=0)}")  # Full report

  # Plot confusion matrix heatmap
  fig, ax = plt.subplots(figsize=(10, 8))  # Create figure for confusion matrix
  sns.heatmap(  # Draw heatmap
    cm,  # Confusion matrix values
    annot=True,  # Show cell values
    fmt="d",  # Integer format
    cmap="YlOrRd",  # Color palette
    xticklabels=COMPLAINT_LABELS,  # Predicted class labels
    yticklabels=COMPLAINT_LABELS,  # Actual class labels
    ax=ax,  # Target axes
  )  # End heatmap
  ax.set_xlabel("Predicted")  # X-axis label
  ax.set_ylabel("Actual")  # Y-axis label
  ax.set_title("BERT Complaint Classifier — Confusion Matrix")  # Plot title
  plt.tight_layout()  # Adjust layout
  plots_dir.mkdir(parents=True, exist_ok=True)  # Ensure plots directory exists
  fig.savefig(plots_dir / "confusion_matrix.png", dpi=150)  # Save confusion matrix plot
  plt.close(fig)  # Close figure

  # Step 8: Save fine-tuned model and tokenizer
  trainer.save_model(str(cfg.bert_model_path))  # Save model weights and config
  tokenizer.save_pretrained(str(cfg.bert_model_path))  # Save tokenizer vocab files
  print(f"\nModel saved to: {cfg.bert_model_path}")  # Print model save path
  print(f"Plots saved to: {plots_dir}")  # Print plots directory

  return trainer, metrics  # Return trainer and evaluation metrics


if __name__ == "__main__":
  """Train BERT complaint classifier and print evaluation results."""
  train_bert_classifier()  # Run full BERT training pipeline
