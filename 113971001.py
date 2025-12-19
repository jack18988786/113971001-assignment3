import os
import re
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

# ===== 1) 讀取資料 =====
DATA_DIR = "/kaggle/input/imdb-rotten-tomatoes"
train_path = os.path.join(DATA_DIR, "train.csv")
test_path  = os.path.join(DATA_DIR, "test.csv")
sub_path   = os.path.join(DATA_DIR, "sample_submission.csv")

train = pd.read_csv(train_path)
test  = pd.read_csv(test_path)
sub   = pd.read_csv(sub_path)

# ===== 2) 自動找 target 欄位 =====
target_candidates = list(set(train.columns) - set(test.columns))
if len(target_candidates) != 1:
    if sub.shape[1] >= 2:
        target = sub.columns[1]
        print("[Warn] 無法用欄位差唯一決定 target，改用 sample_submission 第2欄推定:", target)
    else:
        raise ValueError(f"找不到唯一 target 候選：{target_candidates}，請檢查 train/test 欄位")
else:
    target = target_candidates[0]
    print("Detected target:", target)

X = train.drop(columns=[target])
y = train[target]

# ===== 3) 標籤處理：用 LabelEncoder 轉整數以利訓練（提交時再轉回字串） =====
le = LabelEncoder()
y_num = le.fit_transform(y) 
classes_ = list(le.classes_)
print("Task: classification | 類別集合:", classes_)

# ===== 4) 欄位型態分流：文字 / 類別 / 數值 =====
text_cols, cat_cols, num_cols = [], [], []
for c in X.columns:
    if X[c].dtype == "object":
        sample = X[c].dropna().astype(str).head(200)
        avg_words = sample.apply(lambda s: len(s.split())).mean() if len(sample) else 0
        if avg_words >= 5:
            text_cols.append(c)   # 自由文本
        else:
            cat_cols.append(c)    # 類別文字（短字串）
    else:
        num_cols.append(c)        # 數值

print("num_cols:", len(num_cols), "cat_cols:", len(cat_cols), "text_cols:", len(text_cols))
if text_cols:
    print("text_cols example:", text_cols[:5])

# ===== 5) 進階文字前處理 =====
CONTRACTIONS = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "can't": "can not", "won't": "will not", "isn't": "is not",
    "aren't": "are not", "couldn't": "could not", "shouldn't": "should not",
    "wouldn't": "would not", "n't": " not"
}

def expand_contractions(text: str) -> str:
    for k, v in CONTRACTIONS.items():
        text = re.sub(rf"\b{k}\b", v, text, flags=re.IGNORECASE)
    return text

def tag_negation(text: str) -> str:
    # ex: "not good" -> "not_good"
    text = re.sub(r"\bnot\s+([a-z]+)\b", r"not_\1", text, flags=re.IGNORECASE)
    return text

def clean_text_series(s: str) -> str:
    s = re.sub(r"http\S+|www\.\S+", " ", s)     # 去 URL
    s = re.sub(r"<[^>]+>", " ", s)              # 去 HTML
    s = expand_contractions(s)                  # 縮寫展開
    s = tag_negation(s)                         # 否定標註
    s = re.sub(r"[^A-Za-z_\s]", " ", s)         # 僅保留英文字母/空白/底線
    s = re.sub(r"\s+", " ", s).strip().lower()  # 壓縮空白 & 小寫
    return s

def join_and_clean(df: pd.DataFrame) -> pd.Series:
    if not len(text_cols):
        return pd.Series([""] * len(df))
    out = df[text_cols].fillna("").astype(str).agg(" ".join, axis=1)
    return out.apply(clean_text_series)

JOINER = FunctionTransformer(lambda df: join_and_clean(df), validate=False)

numeric_tf = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])
categorical_tf = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

text_tf = Pipeline(steps=[
    ("join_clean", JOINER),
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        stop_words='english',
        max_df=0.95,
        min_df=3,
        ngram_range=(1, 3),
        max_features=100000
    )),
    ("chi2", SelectKBest(chi2, k=50000))
])

# ===== 6) ColumnTransformer 串接 =====
transformers = []
if num_cols:
    transformers.append(("num", numeric_tf, num_cols))
if cat_cols:
    transformers.append(("cat", categorical_tf, cat_cols))
if text_cols:
    transformers.append(("txt", text_tf, text_cols))

preprocess = ColumnTransformer(
    transformers=transformers,
    remainder="drop",
    sparse_threshold=0.7
)

# ===== 7) 模型：LinearSVC =====
model = LinearSVC(C=1.0, class_weight='balanced', dual=True)

clf = Pipeline(steps=[
    ("preprocess", preprocess),
    ("model", model)
])

# ===== 8) 本地驗證（分層切分，用整數 y_num） =====
X_tr, X_va, y_tr, y_va = train_test_split(
    X, y_num, test_size=0.2, random_state=42,
    stratify=y_num if len(np.unique(y_num)) > 1 else None
)

clf.fit(X_tr, y_tr)
pred_va = clf.predict(X_va)

acc = accuracy_score(y_va, pred_va)
f1  = f1_score(y_va, pred_va, average="macro")
print(f"[Validation] Accuracy: {acc:.4f} | Macro-F1: {f1:.4f}")

if len(classes_) > 2:
    pred_va_labels = le.inverse_transform(pred_va)
    print("[Preview] 前10筆驗證預測（字串標籤）：")
    print(pd.Series(pred_va_labels).head(10))

# ===== 9) 全資料重訓 + 產生 submission（CSV 以字串標籤） =====
clf.fit(X, y_num)
test_pred_int = clf.predict(test)  # 整數 0..K-1

if len(classes_) == 2:
    int_to_binary_label = {0: "negative", 1: "positive"}
    test_pred_str = pd.Series(test_pred_int).map(int_to_binary_label).astype(str)
else:
    test_pred_str = pd.Series(le.inverse_transform(test_pred_int)).astype(str)

submission = sub.copy()
submission[submission.columns[1]] = test_pred_str
submission.to_csv("submission.csv", index=False, encoding="utf-8")

print("Saved: submission.csv")
print(submission.head())
