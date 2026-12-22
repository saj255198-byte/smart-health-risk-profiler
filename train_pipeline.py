"""Offline training pipeline for Smart Health Risk Profiler.

Loads the CDC Diabetes Health Indicators dataset (downloading from UCI if not
cached locally), trains HW1 (Balanced Random Forest classifier) and HW3
(StandardScaler + KMeans K=4), computes HW2 regression boundary diagnostics,
and persists all artifacts to `models/` via joblib.
"""

import gc
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from feature_config import FEATURE_COLUMNS, FEATURE_LABELS_ZH, HW3_CLUSTER_FEATURES

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UCI_CSV_URL = "https://archive.ics.uci.edu/static/public/891/data.csv"
LOCAL_CACHE_PATH = os.path.join(BASE_DIR, "cdc_diabetes_891.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.40


def load_dataset() -> pd.DataFrame:
    """Load CDC dataset from local cache or download from UCI repository."""
    if os.path.exists(LOCAL_CACHE_PATH):
        print(f"[資料載入] 偵測到本機快取 '{LOCAL_CACHE_PATH}'，直接讀取...")
        df = pd.read_csv(LOCAL_CACHE_PATH)
    else:
        print(f"[資料載入] 未發現本機快取，正在從 UCI 下載資料集：{UCI_CSV_URL}")
        df = pd.read_csv(UCI_CSV_URL)
        df.to_csv(LOCAL_CACHE_PATH, index=False)
        print(f"[資料載入] 下載完成並快取至 '{LOCAL_CACHE_PATH}'。")

    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
        print("[資料清理] 已移除無意義編號欄位 'ID'。")

    print(f"[資料載入] 完整資料筆數：{len(df):,} 筆，欄位數：{df.shape[1]}")
    return df


def train_hw1(df: pd.DataFrame) -> tuple[RandomForestClassifier, dict]:
    """Train HW1 classification models and return primary RF model + insights."""
    print("\n[HW1] 開始訓練糖尿病風險初篩分類模型...")
    X = df[FEATURE_COLUMNS]
    y = df["Diabetes_binary"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    scaler_lr = StandardScaler()
    X_train_scaled = scaler_lr.fit_transform(X_train)
    X_test_scaled = scaler_lr.transform(X_test)

    # 1. Baseline Logistic Regression (unbalanced)
    lr_base = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    lr_base.fit(X_train_scaled, y_train)
    y_pred_base = lr_base.predict(X_test_scaled)
    y_prob_base = lr_base.predict_proba(X_test_scaled)[:, 1]

    # 2. Balanced Logistic Regression
    lr_bal = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
    )
    lr_bal.fit(X_train_scaled, y_train)
    y_pred_lr = lr_bal.predict(X_test_scaled)
    y_prob_lr = lr_bal.predict_proba(X_test_scaled)[:, 1]

    # 3. Primary Model: Balanced Random Forest
    rf_bal = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        min_samples_leaf=20,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    rf_bal.fit(X_train, y_train)
    y_prob_rf = rf_bal.predict_proba(X_test)[:, 1]
    y_pred_rf_050 = (y_prob_rf >= 0.50).astype(int)
    y_pred_rf_040 = (y_prob_rf >= DEFAULT_THRESHOLD).astype(int)

    def _eval_row(name: str, y_true, y_pred, y_prob) -> dict:
        return {
            "模型名稱": name,
            "Accuracy (準確率)": round(float(accuracy_score(y_true, y_pred)), 4),
            "Precision (精確率)": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "Recall (召回率)": round(float(recall_score(y_true, y_pred)), 4),
            "F1-score": round(float(f1_score(y_true, y_pred)), 4),
            "ROC-AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        }

    comparison_df = pd.DataFrame([
        _eval_row("1. 基準邏輯斯迴歸（未處理不平衡）", y_test, y_pred_base, y_prob_base),
        _eval_row("2. 平衡邏輯斯迴歸（Balanced）", y_test, y_pred_lr, y_prob_lr),
        _eval_row("3. 平衡隨機森林（門檻 0.50）", y_test, y_pred_rf_050, y_prob_rf),
        _eval_row(f"4. 平衡隨機森林（初篩門檻 {DEFAULT_THRESHOLD:.2f}）", y_test, y_pred_rf_040, y_prob_rf),
    ])

    # Threshold trade-off table
    th_rows = []
    for th in [0.30, 0.40, 0.50, 0.60, 0.70]:
        yp = (y_prob_rf >= th).astype(int)
        th_rows.append({
            "機率門檻": th,
            "預測高風險比例 (%)": round(float(yp.mean() * 100), 1),
            "Precision (精確率)": round(float(precision_score(y_test, yp, zero_division=0)), 4),
            "Recall (召回率)": round(float(recall_score(y_test, yp)), 4),
            "F1-score": round(float(f1_score(y_test, yp)), 4),
        })
    threshold_df = pd.DataFrame(th_rows)

    # Downsampled ROC curves (200 points) for fast plotting
    roc_data = {}
    for label, prob in [("平衡邏輯斯迴歸", y_prob_lr), ("平衡隨機森林", y_prob_rf)]:
        fpr, tpr, _ = roc_curve(y_test, prob)
        idx = np.linspace(0, len(fpr) - 1, 200, dtype=int)
        roc_data[label] = {
            "fpr": fpr[idx],
            "tpr": tpr[idx],
            "auc": float(roc_auc_score(y_test, prob)),
        }

    # Feature importance
    feat_imp = (
        pd.Series(rf_bal.feature_importances_, index=FEATURE_COLUMNS)
        .sort_values(ascending=False)
        .head(10)
    )
    feat_imp_df = pd.DataFrame({
        "feature": feat_imp.index,
        "label_zh": [FEATURE_LABELS_ZH.get(c, c) for c in feat_imp.index],
        "importance": feat_imp.values,
    })

    confusion_matrices = {
        "基準邏輯斯迴歸": confusion_matrix(y_test, y_pred_base),
        f"平衡隨機森林 (門檻 {DEFAULT_THRESHOLD:.2f})": confusion_matrix(y_test, y_pred_rf_040),
    }

    print("[HW1] 訓練完成。模型比較表：")
    print(comparison_df.to_string(index=False))

    insights = {
        "comparison_df": comparison_df,
        "threshold_df": threshold_df,
        "roc_data": roc_data,
        "feature_importance": feat_imp_df,
        "confusion_matrices": confusion_matrices,
        "default_threshold": DEFAULT_THRESHOLD,
    }
    return rf_bal, insights


def analyze_hw2(df: pd.DataFrame) -> dict:
    """Compute HW2 BMI regression benchmark & information ceiling diagnostics."""
    print("\n[HW2] 開始計算 BMI 迴歸基準與特徵資訊上限診斷...")
    df_clean = df[(df["BMI"] >= 15) & (df["BMI"] <= 60)].copy().reset_index(drop=True)
    X = df_clean.drop(columns=["BMI"])
    y = df_clean["BMI"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    models = [
        ("1. 多重線性迴歸 (Linear)", LinearRegression()),
        ("2. 決策樹（未限深度 - 過擬合示範）", DecisionTreeRegressor(max_depth=None, random_state=RANDOM_STATE)),
        ("3. 決策樹（限深 max_depth=6）", DecisionTreeRegressor(max_depth=6, min_samples_leaf=20, random_state=RANDOM_STATE)),
        (
            "4. 隨機森林迴歸 (RF)",
            RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_leaf=20,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    rows = []
    pred_rf = None
    rf_reg = None
    for name, model in models:
        model.fit(X_train, y_train)
        pred_tr = model.predict(X_train)
        pred_te = model.predict(X_test)
        rows.append({
            "模型名稱": name,
            "訓練集 R²": round(float(r2_score(y_train, pred_tr)), 4),
            "測試集 R²": round(float(r2_score(y_test, pred_te)), 4),
            "測試集 MAE": round(float(mean_absolute_error(y_test, pred_te)), 3),
            "測試集 RMSE": round(float(np.sqrt(mean_squared_error(y_test, pred_te))), 3),
        })
        if "隨機森林" in name:
            pred_rf = pred_te
            rf_reg = model

    reg_comparison_df = pd.DataFrame(rows)
    print("[HW2] 迴歸模型比較表：")
    print(reg_comparison_df.to_string(index=False))

    # Top 10 feature importance for RF Regressor
    rf_imp = (
        pd.Series(rf_reg.feature_importances_, index=X.columns)
        .sort_values(ascending=False)
        .head(10)
    )
    rf_imp_df = pd.DataFrame({
        "feature": rf_imp.index,
        "label_zh": [FEATURE_LABELS_ZH.get(c, c) for c in rf_imp.index],
        "importance": rf_imp.values,
    })

    # Sample 3,000 test points for Actual vs Predicted scatter plot
    rng = np.random.RandomState(RANDOM_STATE)
    sample_idx = rng.choice(len(y_test), size=min(3000, len(y_test)), replace=False)
    scatter_sample = pd.DataFrame({
        "actual_bmi": y_test.iloc[sample_idx].values,
        "pred_bmi": pred_rf[sample_idx],
    })

    # Residual histogram
    residuals = y_test.values - pred_rf
    res_counts, res_edges = np.histogram(residuals, bins=35, range=(-20, 25))

    return {
        "filtered_count": int(len(df_clean)),
        "comparison_df": reg_comparison_df,
        "feature_importance": rf_imp_df,
        "scatter_sample": scatter_sample,
        "residual_hist": {"counts": res_counts, "edges": res_edges},
    }


def _assign_cluster_personas(profile_raw: pd.DataFrame) -> dict[int, dict]:
    """Deterministically assign meaningful Chinese personas based on cluster centroids."""
    remaining = list(profile_raw.index)
    personas = {}

    # 1. Highest DiffWalk -> 多重慢病與行動受限高危群
    c_high_risk = max(remaining, key=lambda c: (profile_raw.loc[c, "DiffWalk"], profile_raw.loc[c, "PhysHlth"]))
    remaining.remove(c_high_risk)
    personas[c_high_risk] = {
        "name": "多重慢病與行動受限高危群",
        "badge": "🔴 優先關注族群",
        "summary": "自評健康分數偏高（較差）、身體不適天數多且多數伴隨行動或爬梯困難，糖尿病盛行率在各群中最高。",
        "advice": [
            "建議儘速安排醫療院所進行血糖（空腹血糖／糖化血色素 HbA1c）與三高完整評估。",
            "運動以「低衝擊、安全優先」為主，如水中走路、坐姿伸展或物理治療師指導的肌力訓練。",
            "留意足部照護與日常血壓紀錄，並善用台灣健保慢性病連續處方箋與衛教資源。",
        ],
    }

    # 2. Among remaining, highest Age + HighBP + HighChol -> 中高齡三高代謝風險群
    c_metabolic = max(
        remaining,
        key=lambda c: (
            profile_raw.loc[c, "Age"] / 13.0
            + profile_raw.loc[c, "HighBP"]
            + profile_raw.loc[c, "HighChol"]
        ),
    )
    remaining.remove(c_metabolic)
    personas[c_metabolic] = {
        "name": "中高齡三高代謝風險群",
        "badge": "🟠 代謝警戒族群",
        "summary": "年齡層偏高且高血壓、高膽固醇比例顯著高於全體平均，屬於典型的代謝症候群高風險輪廓。",
        "advice": [
            "維持每年至少一次成人預防保健檢查（國健署提供 40 歲以上定期免費健檢），追蹤血糖、血壓與血脂。",
            "飲食採「少油、少鹽、少精製糖、高纖」原則，減少含糖飲料與精緻澱粉攝取。",
            "每週累積至少 150 分鐘中等強度有氧運動（如快走、騎腳踏車），有助改善胰島素阻抗。",
        ],
    }

    # 3. Among remaining, lowest GenHlth (best health) & highest PhysActivity -> 年輕健康活躍群
    c_healthy = max(
        remaining,
        key=lambda c: (
            profile_raw.loc[c, "PhysActivity"]
            - profile_raw.loc[c, "GenHlth"] / 5.0
            - profile_raw.loc[c, "Age"] / 13.0
        ),
    )
    remaining.remove(c_healthy)
    personas[c_healthy] = {
        "name": "年輕健康活躍群",
        "badge": "🟢 低風險健康群",
        "summary": "年齡較輕、自評健康狀況佳、規律運動比例高且三高盛行率最低，是目前風險最低的族群。",
        "advice": [
            "恭喜！請持續保持規律運動與均衡蔬果攝取的良好生活型態。",
            "建議維持台灣國健署健康體位（BMI 18.5–24），並避免久坐與熬夜。",
            "每 1–3 年仍可進行基礎健康檢查，建立個人長期健康基準線。",
        ],
    }

    # 4. Remaining -> 久坐亞健康／生活壓力族群
    c_subhealth = remaining[0]
    personas[c_subhealth] = {
        "name": "亞健康／生活壓力與習慣風險群",
        "badge": "🟡 潛在轉變族群",
        "summary": "目前雖未出現嚴重的行動受限或高齡三高聚集，但可能在心理壓力、吸菸習慣、缺乏運動或體位方面有改善空間。",
        "advice": [
            "從「每天多走 15–20 分鐘」與「減少含糖飲料」開始建立微習慣，逐步提升規律運動頻率。",
            "若有吸菸習慣或長期心理壓力，可善用戒菸門診或心理健康支持資源，降低慢性發炎風險。",
            "建議每週記錄一次體重與腰圍變化，預防體位逐步跨入過重或三高風險區。",
        ],
    }

    return personas


def train_hw3(df: pd.DataFrame) -> tuple[StandardScaler, KMeans, dict]:
    """Train HW3 StandardScaler + KMeans (K=4) without using Diabetes_binary."""
    print("\n[HW3] 開始訓練健康生活型態族群分群模型 (K=4)...")
    X_cluster = df[HW3_CLUSTER_FEATURES].copy()
    assert "Diabetes_binary" not in X_cluster.columns, "非監督分群不可包含目標標籤！"

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)

    kmeans = KMeans(n_clusters=4, n_init=10, random_state=RANDOM_STATE)
    clusters = kmeans.fit_predict(X_scaled)

    df_tmp = df.copy()
    df_tmp["Cluster"] = clusters

    profile_raw = df_tmp.groupby("Cluster")[HW3_CLUSTER_FEATURES].mean()
    profile_raw["真實糖尿病比例(%)"] = df_tmp.groupby("Cluster")["Diabetes_binary"].mean() * 100
    counts = df_tmp["Cluster"].value_counts().sort_index()
    profile_raw["人數"] = counts
    profile_raw["佔比(%)"] = counts / len(df_tmp) * 100

    personas = _assign_cluster_personas(profile_raw)
    profile_raw["族群名稱"] = [personas[c]["name"] for c in profile_raw.index]

    # Z-score means per cluster for heatmap
    X_scaled_df = pd.DataFrame(X_scaled, columns=HW3_CLUSTER_FEATURES)
    X_scaled_df["Cluster"] = clusters
    cluster_z_means = X_scaled_df.groupby("Cluster").mean()

    # PCA 2D projection (sample 3,000 points for interactive plotting)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    rng = np.random.RandomState(RANDOM_STATE)
    sample_idx = rng.choice(len(df_tmp), size=min(3000, len(df_tmp)), replace=False)

    pca_sample_df = pd.DataFrame({
        "PC1": X_pca[sample_idx, 0],
        "PC2": X_pca[sample_idx, 1],
        "Cluster": clusters[sample_idx],
        "族群名稱": [personas[c]["name"] for c in clusters[sample_idx]],
    })
    centers_pca = pca.transform(kmeans.cluster_centers_)

    overall_means = df[HW3_CLUSTER_FEATURES].mean().to_dict()
    overall_means["真實糖尿病比例(%)"] = float(df["Diabetes_binary"].mean() * 100)

    print("[HW3] 分群完成！各群統計：")
    print(profile_raw[["族群名稱", "人數", "佔比(%)", "BMI", "Age", "HighBP", "DiffWalk", "真實糖尿病比例(%)"]].round(2).to_string())

    cluster_artifacts = {
        "cluster_features": HW3_CLUSTER_FEATURES,
        "profile_raw": profile_raw,
        "cluster_z_means": cluster_z_means,
        "personas": personas,
        "overall_means": overall_means,
        "pca_sample_df": pca_sample_df,
        "centers_pca": centers_pca,
        "pca_var_ratio": pca.explained_variance_ratio_,
    }
    return scaler, kmeans, cluster_artifacts


def compute_bmi_stats(df: pd.DataFrame) -> dict:
    """Compute BMI distribution statistics from full CDC dataset."""
    bmi = df["BMI"]
    counts, edges = np.histogram(bmi.clip(12, 60), bins=32, range=(12, 60))
    return {
        "mean": float(bmi.mean()),
        "median": float(bmi.median()),
        "std": float(bmi.std()),
        "p25": float(bmi.quantile(0.25)),
        "p75": float(bmi.quantile(0.75)),
        "p90": float(bmi.quantile(0.90)),
        "hist_counts": counts,
        "hist_edges": edges,
        "sorted_sample": np.sort(bmi.sample(n=10000, random_state=RANDOM_STATE).values),
    }


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    df = load_dataset()

    rf_model, hw1_insights = train_hw1(df)
    gc.collect()
    hw2_insights = analyze_hw2(df)
    gc.collect()
    hw3_scaler, hw3_kmeans, cluster_profiles = train_hw3(df)
    gc.collect()
    bmi_stats = compute_bmi_stats(df)

    insights_bundle = {
        "dataset_info": {
            "total_rows": int(len(df)),
            "positive_count": int(df["Diabetes_binary"].sum()),
            "positive_rate_pct": float(df["Diabetes_binary"].mean() * 100),
        },
        "bmi_stats": bmi_stats,
        "hw1": hw1_insights,
        "hw2": hw2_insights,
    }

    joblib.dump(rf_model, os.path.join(MODELS_DIR, "hw1_rf_model.joblib"), compress=3)
    joblib.dump(hw3_scaler, os.path.join(MODELS_DIR, "hw3_scaler.joblib"))
    joblib.dump(hw3_kmeans, os.path.join(MODELS_DIR, "hw3_kmeans.joblib"))
    joblib.dump(cluster_profiles, os.path.join(MODELS_DIR, "cluster_profiles.joblib"))
    joblib.dump(insights_bundle, os.path.join(MODELS_DIR, "insights_bundle.joblib"))

    print(f"\n[完成] 所有模型與統計資料已成功儲存至 '{MODELS_DIR}/'！")


if __name__ == "__main__":
    main()
