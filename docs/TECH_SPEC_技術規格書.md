# 技術規格書（Technical Specification）— Smart Health Risk Profiler

## 1. 系統模組與檔案結構

| 檔案／目錄 | 職責說明 |
| :--- | :--- |
| `feature_config.py` | 共用常數與業務邏輯：21 項分類特徵順序、11 項分群特徵順序、中文標籤對照、問卷選項字典、台灣國健署 BMI 切點函式。 |
| `train_pipeline.py` | 離線訓練與診斷管線：資料下載／快取、HW1 分類訓練、HW2 迴歸邊界基準、HW3 非監督分群與 PCA、計算全數據統計表並持久化至 `models/`。 |
| `app.py` | Streamlit 線上應用主程式：流程式多步驟狀態機（`step 0..4`）、頁首導覽切換、Plotly 互動視覺化、個人化衛教規則引擎、跨版本模型自動重建機制。 |
| `models/` | 序列化產物：`hw1_rf_model.joblib`、`hw3_scaler.joblib`、`hw3_kmeans.joblib`、`cluster_profiles.joblib`、`insights_bundle.joblib`。 |
| `.streamlit/config.toml` | 主題配色與安全設定（關閉匿名遙測、啟用 CORS/XSRF 防護、正式環境隱藏堆疊錯誤）。 |
| `Dockerfile` | 生產環境容器映像定義（非 Root `appuser`、內建 `/_stcore/health` 健康檢查）。 |
| `tests/test_acceptance.py` | 可執行驗收測試套件，驗證 BMI 切點、特徵契約、模型推論區辨力與 Streamlit 全流程端對端渲染。 |

---

## 2. 資料管線與特徵規格

### 2.1 資料來源與清理
- **資料集**：UCI ML Repository ID 891 — CDC Diabetes Health Indicators（BRFSS 電話健康調查）。
- **規模**：原始完整資料 **253,680 筆 × 22 欄**（含目標變數 `Diabetes_binary`，陽性佔比約 **13.9%**）。
- **清理規則**：
  1. 偵測並移除無意義流水號欄位 `ID`（避免模型學到偽相關）。
  2. 資料切分：`train_test_split(test_size=0.2, random_state=42)`，嚴格遵守先切分再標準化原則，杜絕資料洩漏（Data Leakage）。
  3. 迴歸基準（HW2）額外過濾極端問卷離群值 `15 <= BMI <= 60`，保留 **252,807 筆**（佔比 99.66%）。

### 2.2 台灣在地化映射規格
- **BMI 切點（`classify_taiwan_bmi`）**：依據衛福部國民健康署成人體位標準：`<18.5` 過輕、`18.5–23.9` 健康體位、`24.0–26.9` 過重、`>=27.0` 肥胖。
- **家庭年收入（`INCOME_OPTIONS`）**：因台美物價與薪資水準差異，不採用匯率直乘，而依台灣主計總處與美國家庭所得分布（購買力平價分位數）對標 1–8 級距（從「未滿 40 萬元／年」至「170 萬元以上／年」，第 6 級距「105–130 萬元／年」對應中位數區間）。

---

## 3. 模型規格與實測基準（Benchmark）

### 3.1 糖尿病風險初篩（監督式二元分類）
- **主模型**：`RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=20, class_weight="balanced", n_jobs=-1, random_state=42)`
- **決策門檻**：`DEFAULT_THRESHOLD = 0.40`（高敏感度初篩）
- **全數據測試集（50,736 筆）實測基準**：

| 模型與門檻設定 | Accuracy | Precision (類別1) | Recall (類別1) | F1-score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. 基準邏輯斯迴歸（未平衡） | 0.8659 | 0.5455 | 0.1654 | 0.2538 | 0.8264 |
| 2. 平衡邏輯斯迴歸（Balanced） | 0.7312 | 0.3104 | 0.7769 | 0.4436 | 0.8266 |
| 3. 平衡隨機森林（門檻 0.50） | 0.7248 | 0.3070 | 0.7915 | 0.4424 | 0.8309 |
| **4. 平衡隨機森林（初篩門檻 0.40）** | **0.6377** | **0.2621** | **0.8958** | **0.4055** | **0.8309** |

### 3.2 BMI 迴歸基準與資訊上限診斷
- **測試集（50,562 筆）實測基準**：

| 模型 | 訓練集 $R^2$ | 測試集 $R^2$ | 測試集 MAE | 測試集 RMSE | 技術判讀 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 1. 多重線性迴歸 | 0.1580 | 0.1568 | 4.178 | 5.520 | 欠擬合／線性受限 |
| 2. 決策樹（未限深度） | 0.8713 | -0.5913 | 5.595 | 7.583 | 典型嚴重過擬合 |
| 3. 決策樹（`max_depth=6`） | 0.1758 | 0.1704 | 4.133 | 5.475 | 剪枝恢復泛化 |
| 4. 隨機森林迴歸 | 0.2228 | 0.1952 | 4.066 | 5.393 | 觸及問卷特徵資訊上限 |

### 3.3 生活型態族群分群（非監督式學習）
- **特徵集（11 項，嚴禁包含 `Diabetes_binary`）**：`BMI`, `GenHlth`, `PhysHlth`, `MentHlth`, `Age`, `Income`, `HighBP`, `HighChol`, `PhysActivity`, `DiffWalk`, `Smoker`。
- **管線**：`StandardScaler` → `KMeans(n_clusters=4, n_init=10, random_state=42)` → `PCA(n_components=2)`（僅供 2D 視覺化）。
- **動態族群命名**：由 `_assign_cluster_personas()` 依群中心數值特徵自動對應 4 類畫像（不寫死 Cluster 編號），確保重訓後語意一致：
  1. **年輕健康活躍群**：佔比 `39.19%`，事後驗證糖尿病比例 **`2.93%`**
  2. **亞健康／生活壓力與習慣風險群**：佔比 `17.02%`，事後驗證糖尿病比例 **`16.50%`**
  3. **中高齡三高代謝風險群**：佔比 `30.44%`，事後驗證糖尿病比例 **`18.48%`**
  4. **多重慢病與行動受限高危群**：佔比 `13.35%`，事後驗證糖尿病比例 **`32.58%`**

---

## 4. 雲端容錯、資安與隱私架構

1. **跨版本模型自動重建（Self-Healing Artifact Loader）**：
   - `load_artifacts()` 優先載入 `models/*.joblib`；若偵測到檔案缺失或因雲端與本機 `scikit-learn` / `numpy` 版本差異拋出 `TypeError`、`ValueError`、`AttributeError`、`ModuleNotFoundError`，會自動呼叫 `train_pipeline.main()` 以當前伺服器環境重建模型並快取於 `@st.cache_resource`。
2. **容器與應用資安防護**：
   - `Dockerfile` 採用非特權帳號 `appuser` 執行，並配置 `/_stcore/health` `HEALTHCHECK`。
   - `.streamlit/config.toml` 開啟 `enableCORS = true`、`enableXsrfProtection = true`，關閉 `gatherUsageStats` 與 `showErrorDetails`。
   - 全程無資料庫寫入、無 PII 儲存、所有 HTML 輸出僅渲染受控選項，阻絕 XSS 與個資外洩風險。
