# 系統架構圖（System Architecture）

本文件以 Mermaid 圖表說明 **Smart Health Risk Profiler** 的離線訓練、線上推論與使用者互動流程。

---

## 1. 整體系統架構（離線訓練 × 線上服務 × 自動容錯）

```mermaid
flowchart LR
    subgraph Offline["離線訓練與分析管線 (train_pipeline.py)"]
        Raw["UCI CDC 891 資料集<br/>(253,680 筆)"] --> Clean["資料清理與切分<br/>(移除 ID / 80-20 切分)"]
        Clean --> HW1["HW1 分類訓練<br/>Balanced RandomForest"]
        Clean --> HW2["HW2 迴歸邊界診斷<br/>4 組模型基準比較"]
        Clean --> HW3["HW3 非監督分群<br/>StandardScaler + KMeans(K=4)"]
    end

    subgraph Artifacts["持久化產物 (models/)"]
        M1["hw1_rf_model.joblib"]
        M2["hw3_scaler.joblib & hw3_kmeans.joblib"]
        M3["cluster_profiles.joblib & insights_bundle.joblib"]
    end

    HW1 --> M1
    HW3 --> M2
    HW1 & HW2 & HW3 --> M3

    subgraph Online["線上 Web 應用 (app.py / Streamlit)"]
        Loader["@st.cache_resource<br/>load_artifacts()"]
        UI_Flow["四步驟評估流程<br/>(Step 0 → Step 4)"]
        UI_Insight["系統原理與洞察專頁<br/>(3 大分析分頁)"]
    end

    M1 & M2 & M3 --> Loader
    Loader -->|"版本不相容或遺失時<br/>自動觸發重建"| Offline
    Loader --> UI_Flow
    Loader --> UI_Insight
```

---

## 2. 使用者互動與即時推論時序圖

```mermaid
sequenceDiagram
    actor User as 使用者
    participant UI as Streamlit 前端 (app.py)
    participant Cache as 模型快取 (@st.cache_resource)
    participant Engine as 推論與衛教規則引擎

    User->>UI: 開啟網頁 (Step 0 首頁導覽)
    UI->>Cache: 請求預訓練模型與洞察統計
    Cache-->>UI: 回傳快取物件 (< 10ms)

    User->>UI: Step 1 輸入性別、年齡、身高、體重
    UI-->>User: 即時換算 BMI + 標註國健署(24/27)與 CDC 百分位

    User->>UI: Step 2 & 3 填寫三高病史、生活習慣與新台幣所得級距
    User->>UI: 點擊「產生專屬評估報告」 (Step 4)

    UI->>Engine: 傳入 21 項特徵 (HW1) 與 11 項特徵 (HW3)
    Engine-->>UI: 回傳風險機率 (門檻 0.40)、所屬生活族群與 Z-score 比較
    UI-->>User: 渲染風險儀表板、風險標籤與個人化衛教建議

    User->>UI: 點擊「系統原理與洞察」
    UI-->>User: 顯示預計算圖表 (ROC、BMI 關聯、熱力圖、PCA 2D)
```

---

## 3. 核心推論資料流（Feature Routing）

```mermaid
flowchart TD
    Input["使用者表單輸入<br/>(身高/體重 + 20 項問卷指標)"] --> BMI["前端即時計算 BMI<br/>+ 台灣國健署 24/27 分級"]
    BMI --> Vec21["組合 21 項分類特徵向量"]
    BMI --> Vec11["抽取 11 項生活型態特徵<br/>(不含目標標籤)"]

    Vec21 --> RF["Balanced Random Forest<br/>predict_proba()"]
    RF --> Thresh{"風險機率 >= 0.40 ?"}
    Thresh -->|"是"| High["高風險初篩陽性<br/>建議抽血檢查 HbA1c / 空腹血糖"]
    Thresh -->|"25% ~ 40%"| Mid["中度留意區間<br/>飲食減糖與運動介入"]
    Thresh -->|"低於 25%"| Low["低風險區間<br/>維持健康習慣"]

    Vec11 --> Scaler["StandardScaler.transform()"]
    Scaler --> KM["KMeans(K=4).predict()"]
    KM --> Persona["對應 4 大生活族群畫像<br/>+ 個人 vs 族群 Z-score 比較"]

    High & Mid & Low & Persona --> Advice["個人化衛教行動指南"]
```
