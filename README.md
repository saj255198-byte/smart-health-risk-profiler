# 🩺 Smart Health Risk Profiler — 智慧代謝健康初篩助手

一款面向一般大眾、以溫暖易讀為核心的代謝與慢性病風險初篩 Web 應用。系統採用離線訓練、線上即時推論架構，零外部 API 依賴，提供貼近台灣生活與飲食情境的個人化白話衛教建議，並內建獨立的「系統原理與資料洞察」專頁。

---

## ✨ 系統特色

1. **流程式評估體驗（無側邊欄干擾）**：
   - 首頁先以白話介紹系統用途，再引導使用者依序完成「基本資料與 BMI → 三高與習慣 → 身心與背景 → 專屬評估報告」。
   - 內建即時 BMI 計算機（同步對照**台灣衛福部國健署 24/27 標準**與 WHO 標準），家庭年收入依**台美所得分位數**對標為新台幣萬元區間。
2. **高敏感度風險初篩與族群畫像**：
   - 採用平衡隨機森林模型與 **40% 初篩提醒線**，以降低漏診為首要目標（Recall ≈ 89.6%）。
   - 結合非監督式生活型態分群，協助使用者了解自己所屬的健康族群輪廓、相對全體平均的指標差異，並獲得個人化行動指南。
3. **獨立「系統原理與資料洞察」專頁**：
   - 以白話文完整解析高敏感度初篩設計、影響 BMI 的關鍵因素，以及 4 大生活型態族群的事後驗證結果。

---

## 🏗️ 系統架構

```text
[離線訓練階段]
cdc_diabetes_891.csv (253,680 筆)
   └── train_pipeline.py ──► models/ (預訓練模型、Scaler、族群畫像與洞察統計)

[線上服務階段 (Docker / 雲端常駐，完全離線推論)]
app.py (Streamlit 流程式前端)
   └── 載入 models/ 進行毫秒級即時推論與個人化衛教建議生成
```

---

## 🚀 本機啟動方式

### 1. 安裝套件
```bash
pip install -r requirements.txt
```

### 2. 產生預訓練模型（若 `models/` 尚未存在）
```bash
python3 train_pipeline.py
```

### 3. 啟動 Web 應用
```bash
streamlit run app.py
```

---

## ☁️ 雲端「不休眠」部署指南（推薦作為作品集）

Streamlit Community Cloud 免費版在無人造訪時會自動休眠。若希望作為專題作品集**常駐不休眠**，專案已內建 [Dockerfile](Dockerfile)，建議部署至以下平台：

### 方案 A：Google Cloud Run
```bash
gcloud run deploy smart-health-risk-profiler \
  --source . \
  --region asia-east1 \
  --allow-unauthenticated \
  --min-instances 1 \
  --memory 1Gi
```

### 方案 B：Zeabur / Railway（GitHub 一鍵常駐部署）
1. 將本專案（含 `Dockerfile` 與訓練好的 `models/` 資料夾）推送至 GitHub（注意：`cdc_diabetes_891.csv` 不要上傳）。
2. 在 **Zeabur** 或 **Railway** 選擇「Deploy from GitHub Repo」，平台會自動偵測 `Dockerfile` 並建置啟動（不會自動休眠）。

---

## ⚠️ 免責聲明

本系統基於美國疾病管制與預防中心（CDC）BRFSS 253,680 筆公開問卷資料建置，**非台灣本土臨床診斷工具**，僅供健康風險趨勢參考與衛教展示。因台灣衛福部國健署 BMI 切點（過重 ≥ 24、肥胖 ≥ 27）與健保醫療環境皆與美國不同，實際健康評估與診斷請務必以專業醫療人員為準。
