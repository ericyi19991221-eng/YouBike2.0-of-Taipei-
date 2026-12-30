# 🚲 台北市共享運具潮汐缺車分析與需求預測系統

以台北市 YouBike 2.0 公開即時資料為核心，模擬共享運具（如 WeMo / GoShare / YouBike）營運團隊從 **資料擷取 → SQL Data Mart 指標建置 → Geohash 空間熱點分析 → 統計假設檢定 → LightGBM 供給率預測** 的端到端資料分析與互動式儀表板專案。

---

## ✨ 儀表板核心功能（`app.py`）

1. **即時資料串接＋自動備援機制**
   - 優先串接台北市 YouBike 2.0 即時 API（每 5 分鐘自動快取，支援手動一鍵刷新）。
   - 若政府 API 暫時維護或連線逾時，自動切換讀取專案內的本機快照檔 `youbike_stations_snapshot.csv`，確保履歷連結 24 小時不中斷。
2. **步驟 2｜SQL Data Mart 與各行政區缺車分析**
   - 使用 SQLAlchemy + SQLite 記憶體資料庫建立 `mart_station_status` 檢視表（語法相容 PostgreSQL）。
   - 互動式 Plotly 橫條圖標示缺車率 Top 3 行政區，並提供可搜尋、可匯出 CSV 的站點明細表。
3. **步驟 3｜Geohash 空間熱點地圖與大站 vs. 小站統計檢定**
   - 使用 PyGeohash 將站點轉換為固定空間網格（支援 5 / 6 / 7 碼切換），搭配 Folium 繪製互動式缺車熱力地圖（內建國土測繪中心電子地圖與 OpenStreetMap 底圖切換）。
   - 使用 SciPy 執行雙尾 **Mann-Whitney U 檢定**，比較大型站點與中小型站點的供給率分布，自動輸出統計顯著性結論與調度建議。
4. **步驟 4｜LightGBM 供給率預測與單站即時模擬器**
   - 以原生 LightGBM 迴歸模型預測各站點車輛供給率，呈現 MAE / RMSE / R²、特徵重要性（Split / Gain）與預測值 vs. 實際值散佈圖。
   - 內建 **What-If 單站模擬器**，可即時調整行政區、車柱規模與經緯度，試算預期供給率與缺車風險。

---

## 📁 主要檔案說明

| 檔案 | 說明 |
| --- | --- |
| `app.py` | Streamlit 互動式儀表板主程式（部署入口） |
| `requirements.txt` | Python 套件相依清單（Streamlit Cloud 會自動安裝） |
| `packages.txt` | Streamlit Cloud Linux 系統套件（`libgomp1`，供 LightGBM 使用） |
| `.streamlit/config.toml` | Streamlit 介面主題設定 |
| `youbike_stations_snapshot.csv` | YouBike 2.0 站點快照（API 無法連線時的自動備援資料） |
| `取得公開資料...py` 等 7 支腳本 | 原始分步驟資料擷取、建庫、統計檢定、靜態繪圖與建模程式 |

---

## 💻 本機啟動方式

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## ☁️ 免費部署到 Streamlit Community Cloud（24 小時線上互動）

1. **建立 GitHub Repository 並上傳專案**
   - 前往 [GitHub](https://github.com/new) 建立一個新的 **Public** Repository（例如 `taipei-mobility-shortage-dashboard`）。
   - 將本資料夾的檔案推上 GitHub（至少需包含 `app.py`、`requirements.txt`、`packages.txt`、`.streamlit/config.toml`、`youbike_stations_snapshot.csv`）。
2. **連接 Streamlit Community Cloud**
   - 使用 GitHub 帳號登入 [share.streamlit.io](https://share.streamlit.io/)。
   - 點選右上角 **Create app** → **Deploy a public app from GitHub**。
   - 選擇你剛建立的 Repository、Branch（通常為 `main`），**Main file path** 填入 `app.py`。
   - 點選 **Deploy!**，等待約 2–4 分鐘完成套件安裝與建置。
3. **放進履歷與 GitHub**
   - 部署完成後會取得專屬公開網址（例如 `https://your-app-name.streamlit.app`），即可直接貼在履歷作品集與 GitHub README 頂部。
