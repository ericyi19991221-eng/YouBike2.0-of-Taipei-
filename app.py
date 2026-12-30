"""
台北市共享運具潮汐缺車分析與需求預測系統（Streamlit 互動式儀表板）
整合流程：
1. 公開資料擷取：即時抓取台北市 YouBike 2.0 API（5 分鐘快取），連線失敗自動備援本機快照 CSV
2. SQL Data Mart：使用 SQLAlchemy + SQLite 記憶體資料庫建立 mart_station_status 檢視表與商業指標
3. 空間熱點與統計檢定：PyGeohash 網格缺車熱力地圖（Folium）＋ 大站 vs. 小站 Mann-Whitney U 檢定（Plotly）
4. 機器學習預測：LightGBM 原生 API 供給率預測模型評估（Plotly）＋ 即時單站供給率模擬器
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import folium
import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pygeohash as pgh
import requests
import streamlit as st
from scipy import stats
from sqlalchemy import create_engine, text

# ==============================================================================
# 常數與頁面設定
# ==============================================================================
YOUBIKE_API_URL = (
    "https://tcgbusfs.blob.core.windows.net/dotapp/youbike/v2/youbike_immediate.json"
)
BASE_DIR = Path(__file__).resolve().parent
SNAPSHOT_PATH = BASE_DIR / "youbike_stations_snapshot.csv"

REQUIRED_COLUMNS = [
    "sno",
    "sna",
    "sarea",
    "mday",
    "Quantity",
    "available_rent_bikes",
    "available_return_bikes",
    "latitude",
    "longitude",
    "act",
]

FEATURE_LABELS = {
    "latitude": "緯度 (latitude)",
    "longitude": "經度 (longitude)",
    "total_docks": "總車柱數 (total_docks)",
    "district": "行政區 (district)",
}

STATUS_LABELS = {
    "Shortage": "🔴 缺車警戒",
    "Balanced": "🟢 供需平衡",
    "Full": "🔵 接近滿位",
}

st.set_page_config(
    page_title="台北市共享運具潮汐缺車分析與需求預測系統",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 輕量化自訂樣式，提升履歷展示質感
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(248, 249, 250, 0.7);
        border: 1px solid rgba(49, 51, 63, 0.12);
        border-radius: 10px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 步驟 1：資料擷取（即時 API + 5 分鐘快取 + 本機快照自動備援）
# ==============================================================================
def _clean_raw_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw[REQUIRED_COLUMNS].copy()
    df["sno"] = df["sno"].astype(str)
    df["sna"] = df["sna"].astype(str)
    df["sarea"] = df["sarea"].astype(str)
    df["mday"] = pd.to_datetime(df["mday"], errors="coerce")

    for num_col in [
        "Quantity",
        "available_rent_bikes",
        "available_return_bikes",
        "latitude",
        "longitude",
        "act",
    ]:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    return df


@st.cache_data(ttl=300, show_spinner=False)
def fetch_raw_stations() -> tuple[pd.DataFrame, str, str | None]:
    """
    優先抓取台北市 YouBike 2.0 即時 API（快取 5 分鐘）；
    若 API 連線逾時或異常，自動改讀本機快照 CSV。
    """
    try:
        response = requests.get(YOUBIKE_API_URL, timeout=15)
        response.raise_for_status()
        raw_data = response.json()
        df = _clean_raw_dataframe(pd.DataFrame(raw_data))
        if df.empty:
            raise ValueError("API 回傳空資料集")
        return df, "live_api", None
    except Exception as api_err:
        if not SNAPSHOT_PATH.exists():
            raise RuntimeError(
                f"無法連線 YouBike 即時 API（{api_err}），且找不到備援快照檔 {SNAPSHOT_PATH.name}。"
            ) from api_err
        df_snap = pd.read_csv(SNAPSHOT_PATH, dtype={"sno": str})
        df = _clean_raw_dataframe(df_snap)
        return df, "snapshot_fallback", str(api_err)


# ==============================================================================
# 步驟 2：SQL Data Mart（SQLAlchemy + SQLite 記憶體資料庫）
# ==============================================================================
def build_sql_view_statement(shortage_threshold: float, full_threshold: float) -> str:
    return f"""
CREATE VIEW mart_station_status AS
SELECT
    sno,
    sna AS station_name,
    sarea AS district,
    mday,
    latitude,
    longitude,
    Quantity AS total_docks,
    available_rent_bikes AS avail_bikes,
    available_return_bikes AS avail_docks,
    ROUND(CAST(available_rent_bikes AS FLOAT) / NULLIF(Quantity, 0), 4) AS supply_ratio,
    CASE
        WHEN CAST(available_rent_bikes AS FLOAT) / NULLIF(Quantity, 0) < {shortage_threshold:.2f} THEN 'Shortage'
        WHEN CAST(available_rent_bikes AS FLOAT) / NULLIF(Quantity, 0) > {full_threshold:.2f} THEN 'Full'
        ELSE 'Balanced'
    END AS status_tag
FROM raw_stations
WHERE CAST(act AS INTEGER) = 1 AND Quantity > 0;
""".strip()


SUMMARY_SQL = """
SELECT
    district,
    COUNT(*) AS total_stations,
    SUM(CASE WHEN status_tag = 'Shortage' THEN 1 ELSE 0 END) AS shortage_stations,
    SUM(CASE WHEN status_tag = 'Full' THEN 1 ELSE 0 END) AS full_stations,
    ROUND(100.0 * SUM(CASE WHEN status_tag = 'Shortage' THEN 1 ELSE 0 END) / COUNT(*), 1) AS shortage_pct,
    ROUND(100.0 * AVG(supply_ratio), 1) AS avg_supply_pct
FROM mart_station_status
GROUP BY district
ORDER BY shortage_pct DESC, shortage_stations DESC;
""".strip()


@st.cache_data(ttl=300, show_spinner=False)
def build_data_mart(
    df_raw: pd.DataFrame,
    shortage_threshold: float = 0.10,
    full_threshold: float = 0.90,
) -> tuple[pd.DataFrame, pd.DataFrame, tuple[str, str], str]:
    """
    在 SQLite 記憶體資料庫中建立 raw_stations 與 mart_station_status 檢視表，
    完整保留 SQL Data Mart 邏輯並確保雲端多人同時瀏覽時不會發生檔案鎖定。
    """
    engine = create_engine("sqlite:///:memory:")
    df_for_sql = df_raw.copy()
    df_for_sql["mday"] = df_for_sql["mday"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df_for_sql.to_sql("raw_stations", engine, if_exists="replace", index=False)

    view_sql = build_sql_view_statement(shortage_threshold, full_threshold)

    with engine.begin() as conn:
        conn.execute(text("DROP VIEW IF EXISTS mart_station_status;"))
        conn.execute(text(view_sql))

    df_mart = pd.read_sql("SELECT * FROM mart_station_status", engine)
    df_mart = df_mart.dropna(
        subset=["latitude", "longitude", "supply_ratio", "total_docks"]
    ).copy()
    df_district_kpi = pd.read_sql(SUMMARY_SQL, engine)

    time_info = pd.read_sql(
        "SELECT MIN(mday) AS start_time, MAX(mday) AS end_time FROM raw_stations",
        engine,
    )
    start_time = str(time_info["start_time"].iloc[0] or "N/A")
    end_time = str(time_info["end_time"].iloc[0] or "N/A")

    engine.dispose()
    return df_mart, df_district_kpi, (start_time, end_time), view_sql


# ==============================================================================
# 步驟 3：Geohash 網格空間熱點分析與 Folium 地圖
# ==============================================================================
def compute_geohash_hotspots(df: pd.DataFrame, precision: int = 6) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[
                "geohash",
                "district",
                "station_count",
                "avg_supply",
                "shortage_count",
                "shortage_pct",
            ]
        )

    work = df.copy()
    work["is_shortage"] = work["status_tag"] == "Shortage"
    work["geohash"] = [
        pgh.encode(lat, lon, precision=precision)
        for lat, lon in zip(work["latitude"], work["longitude"])
    ]

    def _mode_district(series: pd.Series) -> str:
        modes = series.mode()
        return str(modes.iloc[0]) if not modes.empty else str(series.iloc[0])

    gh_df = (
        work.groupby("geohash", as_index=False)
        .agg(
            district=("district", _mode_district),
            station_count=("sno", "count"),
            avg_supply=("supply_ratio", "mean"),
            shortage_count=("is_shortage", "sum"),
        )
        .sort_values(
            ["shortage_count", "avg_supply"], ascending=[False, True]
        )
        .reset_index(drop=True)
    )
    gh_df["shortage_pct"] = (
        gh_df["shortage_count"] / gh_df["station_count"] * 100.0
    ).round(1)
    return gh_df


def build_geohash_folium_map(
    gh_df: pd.DataFrame, show_only_shortage: bool = True
) -> tuple[folium.Map, int]:
    plot_df = gh_df[gh_df["shortage_count"] > 0] if show_only_shortage else gh_df

    m = folium.Map(
        location=[25.0330, 121.5654],
        zoom_start=12,
        tiles=None,
    )
    # 國土測繪中心台灣電子地圖（預設）+ OpenStreetMap（免 API Key，支援海外瀏覽切換）
    folium.TileLayer(
        tiles="https://wmts.nlsc.gov.tw/wmts/EMAP/default/GoogleMapsCompatible/{z}/{y}/{x}",
        attr="國土測繪中心 (NLSC)",
        name="國土測繪中心電子地圖（中文）",
        overlay=False,
        control=True,
    ).add_to(m)
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="OpenStreetMap 標準底圖",
        overlay=False,
        control=True,
    ).add_to(m)

    all_bounds: list[list[list[float]]] = []
    added_count = 0

    for _, row in plot_df.iterrows():
        lat, lon, lat_err, lon_err = pgh.decode_exactly(row["geohash"])
        bounds = [[lat - lat_err, lon - lon_err], [lat + lat_err, lon + lon_err]]
        all_bounds.append(bounds)

        sc = int(row["shortage_count"])
        if sc >= 10:
            color = "#b30000"
        elif sc >= 5:
            color = "#e34a33"
        elif sc >= 1:
            color = "#fdbb84"
        else:
            color = "#74c476"

        popup_html = (
            f"<div style='font-family: sans-serif; line-height: 1.5;'>"
            f"<b>Geohash: {row['geohash']}（{row['district']}）</b><br>"
            f"總站數：{int(row['station_count'])} 站<br>"
            f"缺車站數：{sc} 站（{row['shortage_pct']:.1f}%）<br>"
            f"平均供給率：{row['avg_supply']:.1%}"
            f"</div>"
        )

        folium.Rectangle(
            bounds=bounds,
            color=color,
            weight=1.2,
            fill=True,
            fill_color=color,
            fill_opacity=0.55 if sc > 0 else 0.25,
            tooltip=f"{row['district']}（{row['geohash']}）：缺車 {sc} 站 / 共 {int(row['station_count'])} 站",
            popup=folium.Popup(popup_html, max_width=260),
        ).add_to(m)
        added_count += 1

    if all_bounds:
        m.fit_bounds(
            [
                [min(b[0][0] for b in all_bounds), min(b[0][1] for b in all_bounds)],
                [max(b[1][0] for b in all_bounds), max(b[1][1] for b in all_bounds)],
            ],
            padding=(20, 20),
        )

    folium.LayerControl(collapsed=True).add_to(m)
    return m, added_count


# ==============================================================================
# 步驟 4：LightGBM 供給率預測模型（原生 API + 測試評估 + 單站推論）
# ==============================================================================
@st.cache_data(ttl=300, show_spinner=False)
def train_lightgbm_model(df_all: pd.DataFrame) -> dict[str, Any]:
    """
    使用全台北市營運站點資料訓練 LightGBM 迴歸模型，預測站點車輛供給率。
    將模型轉為字串快取，確保 Streamlit Cloud 快取序列化穩定且推論迅速。
    """
    features = ["latitude", "longitude", "total_docks", "district"]
    work = df_all[
        ["sno", "station_name", "district", "latitude", "longitude", "total_docks", "supply_ratio"]
    ].dropna().copy()

    district_categories = sorted(work["district"].astype(str).unique().tolist())
    work["district"] = pd.Categorical(work["district"], categories=district_categories)

    df_shuffled = work.sample(frac=1, random_state=42).reset_index(drop=True)
    split_idx = int(len(df_shuffled) * 0.8)

    train_df = df_shuffled.iloc[:split_idx]
    test_df = df_shuffled.iloc[split_idx:].copy()

    X_train, y_train = train_df[features], train_df["supply_ratio"]
    X_test, y_test = test_df[features], test_df["supply_ratio"]

    train_data = lgb.Dataset(X_train, label=y_train, categorical_feature=["district"])
    params = {
        "objective": "regression",
        "metric": "mae",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "seed": 42,
        "verbose": -1,
    }
    model = lgb.train(params, train_data, num_boost_round=200)

    y_pred = np.clip(model.predict(X_test), 0.0, 1.0)
    mae = float(np.mean(np.abs(y_test.values - y_pred)))
    rmse = float(np.sqrt(np.mean((y_test.values - y_pred) ** 2)))
    ss_res = float(np.sum((y_test.values - y_pred) ** 2))
    ss_tot = float(np.sum((y_test.values - np.mean(y_test.values)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    importance_df = pd.DataFrame(
        {
            "feature": features,
            "label": [FEATURE_LABELS[f] for f in features],
            "split_importance": model.feature_importance(importance_type="split"),
            "gain_importance": model.feature_importance(importance_type="gain"),
        }
    ).sort_values("split_importance", ascending=True)

    test_eval_df = test_df[
        ["station_name", "district", "total_docks", "supply_ratio"]
    ].copy()
    test_eval_df["district"] = test_eval_df["district"].astype(str)
    test_eval_df["actual_pct"] = (test_eval_df["supply_ratio"] * 100).round(1)
    test_eval_df["pred_ratio"] = y_pred
    test_eval_df["pred_pct"] = (y_pred * 100).round(1)
    test_eval_df["abs_err_pct"] = np.abs(
        test_eval_df["actual_pct"] - test_eval_df["pred_pct"]
    ).round(1)

    return {
        "model_str": model.model_to_string(),
        "district_categories": district_categories,
        "train_count": len(train_df),
        "test_count": len(test_df),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "importance_df": importance_df,
        "test_eval_df": test_eval_df,
    }


def predict_single_station(
    model_str: str,
    district_categories: list[str],
    district: str,
    total_docks: int,
    latitude: float,
    longitude: float,
) -> float:
    booster = lgb.Booster(model_str=model_str)
    sample = pd.DataFrame(
        {
            "latitude": [float(latitude)],
            "longitude": [float(longitude)],
            "total_docks": [int(total_docks)],
            "district": pd.Categorical([district], categories=district_categories),
        }
    )
    pred = float(booster.predict(sample)[0])
    return float(np.clip(pred, 0.0, 1.0))


# ==============================================================================
# 主應用程式介面
# ==============================================================================
def main() -> None:
    st.title("🚲 台北市共享運具潮汐缺車分析與需求預測系統")
    st.caption(
        "即時 YouBike 2.0 監控 × SQL Data Mart × Geohash 空間熱點 × 統計假設檢定 × LightGBM 供給率預測"
    )

    # --- 讀取資料 ---
    with st.spinner("正在載入台北市 YouBike 2.0 站點資料並建立 SQL Data Mart..."):
        try:
            df_raw, data_source, fallback_reason = fetch_raw_stations()
        except Exception as err:
            st.error(f"資料載入失敗：{err}")
            st.stop()

    # --- 側邊欄控制項 ---
    with st.sidebar:
        st.header("⚙️ 儀表板控制面板")

        if st.button("🔄 立即重新抓取即時資料", width="stretch"):
            fetch_raw_stations.clear()
            build_data_mart.clear()
            train_lightgbm_model.clear()
            st.rerun()

        if data_source == "live_api":
            st.success("🟢 資料來源：台北市 YouBike 2.0 即時 API（每 5 分鐘自動快取）")
        else:
            st.warning("🟡 資料來源：本機快照備援（`youbike_stations_snapshot.csv`）")
            if fallback_reason:
                st.caption(f"即時 API 暫時無法連線，已自動切換快照：{fallback_reason}")

        st.divider()
        st.subheader("分析參數設定")

        shortage_pct_threshold = st.slider(
            "缺車警戒門檻（供給率低於）",
            min_value=5,
            max_value=30,
            value=10,
            step=1,
            format="%d%%",
            help="預設 10%（supply_ratio < 0.10 判定為 Shortage 嚴重缺車）",
        )
        shortage_threshold = shortage_pct_threshold / 100.0
        full_threshold = 0.90

        large_dock_threshold = st.slider(
            "大型站點門檻（車柱數 >=）",
            min_value=15,
            max_value=50,
            value=30,
            step=5,
            format="%d 格",
            help="用於步驟 3 大站 vs. 小站 Mann-Whitney U 統計假設檢定",
        )

        geohash_precision = st.select_slider(
            "Geohash 網格精度",
            options=[5, 6, 7],
            value=6,
            help="5 碼約 4.9km×4.9km｜6 碼約 1.2km×0.6km（預設）｜7 碼約 150m×150m",
        )

    # --- 建立 SQL Data Mart ---
    df_mart, df_district_kpi_all, (start_time, end_time), view_sql = build_data_mart(
        df_raw,
        shortage_threshold=shortage_threshold,
        full_threshold=full_threshold,
    )

    all_districts = sorted(df_mart["district"].dropna().unique().tolist())

    with st.sidebar:
        selected_districts = st.multiselect(
            "篩選行政區（影響總覽、地圖與統計檢定）",
            options=all_districts,
            default=all_districts,
        )

        st.divider()
        st.markdown("**專案技術架構**")
        st.caption(
            "• **資料擷取**：Requests + TTL Cache + Snapshot Fallback\n"
            "• **商業指標**：SQLAlchemy + SQLite SQL View\n"
            "• **空間分析**：PyGeohash + Folium\n"
            "• **統計檢定**：SciPy Mann-Whitney U\n"
            "• **機器學習**：LightGBM 迴歸模型\n"
            "• **互動視覺化**：Plotly + Streamlit"
        )

    if not selected_districts:
        st.warning("請在左側邊欄至少選擇一個行政區以顯示分析結果。")
        st.stop()

    df_filtered = df_mart[df_mart["district"].isin(selected_districts)].copy()
    df_district_kpi = df_district_kpi_all[
        df_district_kpi_all["district"].isin(selected_districts)
    ].copy()

    # --- 資料時間戳資訊列 ---
    st.info(
        f"🕒 **資料更新時間區間**：`{start_time}` ～ `{end_time}` ｜ "
        f"篩選範圍：**{len(selected_districts)} / {len(all_districts)} 個行政區**（共 **{len(df_filtered):,}** 座營運中站點）"
    )

    # --- 頂部 KPI 卡片 ---
    total_stations = len(df_filtered)
    shortage_stations = int((df_filtered["status_tag"] == "Shortage").sum())
    full_stations = int((df_filtered["status_tag"] == "Full").sum())
    shortage_rate = (shortage_stations / total_stations * 100.0) if total_stations else 0.0
    full_rate = (full_stations / total_stations * 100.0) if total_stations else 0.0
    avg_supply_ratio = float(df_filtered["supply_ratio"].mean()) if total_stations else 0.0
    total_avail_bikes = int(df_filtered["avail_bikes"].sum())
    total_docks = int(df_filtered["total_docks"].sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("營運中站點數", f"{total_stations:,} 站")
    k2.metric(
        f"嚴重缺車站（<{shortage_pct_threshold}%）",
        f"{shortage_stations:,} 站",
        delta=f"{shortage_rate:.1f}% 缺車率",
        delta_color="inverse",
    )
    k3.metric(
        "接近滿位站（>90%）",
        f"{full_stations:,} 站",
        delta=f"{full_rate:.1f}% 滿位率",
        delta_color="off",
    )
    k4.metric("平均車輛供給率", f"{avg_supply_ratio:.1%}")
    k5.metric("可借車輛 / 總車柱", f"{total_avail_bikes:,} / {total_docks:,}")

    st.write("")

    # --- 四大核心分析分頁 ---
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 各行政區缺車分析（SQL Data Mart）",
            "🗺️ Geohash 缺車熱力地圖",
            "📈 大站 vs. 小站統計檢定",
            "🤖 LightGBM 預測評估與單站模擬",
        ]
    )

    # ==========================================================================
    # Tab 1：各行政區缺車率排行 & 站點明細
    # ==========================================================================
    with tab1:
        st.subheader(f"台北市各行政區嚴重缺車站點比例（供給率 < {shortage_pct_threshold}%）")

        plot_dist = df_district_kpi.sort_values(
            ["shortage_pct", "shortage_stations"], ascending=[True, True]
        ).reset_index(drop=True)

        top_n_highlight = min(3, len(plot_dist))
        colors = [
            "#d62728" if i >= len(plot_dist) - top_n_highlight else "#6c757d"
            for i in range(len(plot_dist))
        ]

        fig_dist = go.Figure(
            go.Bar(
                x=plot_dist["shortage_pct"],
                y=plot_dist["district"],
                orientation="h",
                marker_color=colors,
                text=[f"{v:.1f}%" for v in plot_dist["shortage_pct"]],
                textposition="outside",
                customdata=np.stack(
                    [
                        plot_dist["shortage_stations"],
                        plot_dist["total_stations"],
                        plot_dist["avg_supply_pct"],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "缺車率：%{x:.1f}%<br>"
                    "缺車站數：%{customdata[0]:.0f} / %{customdata[1]:.0f} 站<br>"
                    "平均供給率：%{customdata[2]:.1f}%<extra></extra>"
                ),
            )
        )
        max_pct = float(plot_dist["shortage_pct"].max()) if not plot_dist.empty else 10.0
        fig_dist.update_layout(
            xaxis_title="缺車站點比例 (%)",
            yaxis_title="行政區",
            xaxis=dict(range=[0, max(max_pct * 1.18, 10)]),
            height=max(380, len(plot_dist) * 34 + 90),
            margin=dict(l=20, r=40, t=20, b=40),
        )

        col_chart, col_table = st.columns([3, 2])
        with col_chart:
            st.plotly_chart(fig_dist, width="stretch")
            st.caption("註：紅色標示缺車率最高的 Top 3 行政區，滑鼠懸停可查看詳細站數與平均供給率。")

        with col_table:
            st.markdown("**各行政區 KPI 彙總表**")
            display_kpi = df_district_kpi.rename(
                columns={
                    "district": "行政區",
                    "total_stations": "總站數",
                    "shortage_stations": "缺車站數",
                    "full_stations": "滿位站數",
                    "shortage_pct": "缺車率(%)",
                    "avg_supply_pct": "平均供給率(%)",
                }
            )
            st.dataframe(display_kpi, width="stretch", hide_index=True, height=390)

        with st.expander("🔍 查看步驟 2 SQL Data Mart 查詢語法（SQLite / PostgreSQL 相容）"):
            st.code(view_sql + "\n\n-- 各行政區 KPI 聚合查詢\n" + SUMMARY_SQL, language="sql")

        st.divider()
        st.subheader("🔎 站點即時狀態明細查詢")
        f1, f2, f3 = st.columns([2, 2, 1])
        with f1:
            status_filter = st.multiselect(
                "狀態篩選",
                options=["Shortage", "Balanced", "Full"],
                default=["Shortage"],
                format_func=lambda s: STATUS_LABELS[s],
            )
        with f2:
            keyword = st.text_input("站名關鍵字搜尋（例：捷運、台大、信義）", value="")
        with f3:
            st.write("")
            st.write("")
            csv_bytes = df_filtered.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button(
                "⬇️ 匯出 CSV",
                data=csv_bytes,
                file_name="taipei_youbike_mart_status.csv",
                mime="text/csv",
                width="stretch",
            )

        station_view = df_filtered.copy()
        if status_filter:
            station_view = station_view[station_view["status_tag"].isin(status_filter)]
        if keyword.strip():
            station_view = station_view[
                station_view["station_name"].str.contains(keyword.strip(), case=False, na=False)
            ]

        station_view = station_view.sort_values(
            ["supply_ratio", "total_docks"], ascending=[True, False]
        )
        station_display = station_view[
            [
                "district",
                "station_name",
                "avail_bikes",
                "total_docks",
                "supply_ratio",
                "status_tag",
                "mday",
            ]
        ].copy()
        station_display["supply_ratio"] = (station_display["supply_ratio"] * 100).round(1)
        station_display["status_tag"] = station_display["status_tag"].map(STATUS_LABELS)
        station_display = station_display.rename(
            columns={
                "district": "行政區",
                "station_name": "站點名稱",
                "avail_bikes": "可借車數",
                "total_docks": "總車柱數",
                "supply_ratio": "供給率(%)",
                "status_tag": "狀態標籤",
                "mday": "更新時間",
            }
        )
        st.dataframe(station_display, width="stretch", hide_index=True, height=320)

    # ==========================================================================
    # Tab 2：Geohash 互動式缺車熱力地圖
    # ==========================================================================
    with tab2:
        st.subheader(f"台北市 Geohash（{geohash_precision} 碼）缺車熱力地圖")
        st.markdown(
            "模擬無樁共享運具（如 WeMo / GoShare）的調度視角，以固定空間網格取代行政區界線，精準鎖定跨區高缺車熱點。"
        )

        m_col1, m_col2 = st.columns([2, 3])
        with m_col1:
            show_only_shortage = st.toggle("僅顯示有缺車站點的 Geohash 網格", value=True)
        with m_col2:
            st.markdown(
                "色階圖例："
                "<span style='background:#b30000;color:white;padding:2px 8px;border-radius:4px;'>缺車 ≥ 10 站</span> "
                "<span style='background:#e34a33;color:white;padding:2px 8px;border-radius:4px;'>缺車 5–9 站</span> "
                "<span style='background:#fdbb84;color:#222;padding:2px 8px;border-radius:4px;'>缺車 1–4 站</span> "
                "<span style='background:#74c476;color:#222;padding:2px 8px;border-radius:4px;'>無缺車（顯示全部時）</span>",
                unsafe_allow_html=True,
            )

        gh_df = compute_geohash_hotspots(df_filtered, precision=geohash_precision)
        folium_map, rect_count = build_geohash_folium_map(
            gh_df, show_only_shortage=show_only_shortage
        )

        if rect_count == 0:
            st.info("目前篩選條件下沒有符合缺車條件的 Geohash 網格，可關閉「僅顯示有缺車網格」檢視全區分布。")
        else:
            st.iframe(folium_map.get_root().render(), height=540)
            st.caption(
                f"地圖共繪製 **{rect_count}** 個 Geohash 網格；點擊任一色塊可查看站點統計，右上角可切換「國土測繪中心 / OpenStreetMap」底圖。"
            )

        st.subheader("🔥 Top 10 缺車熱區（Geohash 網格排行）")
        top_gh = gh_df.head(10).copy()
        top_gh["avg_supply"] = (top_gh["avg_supply"] * 100).round(1)
        top_gh = top_gh.rename(
            columns={
                "geohash": "Geohash 網格",
                "district": "主要行政區",
                "station_count": "網格站點數",
                "shortage_count": "缺車站數",
                "shortage_pct": "網格缺車率(%)",
                "avg_supply": "平均供給率(%)",
            }
        )
        st.dataframe(top_gh, width="stretch", hide_index=True)

    # ==========================================================================
    # Tab 3：大站 vs. 小站統計假設檢定
    # ==========================================================================
    with tab3:
        st.subheader(
            f"站點規模與供給率差異檢定：大型站點（≥ {large_dock_threshold} 格）vs. 中小型站點（< {large_dock_threshold} 格）"
        )
        st.markdown(
            "使用無母數 **Mann-Whitney U 檢定（雙尾）**，檢驗大型站點與中小型站點的車輛供給率分布是否具備統計顯著差異，作為分層派車調度依據。"
        )

        large_series = df_filtered[df_filtered["total_docks"] >= large_dock_threshold][
            "supply_ratio"
        ].dropna()
        small_series = df_filtered[df_filtered["total_docks"] < large_dock_threshold][
            "supply_ratio"
        ].dropna()

        if len(large_series) < 2 or len(small_series) < 2:
            st.warning(
                "目前篩選條件下，大型或中小型站點樣本數不足（少於 2 站），請放寬行政區或調整車柱門檻後重新檢定。"
            )
        else:
            u_stat, p_value = stats.mannwhitneyu(
                large_series, small_series, alternative="two-sided"
            )

            s1, s2, s3, s4 = st.columns(4)
            s1.metric(
                f"大型站點（≥{large_dock_threshold}格）中位數",
                f"{large_series.median():.1%}",
                delta=f"共 {len(large_series):,} 站",
                delta_color="off",
            )
            s2.metric(
                f"中小型站點（<{large_dock_threshold}格）中位數",
                f"{small_series.median():.1%}",
                delta=f"共 {len(small_series):,} 站",
                delta_color="off",
            )
            s3.metric("Mann-Whitney U 統計量", f"{u_stat:,.0f}")
            s4.metric("p-value（雙尾檢定）", f"{p_value:.4e}")

            if p_value < 0.05:
                higher_group = (
                    "大型站點"
                    if large_series.median() >= small_series.median()
                    else "中小型站點"
                )
                lower_group = "中小型站點" if higher_group == "大型站點" else "大型站點"
                st.success(
                    f"✅ **統計結論（p < 0.05，具統計顯著差異）**：兩組站點的車輛供給率分布顯著不同，"
                    f"目前 **{lower_group}** 的中位數供給率較低，建議營運調度策略應依站點規模分層補車，而非採用單一閾值。"
                )
            else:
                st.info(
                    "ℹ️ **統計結論（p ≥ 0.05，未達統計顯著差異）**：在此時間點與篩選範圍下，大型與中小型站點的供給率分布無顯著差異，調度資源可優先依 Geohash 空間熱區配置。"
                )

            size_df = df_filtered[["station_name", "district", "total_docks", "supply_ratio"]].copy()
            size_df["supply_pct"] = (size_df["supply_ratio"] * 100).round(1)
            size_df["規模分組"] = np.where(
                size_df["total_docks"] >= large_dock_threshold,
                f"大型站點 (≥ {large_dock_threshold} 格)",
                f"中小型站點 (< {large_dock_threshold} 格)",
            )

            c_box, c_hist = st.columns(2)
            with c_box:
                fig_box = px.box(
                    size_df,
                    x="規模分組",
                    y="supply_pct",
                    color="規模分組",
                    points="outliers",
                    hover_data=["station_name", "district", "total_docks"],
                    color_discrete_map={
                        f"中小型站點 (< {large_dock_threshold} 格)": "#1f77b4",
                        f"大型站點 (≥ {large_dock_threshold} 格)": "#ff7f0e",
                    },
                    title="不同規模站點之車輛供給率箱型圖",
                )
                fig_box.add_hline(
                    y=shortage_pct_threshold,
                    line_dash="dash",
                    line_color="#d62728",
                    annotation_text=f"缺車警戒線 ({shortage_pct_threshold}%)",
                    annotation_position="top right",
                )
                fig_box.update_layout(
                    yaxis_title="車輛供給率 (%)",
                    xaxis_title="",
                    showlegend=False,
                    height=430,
                )
                st.plotly_chart(fig_box, width="stretch")

            with c_hist:
                fig_hist = px.histogram(
                    size_df,
                    x="supply_pct",
                    color="規模分組",
                    barmode="overlay",
                    histnorm="percent",
                    nbins=20,
                    opacity=0.6,
                    color_discrete_map={
                        f"中小型站點 (< {large_dock_threshold} 格)": "#1f77b4",
                        f"大型站點 (≥ {large_dock_threshold} 格)": "#ff7f0e",
                    },
                    title="供給率百分比分布對照（相對比例）",
                )
                fig_hist.add_vline(
                    x=shortage_pct_threshold,
                    line_dash="dash",
                    line_color="#d62728",
                )
                fig_hist.update_layout(
                    xaxis_title="車輛供給率 (%)",
                    yaxis_title="佔該組站點比例 (%)",
                    legend_title="",
                    height=430,
                )
                st.plotly_chart(fig_hist, width="stretch")

    # ==========================================================================
    # Tab 4：LightGBM 供給率預測模型評估與單站模擬器
    # ==========================================================================
    with tab4:
        st.subheader("🤖 LightGBM 站點車輛供給率預測模型（Baseline 評估）")
        st.caption(
            "模型以全台北市營運中站點進行 80% 訓練 / 20% 測試隨機切分，輸入特徵包含經緯度、總車柱數與行政區（Categorical Feature）。"
        )

        with st.spinner("正在訓練與評估 LightGBM 模型..."):
            ml_result = train_lightgbm_model(df_mart)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "測試集 MAE（平均絕對誤差）",
            f"{ml_result['mae']:.3f}",
            delta=f"平均偏差約 {ml_result['mae'] * 100:.1f} 個百分點",
            delta_color="off",
        )
        m2.metric("測試集 RMSE", f"{ml_result['rmse']:.3f}")
        m3.metric("測試集 R²", f"{ml_result['r2']:.3f}")
        m4.metric(
            "訓練 / 測試站點數",
            f"{ml_result['train_count']:,} / {ml_result['test_count']:,}",
        )

        c_imp, c_scatter = st.columns(2)
        with c_imp:
            imp_metric = st.radio(
                "特徵重要性指標",
                options=["split_importance", "gain_importance"],
                format_func=lambda x: (
                    "分裂次數 (Split)" if x == "split_importance" else "增益總和 (Gain)"
                ),
                horizontal=True,
            )
            imp_df = ml_result["importance_df"].sort_values(imp_metric, ascending=True)
            fig_imp = go.Figure(
                go.Bar(
                    x=imp_df[imp_metric],
                    y=imp_df["label"],
                    orientation="h",
                    marker_color="#1f77b4",
                    text=[
                        f"{v:,.0f}" if imp_metric == "split_importance" else f"{v:.2f}"
                        for v in imp_df[imp_metric]
                    ],
                    textposition="outside",
                )
            )
            fig_imp.update_layout(
                title="LightGBM 特徵重要性排名",
                xaxis_title="特徵重要性數值",
                yaxis_title="",
                height=400,
                margin=dict(l=20, r=40, t=50, b=40),
            )
            st.plotly_chart(fig_imp, width="stretch")

        with c_scatter:
            eval_df = ml_result["test_eval_df"]
            fig_scatter = px.scatter(
                eval_df,
                x="actual_pct",
                y="pred_pct",
                color="district",
                opacity=0.65,
                hover_data={
                    "station_name": True,
                    "district": True,
                    "total_docks": True,
                    "actual_pct": ":.1f",
                    "pred_pct": ":.1f",
                    "abs_err_pct": ":.1f",
                },
                labels={
                    "actual_pct": "實際供給率 (%)",
                    "pred_pct": "模型預測供給率 (%)",
                    "district": "行政區",
                    "station_name": "站點名稱",
                    "total_docks": "總車柱數",
                    "abs_err_pct": "絕對誤差(百分點)",
                },
                title=f"預測值 vs. 實際值散佈圖（MAE = {ml_result['mae']:.3f}）",
            )
            fig_scatter.add_trace(
                go.Scatter(
                    x=[0, 100],
                    y=[0, 100],
                    mode="lines",
                    name="完美預測線 (y = x)",
                    line=dict(color="#d62728", dash="dash", width=2),
                )
            )
            fig_scatter.update_layout(
                xaxis=dict(range=[0, 105]),
                yaxis=dict(range=[0, 105]),
                height=435,
                legend=dict(orientation="h", yanchor="top", y=-0.22),
            )
            st.plotly_chart(fig_scatter, width="stretch")

        st.divider()
        st.subheader("🧪 單站車輛供給率即時模擬器（What-If Analysis）")
        st.markdown(
            "調整新設或現有站點的**行政區、車柱規模與經緯度**，即時以訓練好的 LightGBM 模型試算預期供給率與缺車風險。"
        )

        district_centroids = (
            df_mart.groupby("district")[["latitude", "longitude", "total_docks"]]
            .median()
            .to_dict(orient="index")
        )

        sim_col1, sim_col2 = st.columns([3, 2])
        with sim_col1:
            sim_district = st.selectbox(
                "選擇行政區",
                options=ml_result["district_categories"],
                index=0,
            )
            centroid = district_centroids.get(
                sim_district, {"latitude": 25.0330, "longitude": 121.5654, "total_docks": 20}
            )

            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                sim_docks = st.number_input(
                    "總車柱數 (total_docks)",
                    min_value=5,
                    max_value=120,
                    value=int(round(centroid["total_docks"])),
                    step=1,
                    key=f"sim_docks_{sim_district}",
                )
            with sc2:
                sim_lat = st.number_input(
                    "緯度 (latitude)",
                    min_value=24.9500,
                    max_value=25.2100,
                    value=float(round(centroid["latitude"], 5)),
                    step=0.001,
                    format="%.5f",
                    key=f"sim_lat_{sim_district}",
                )
            with sc3:
                sim_lon = st.number_input(
                    "經度 (longitude)",
                    min_value=121.4500,
                    max_value=121.6700,
                    value=float(round(centroid["longitude"], 5)),
                    step=0.001,
                    format="%.5f",
                    key=f"sim_lon_{sim_district}",
                )

        pred_ratio = predict_single_station(
            model_str=ml_result["model_str"],
            district_categories=ml_result["district_categories"],
            district=sim_district,
            total_docks=int(sim_docks),
            latitude=float(sim_lat),
            longitude=float(sim_lon),
        )
        pred_bikes = int(round(pred_ratio * sim_docks))

        if pred_ratio < shortage_threshold:
            risk_label = STATUS_LABELS["Shortage"]
            risk_note = "預測低於缺車警戒線，建議納入優先補車名單。"
        elif pred_ratio > full_threshold:
            risk_label = STATUS_LABELS["Full"]
            risk_note = "預測接近滿位，建議預留空柱或外調車輛。"
        else:
            risk_label = STATUS_LABELS["Balanced"]
            risk_note = "預測處於供需健康區間，維持常態巡檢即可。"

        with sim_col2:
            st.metric("預測車輛供給率", f"{pred_ratio:.1%}", delta=risk_label, delta_color="off")
            st.metric("推估可借車輛數", f"約 {pred_bikes} / {int(sim_docks)} 台")
            st.progress(min(max(pred_ratio, 0.0), 1.0))
            st.caption(risk_note)


if __name__ == "__main__":
    main()
