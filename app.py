import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import date, datetime, timedelta

# ==========================================
# 1. 页面基础配置 & 自定义类定义 (必须放在最前)
# ==========================================
st.set_page_config(
    page_title="玉米生产全过程监测与产量预测",
    page_icon="🌽",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ELM 模型类定义 (必须存在，供 joblib 反序列化)
class ImprovedELM:
    def __init__(self, hidden_units=50, activation='sigmoid', random_state=None, alpha=1.0):
        self.hidden_units = hidden_units
        self.activation = activation
        self.weights = None
        self.bias = None
        self.beta = None
        self.random_state = random_state
        self.alpha = alpha

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -250, 250)))

    def _relu(self, x):
        return np.maximum(0, x)

    def _tanh(self, x):
        return np.tanh(x)

    def _activate(self, x):
        if self.activation == 'sigmoid':
            return self._sigmoid(x)
        elif self.activation == 'relu':
            return self._relu(x)
        elif self.activation == 'tanh':
            return self._tanh(x)
        else:
            return self._sigmoid(x)

    def fit(self, X, y):
        pass  # 推理端不需要 fit 的实现

    def predict(self, X):
        H = self._activate(np.dot(X, self.weights) + self.bias)
        return np.dot(H, self.beta)


import os

# ==========================================
# 2. 全局路径配置 (修改为云端兼容的相对路径)
# ==========================================
# 获取当前 app.py 所在的目录作为根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- 数据集路径 ---
PATH_WEATHER = os.path.join(BASE_DIR, "data", "气象数据2018-2024.xlsx")
PATH_REMOTE = os.path.join(BASE_DIR, "data", "遥感数据2018-2023.xlsx")
PATH_PHENOLOGY = os.path.join(BASE_DIR, "data", "生育期数据2018-2024.xlsx")

# --- 模型包路径 ---
PATH_SWC_MODEL = os.path.join(BASE_DIR, "package", "multidepth_swc_models_xgb.joblib")
PATH_YIELD_MODEL = os.path.join(BASE_DIR, "package", "yield_rolling_ert_models.joblib")
PATH_CWC_MODEL = os.path.join(BASE_DIR, "package", "cwc_models_rf.joblib")
PATH_VIGOR_REMOTE_MODEL = os.path.join(BASE_DIR, "package", "bp_growth_model.joblib")
PATH_VIGOR_METEO_MODEL = os.path.join(BASE_DIR, "package", "growth_model_elm.joblib")


# ==========================================
# 3. 核心机理计算与特征提取函数
# ==========================================

def date_from_ymd(year, month, day):
    try:
        return date(int(year), int(month), int(day))
    except (ValueError, TypeError):
        return None


def build_stage_dates(row):
    year = int(row['year'])
    stages = {}
    stage_fields = {
        'sowing': ('sowing_month', 'sowing_day'),
        'three_leaves': ('three_leaves_month', 'three_leaves_day'),
        'seven_leaves': ('seven_leaves_month', 'seven_leaves_day'),
        'jointing': ('jointing_month', 'jointing_day'),
        'heading': ('heading_month', 'heading_day'),
        'flowering': ('flowering_month', 'flowering_day'),
        'silking': ('silking_month', 'silking_day'),
        'milking': ('milking_month', 'milking_day'),
        'maturity': ('maturity_month', 'maturity_day')
    }
    for stage, (month_field, day_field) in stage_fields.items():
        month = row.get(month_field)
        day = row.get(day_field)
        if pd.notna(month) and pd.notna(day):
            d = date_from_ymd(year, month, day)
            if d:
                stages[stage] = d
    return stages


def filter_by_date_range(df, start_date, end_date):
    if start_date is None or end_date is None:
        return pd.DataFrame()
    return df[(df['date'].dt.date >= start_date) & (df['date'].dt.date <= end_date)]


def get_remote_on_date(df_remote, target_date, variable):
    row = df_remote[df_remote['date'].dt.date == target_date]
    if row.empty or variable not in row.columns:
        return np.nan
    return row.iloc[0][variable]


def get_interval_mean(weather_df, start_date, end_date, var):
    if start_date is None or end_date is None or start_date > end_date:
        return np.nan
    sub = filter_by_date_range(weather_df, start_date, end_date)
    if sub.empty: return np.nan
    return float(sub[var].mean())


# --- 特征工程公式区 ---

# 1. 产量专用的 GDD (扣除 10℃ 基准)
def calc_gdd_10_35(sub_df):
    if sub_df.empty: return 0.0
    t_eff = sub_df['tavg'].clip(lower=10, upper=35)
    return float((t_eff - 10).sum())


# 2. 气象长势专用的 AAT (不扣除基准，直接求和 10-35 之间的日均温)
def calc_cumulative_aat(sub_df, T_base=10, T_upper=35):
    if sub_df.empty: return 0.0
    return float(sub_df['tavg'].clip(lower=T_base, upper=T_upper).sum())


# 3. 极端高温热害
def calc_hdd_gt35(sub_df):
    if sub_df.empty: return 0.0
    excess = sub_df['tmax'] - 35
    excess = excess.clip(lower=0)
    return float(excess.sum())


# 4. 累积光合有效 PAR / 日照 SD
def calc_cumulative_sum(sub_df, var_name):
    if sub_df.empty: return 0.0
    return float(sub_df[var_name].sum())


STAGE_CODE_MAP = {
    'S1': 'three_leaves', 'S2': 'seven_leaves', 'S3': 'jointing',
    'S4': 'heading', 'S5': 'milking', 'S6': 'maturity'
}
ORDERED_CODES = ['S1', 'S2', 'S3', 'S4', 'S5', 'S6']


def get_interval_for_feature(code, stages_dict, target_date):
    internal = STAGE_CODE_MAP[code]
    stage_date = stages_dict.get(internal, None)
    if stage_date is None: return None, None
    if code == 'S1':
        start_date = stages_dict.get('sowing')
    else:
        idx = ORDERED_CODES.index(code)
        start_date = stages_dict.get(STAGE_CODE_MAP[ORDERED_CODES[idx - 1]], None)
    if start_date is None: return None, None
    end_date = stage_date if target_date >= stage_date else target_date
    if start_date > end_date: return None, None
    return start_date, end_date


def get_model_stage_for_date(stages_dict, target_date):
    s1 = stages_dict.get('three_leaves')
    if s1 is None or target_date < s1: return None
    if target_date == s1: return 'S1'
    for prev_code, next_code in [('S1', 'S2'), ('S1-S2', 'S3'), ('S1-S3', 'S4'), ('S1-S4', 'S5'), ('S1-S5', 'S6')]:
        last_code = prev_code.split('-')[-1]
        limit_date = stages_dict.get(STAGE_CODE_MAP[ORDERED_CODES[ORDERED_CODES.index(last_code) + 1]])
        if limit_date is None or target_date <= limit_date:
            return f"S1-{ORDERED_CODES[ORDERED_CODES.index(last_code) + 1]}"
    return 'S1-S6'


# ==========================================
# 4. 数据与模型缓存加载
# ==========================================
def load_excel_or_csv(uploaded_file, default_path, rename_cols=None, sheet_name=None):
    if uploaded_file is not None:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file, sheet_name=sheet_name) if sheet_name else pd.read_excel(uploaded_file)
    else:
        if default_path.endswith('.csv'):
            df = pd.read_csv(default_path)
        else:
            df = pd.read_excel(default_path, sheet_name=sheet_name) if sheet_name else pd.read_excel(default_path)
    if rename_cols: df.rename(columns=rename_cols, inplace=True)
    if 'year' in df.columns and 'month' in df.columns and 'day' in df.columns and 'date' not in df.columns:
        df['date'] = pd.to_datetime(df[['year', 'month', 'day']])
    else:
        df.rename(columns={df.columns[0]: 'date'}, inplace=True)
        df['date'] = pd.to_datetime(df['date'])
    return df


@st.cache_resource
def load_models():
    def try_load(path):
        try:
            return joblib.load(path)
        except Exception as e:
            return None

    return {
        'swc': try_load(PATH_SWC_MODEL),
        'yield': try_load(PATH_YIELD_MODEL),
        'cwc': try_load(PATH_CWC_MODEL),
        'vigor_remote': try_load(PATH_VIGOR_REMOTE_MODEL),
        'vigor_meteo': try_load(PATH_VIGOR_METEO_MODEL)
    }


# ==========================================
# 5. UI 交互设计与数据流组装
# ==========================================
st.title("🌽 玉米生产全过程监测与产量预测")
st.markdown(
    "集成了 **夏玉米农田墒情监测**、**冠层含水量监测**、**综合长势监测**、**综合长势模拟** 与 **产量滚动预测**五个模块。")
st.divider()

with st.sidebar:
    st.header("📁 数据输入管理 ")
    up_weather = st.file_uploader("1. 逐日气象数据", type=["xlsx", "csv"])
    up_remote = st.file_uploader("2. 遥感数据", type=["xlsx", "csv"])
    up_pheno = st.file_uploader("3. 生育期数据", type=["xlsx", "csv"])
    st.divider()
    default_date = date(2020, 7, 15)
    target_date = st.date_input("🎯 选择运行目标日期", value=default_date,
                                min_value=date(2018, 1, 1), max_value=date(2024, 12, 31))

with st.spinner("系统正在实时重组多源数据链并提取五大模块动态特征..."):
    weather_rename = {
        '经度': 'lon', '纬度': 'lat', '年': 'year', '月': 'month', '日': 'day',
        '日平均气温': 'tavg', '日最低气温': 'tmin', '日最高气温': 'tmax',
        '日照时数': 'sun', '降水量': 'precip', '相对湿度': 'rh', '气压': 'pres', '光合有效辐射': 'par'
    }
    pheno_rename = {
        '播期': 'sowing_index', '年份': 'year', '播种月': 'sowing_month', '播种日': 'sowing_day',
        '出苗月': 'emergence_month', '出苗日': 'emergence_day', '三叶月': 'three_leaves_month',
        '三叶日': 'three_leaves_day',
        '七叶月': 'seven_leaves_month', '七叶日': 'seven_leaves_day', '拔节月': 'jointing_month',
        '拔节日': 'jointing_day',
        '抽穗月': 'heading_month', '抽穗日': 'heading_day', '开花月': 'flowering_month', '开花日': 'flowering_day',
        '吐丝月': 'silking_month', '吐丝日': 'silking_day', '乳熟月': 'milking_month', '乳熟日': 'milking_day',
        '成熟月': 'maturity_month', '成熟日': 'maturity_day'
    }
    df_weather = load_excel_or_csv(up_weather, PATH_WEATHER, weather_rename)
    df_remote = load_excel_or_csv(up_remote, PATH_REMOTE, sheet_name="第一播期")
    df_pheno = load_excel_or_csv(up_pheno, PATH_PHENOLOGY, pheno_rename)
    models = load_models()

    year_rows = df_pheno[df_pheno['year'] == target_date.year]
    sowing_date = None
    stages_dict = {}
    if not year_rows.empty:
        pheno_row = year_rows.iloc[0]
        stages_dict = build_stage_dates(pheno_row)
        sowing_date = stages_dict.get('sowing')

# ==========================================
# 面板 ROW 1: 实时环境与生理状态快照 (三列)
# ==========================================
st.markdown("### 🌍 模块一：夏玉米田间环境与生长过程监测 (日期：{})".format(target_date.strftime('%Y-%m-%d')))
c1, c2, c3 = st.columns(3)

# [1] 农田墒情 SWC (气象前5天)
with c1:
    st.info("💧 **农田墒情**")
    if models['swc'] is None:
        st.warning("未找到模型文件")
    else:
        try:
            start_w, end_w = target_date - timedelta(days=5), target_date - timedelta(days=1)
            sub_w = filter_by_date_range(df_weather, start_w, end_w)
            row_r = df_remote[df_remote['date'].dt.date == target_date]

            if sub_w.empty or row_r.empty:
                st.warning("底层数据缺失")
            else:
                X_swc = np.array([[sub_w['rh'].mean(), sub_w['pres'].mean(), sub_w['precip'].sum(), sub_w['sun'].mean(),
                                   row_r.iloc[0]['TVI'], row_r.iloc[0]['NDWI']]])

                cols_swc = st.columns(len(models['swc'].keys()))
                for idx, depth in enumerate(models['swc'].keys()):
                    with cols_swc[idx]:
                        pred_pct = models['swc'][depth]['model'].predict(X_swc)[0] * 100
                        st.metric(f"{depth}", f"{pred_pct:.1f}%")

                with st.expander("点击查看农田墒情监测输入特征"):
                    st.dataframe(pd.DataFrame(X_swc, columns=['RH_5d', 'AP_5d', 'PRE_5d', 'SD_5d', 'TVI', 'NDWI']))
        except Exception as e:
            st.error(f"异常: {e}")

# [2] 冠层含水 CWC (气象前7天)
with c2:
    st.info("🌿 **冠层含水量**")
    if models['cwc'] is None:
        st.warning("未找到模型文件")
    else:
        try:
            sub_cwc_w = filter_by_date_range(df_weather, target_date - timedelta(days=6), target_date)
            row_r = df_remote[df_remote['date'].dt.date == target_date]

            if sub_cwc_w.empty or row_r.empty:
                st.warning("底层数据缺失")
            else:
                cwc_remote_cols = ['NDWI', 'PRI', 'REP', 'RVI', 'SIPI']
                remote_vals = [row_r.iloc[0][col] if col in row_r.columns else np.nan for col in cwc_remote_cols]

                if sowing_date and target_date >= sowing_date:
                    ra = filter_by_date_range(df_weather, sowing_date, target_date)['precip'].sum()
                else:
                    ra = sub_cwc_w['precip'].sum()

                X_cwc = np.array(
                    [remote_vals + [sub_cwc_w['pres'].mean(), sub_cwc_w['tmax'].mean(), sub_cwc_w['rh'].mean(), ra]])
                if not np.isnan(X_cwc).any():
                    pred_cwc = models['cwc'].predict(X_cwc)[0]
                    st.metric("叶片含水量", f"{pred_cwc:.3f}")

                    with st.expander("点击查看冠层含水量监测输入特征"):
                        st.dataframe(pd.DataFrame(X_cwc,
                                                  columns=cwc_remote_cols + ['AP_ave(7d)', 'T_max(7d)', 'RH_ave(7d)',
                                                                             'RA(累积)']))
        except Exception as e:
            st.error(f"异常: {e}")

# [3] 遥感综合长势监测 (当日遥感反演)
with c3:
    st.info("🛰️ **综合长势（遥感）**")
    model_pkg = models['vigor_remote']
    if model_pkg is None:
        st.warning("未找到模型包")
    else:
        try:
            row_r = df_remote[df_remote['date'].dt.date == target_date]
            if row_r.empty:
                st.warning("遥感数据缺失")
            else:
                req_feats = model_pkg.get('features', ['DVI', 'NDVI', 'GNDVI', 'GCVI', 'MSRre', 'REP'])
                feats_dict = {f: row_r.iloc[0][f] if f in row_r.columns else np.nan for f in req_feats}

                if pd.isna(list(feats_dict.values())).any():
                    st.warning("关键光谱指数缺失")
                else:
                    X_new = pd.DataFrame([feats_dict])[req_feats]
                    X_scaled = model_pkg['scaler_X'].transform(X_new)
                    pred_scaled = model_pkg['model'].predict(X_scaled)
                    pred = model_pkg['scaler_y'].inverse_transform(pred_scaled.reshape(-1, 1)).flatten()[0]

                    st.metric("综合长势", f"{pred:.4f}")
                    with st.expander("点击查看综合长势监测输入特征"):
                        st.dataframe(X_new)
        except Exception as e:
            st.error(f"异常: {e}")

st.divider()

# ==========================================
# 面板 ROW 2: 未来演化与最终产量推演 (两列)
# ==========================================
st.markdown("### 📈 模块二：夏玉米综合长势与产量滚动预测")

if year_rows.empty or (sowing_date and target_date < sowing_date):
    st.info("🌱 当前选定日期尚未完成播种准备，累积演化引擎与产量估算引擎休眠中。")
else:
    c4, c5 = st.columns([1, 2])

    # [4] 气象综合长势预测 (播种以来的气象累积驱动)
    with c4:
        st.success("🌦️ **综合长势模拟(气象因子)**")
        model_pkg = models['vigor_meteo']
        if model_pkg is None:
            st.warning("未找到 ELM 模型包")
        else:
            try:
                req_feats = model_pkg['features']
                sub_w = filter_by_date_range(df_weather, sowing_date, target_date)

                feats_dict = {}
                for feat in req_feats:
                    if feat in ['累积光合有效', 'PAR']:
                        feats_dict[feat] = calc_cumulative_sum(sub_w, 'par')
                    elif feat in ['累积日照时数', 'SD']:
                        feats_dict[feat] = calc_cumulative_sum(sub_w, 'sun')
                    elif feat in ['10-35℃积温', 'AAT']:
                        feats_dict[feat] = calc_cumulative_aat(sub_w)
                    else:
                        feats_dict[feat] = np.nan

                X_new = pd.DataFrame([feats_dict])[req_feats]
                X_scaled = model_pkg['scaler_X'].transform(X_new)
                pred_scaled = model_pkg['model'].predict(X_scaled)
                pred = model_pkg['scaler_y'].inverse_transform(pred_scaled.reshape(-1, 1)).flatten()[0]

                st.metric("综合长势", f"{pred:.4f}")
                with st.expander("点击查看综合长势模拟输入特征"):
                    st.dataframe(X_new)
            except Exception as e:
                st.error(f"推演异常: {e}")

    # [5] 多阶段最终产量滚动收敛推演
    with c5:
        st.success("🎯 **产量滚动预测**")
        model_stage = get_model_stage_for_date(stages_dict, target_date)

        if model_stage is None or models['yield'] is None or model_stage not in models['yield']:
            st.info("未进入产量预测模型或模型包不支持当前阶段。")
        else:
            try:
                st.caption(f"📍 产量滚动预测模型所处生育期：**{model_stage}**")
                req_feats = models['yield'][model_stage]['required_features']
                weather_year = df_weather[df_weather['date'].dt.date.apply(lambda x: x.year == target_date.year)]
                remote_year = df_remote[df_remote['date'].dt.date.apply(lambda x: x.year == target_date.year)]

                feats_dict = {}
                for feat in req_feats:
                    if feat.endswith('_Tmin') or feat.endswith('_Tave') or feat.endswith('_Tmax'):
                        parts = feat.split('_')
                        code, var_type = parts[0], parts[1]
                        var = 'tmin' if var_type == 'Tmin' else ('tavg' if var_type == 'Tave' else 'tmax')
                        st_d, ed_d = get_interval_for_feature(code, stages_dict, target_date)
                        feats_dict[feat] = get_interval_mean(weather_year, st_d, ed_d, var)
                    elif feat == 'RA':
                        feats_dict[feat] = calc_cumulative_sum(
                            filter_by_date_range(weather_year, sowing_date, target_date), 'precip')
                    elif feat == 'SD':
                        feats_dict[feat] = calc_cumulative_sum(
                            filter_by_date_range(weather_year, sowing_date, target_date), 'sun')
                    elif feat == 'GDD':
                        feats_dict[feat] = calc_gdd_10_35(filter_by_date_range(weather_year, sowing_date, target_date))
                    elif feat == 'HDD':
                        feats_dict[feat] = calc_hdd_gt35(filter_by_date_range(weather_year, sowing_date, target_date))
                    else:
                        feats_dict[feat] = get_remote_on_date(remote_year, target_date, feat)

                df_input = pd.DataFrame([feats_dict])[req_feats]

                if df_input.isna().any().any():
                    st.warning("产量预测所需部分特征缺失，等待数据补全。")
                else:
                    pred_yield = models['yield'][model_stage]['model'].predict(df_input)[0]
                    col_y1, col_y2 = st.columns([1, 2])
                    with col_y1:
                        st.metric("最终产量预测结果", f"{pred_yield:.2f} kg/hm²")
                    with col_y2:
                        with st.expander("点击查看产量预测模型详细输入特征"):
                            st.dataframe(df_input, use_container_width=True)
            except Exception as e:
                st.error(f"预测异常: {e}")