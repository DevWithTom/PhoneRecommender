from __future__ import annotations
"""
Smartphone Recommender — ML v2 (Learning-to-Rank)

What’s new vs v1:
1) Supervised Regression (predict Satisfaction 1..10)  -> still used
2) Learning-to-Rank (pairwise) using a Bradley–Terry / RankNet-style approach:
   - Create training pairs: (purchased phone) > (negative phone)
   - Train a pairwise Logistic Regression on feature differences
   - Convert learned weights into a *utility score* for each candidate phone
3) Final ranking score = blend(regression_pred, ranking_utility)

Endpoints stay compatible with your HTML:
- GET  /phones
- POST /predict  -> returns {"top3":[{"device","score","pitch"}], ...}
- GET  /metrics  -> shows both regression + ranking metrics

Files expected in the same folder:
- AllPhones.xlsx
- PhoneRecommended.xlsx
"""

# =====================================================================
# SEMINAR MAP (מה קורה בפרויקט, לפי הסדר) — כדי שתוכל להסביר בכיתה
# =====================================================================
# 0) Data Ingestion: קוראים את AllPhones.xlsx + PhoneRecommended.xlsx (pandas.read_excel).
# 1) Data Cleaning/Normalization: מנקים טקסטים/מספרים כדי שהמערכת תהיה יציבה.
# 2) Feature Engineering (הופך שאלון+מפרט לוקטור מספרי):
#    • Match-scores (soft constraints): price_score / os_match / screen_match
#    • Multi-hot (שימושים מרובים): usage_* flags
#    • Delta features (שדרוג מול מכשיר נוכחי): delta_*
#    • Importance weights (1..10): w_camera/w_battery/w_perf/w_storage
# 3) Train/Test Split: מחלקים לדאטה אימון/בדיקה כדי למדוד הכל על נתונים שלא נראו.
# 4) Preprocessing Pipeline: SimpleImputer(median) + StandardScaler (לפני מודלים רגישים לסקייל).
# 5) Supervised Regression: מנבאים Satisfaction (1..10) בעזרת Ensemble:
#    • HistGradientBoostingRegressor (עצים+boosting לטבלאות)
#    • MLPRegressor (רשת נוירונים קטנה)
# 6) Learning-to-Rank (Pairwise): בונים זוגות (purchased > negative) ומאמנים LogisticRegression
#    על הפרשי פיצ'רים (x_pos - x_neg) → utility score לדירוג.
# 7) Blending: final_score משלב regression_pred + ranking_utility.
# 8) Business Rules: סינון תקציב (+150₪), Upgrade vs Match (מחזק deltas או התאמות).
# 9) Top-3: מיון לפי final_score והחזרת 3 ראשונים.
# 10) Explanations: טקסט 'מוכר בחנות' לכל הצעה (למה זה מתאים).
# 11) Evaluation: MAE/RMSE/R2 לרגרסיה, pairwise accuracy לרנקינג, Hit@3 להמלצות.
#
# הערה למרצה: Multi-hot / Deltas / Match-scores הם Feature Engineering (לא מודל מאומן),
# אבל הם 'נושאי ML' חשובים כי בלעדיהם המודלים לא מבינים את השאלון.
# =====================================================================

import re
import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ML
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_recall_fscore_support,
)


# ============================================================
# Text / parsing helpers
# ============================================================
# --- מה זה השלב הזה? --------------------------------------------------
# Data Cleaning / Normalization (לא מודל ML, אבל קריטי ליציבות):
# • normalize_text(): מאחד רווחים/תווים כדי ששמות דגמים יתאימו לחיפוש.
# • parse_int_from_text / parse_float_from_text: חילוץ מספרים מטקסטים (Excel לא עקבי).
# • stable_int(): 'זרע' דטרמיניסטי כדי לגוון טקסטים (pitch) בלי רנדומליות מוחלטת.
# • battery_adjusted(): כלל עסקי קטן — התאמת mAh לפי מותג (Apple/Samsung S) כדי לקרב
#   ל'חיי סוללה בפועל' ולא רק מספר גולמי.
# ----------------------------------------------------------------------

def normalize_text(x: Any) -> str:
    s = str(x).replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def stable_int(s: str) -> int:
    h = hashlib.md5(s.encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def parse_int_from_text(x: Any) -> float:
    s = normalize_text(x)
    m = re.search(r"(\d[\d,]*)", s)
    if not m:
        return np.nan
    return float(m.group(1).replace(",", ""))


def parse_float_from_text(x: Any) -> float:
    s = normalize_text(x)
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    if not m:
        return np.nan
    return float(m.group(1))


# ----------------------------------------------------------------------
# [Parsing / Data Cleaning] parse_storage_gb()
# מטרה: לחלץ נפח אחסון מתוך טקסט (למשל "256GB" או "1TB") ולהמיר ל-GB מספרי.
# למה זה חשוב: מודלי ML צריכים מספרים, ולא מחרוזות. בנוסף, אחסון משמש גם לחישובי "שדרוג" (delta).
# ----------------------------------------------------------------------

def parse_storage_gb(storage: Any) -> float:
    s = normalize_text(storage).upper()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(TB|GB)", s)
    if not m:
        return np.nan
    val = float(m.group(1))
    unit = m.group(2)
    return val * 1024.0 if unit == "TB" else val


# ----------------------------------------------------------------------
# [Parsing] parse_price_range()
# מטרה: להבין טווח מחיר מתוך טקסט/שדות ולחלץ (min, max) בצורה מספרית.
# למה זה חשוב: ציון התאמת מחיר (price_score) נשען על זה.
# ----------------------------------------------------------------------

def parse_price_range(pr: Any) -> Tuple[float, float]:
    """
    Examples:
      - 'Up to 1000'
      - '1000-1500'
      - '1500-2500'
      - '2500-3500'
      - '3500+'
    """
    s = normalize_text(pr).lower()

    if "up to" in s:
        mx = parse_int_from_text(s)
        return 0.0, float(mx) if np.isfinite(mx) else 0.0

    if "+" in s:
        mn = parse_int_from_text(s)
        mn = float(mn) if np.isfinite(mn) else 0.0
        return mn, mn + 2000.0  # loose cap for training convenience

    m = re.search(r"(\d+)\s*-\s*(\d+)", s)
    if m:
        return float(m.group(1)), float(m.group(2))

    # fallback
    x = parse_int_from_text(s)
    return 0.0, float(x) if np.isfinite(x) else 0.0


def screen_category_from_inches(inches: float) -> str:
    if np.isnan(inches):
        return "MEDIUM"
    if inches <= 6.2:
        return "COMPACT"
    if inches <= 6.6:
        return "MEDIUM"
    return "LARGE"


def map_os_from_brand(brand: str) -> str:
    b = normalize_text(brand).lower()
    return "iOS" if b == "apple" else "Android"


def allphones_device_label(row: pd.Series) -> str:
    brand = normalize_text(row.get("Company Name", ""))
    model = normalize_text(row.get("Model Name", ""))
    storage = normalize_text(row.get("Internal_Storage", ""))
    if storage and storage.lower() != "nan":
        return f"{brand} {model} {storage}"
    return f"{brand} {model}"


def camera_score(back_rating: float, front_rating: float) -> float:
    """Business rule: 70% back camera + 30% front camera."""
    if np.isnan(back_rating) and np.isnan(front_rating):
        return np.nan
    back = 0.0 if np.isnan(back_rating) else float(back_rating)
    front = 0.0 if np.isnan(front_rating) else float(front_rating)
    return 0.7 * back + 0.3 * front


def adjusted_battery_mAh(brand: str, model: str, battery_mAh: float) -> float:
    """Business rule: Apple +600; Samsung Galaxy S +200; else unchanged."""
    if np.isnan(battery_mAh):
        return np.nan

    b = normalize_text(brand).lower()
    m = normalize_text(model).upper()

    if b == "apple":
        return float(battery_mAh) + 600.0
    if b == "samsung" and ("GALAXY S" in m):
        return float(battery_mAh) + 200.0
    return float(battery_mAh)


def minmax_norm(x: pd.Series) -> pd.Series:
    xs = x.astype(float)
    mn = np.nanmin(xs)
    mx = np.nanmax(xs)
    if not np.isfinite(mn) or not np.isfinite(mx) or mx == mn:
        return pd.Series([0.5] * len(xs), index=x.index)
    return (xs - mn) / (mx - mn)


# ----------------------------------------------------------------------
# [Feature Engineering — Multi-hot Encoding] parse_usage_multihot()
# מטרה: להפוך שאלה שבה אפשר לבחור כמה תשובות (Multi-select) לדגלי 0/1.
# דוגמה: אם המשתמש בחר GAMING + PHOTOGRAPHY → usage_gaming_heavy=1, usage_photo=1.
# למה זה חשוב: זה מאפשר למודל להבין "שילובים" של צרכים (לא רק שימוש אחד).
# ----------------------------------------------------------------------

def parse_usage_multihot(text: Any) -> Dict[str, int]:
    """
    PhoneRecommended.Main_Usage examples:
      'Daily Use'
      'Daily Use / Office/Work'
      'Gaming/Heavy Apps / Photography / Office/Work'
    Convert to multi-hot.
    """
    s = normalize_text(text).lower()
    parts = [p.strip() for p in s.split("/")]

    buckets = {
        "usage_daily": 0,
        "usage_gaming_heavy": 0,
        "usage_office_work": 0,
        "usage_photo": 0,
    }

    for p in parts:
        if "daily" in p:
            buckets["usage_daily"] = 1
        if "gaming" in p or "heavy" in p:
            buckets["usage_gaming_heavy"] = 1
        if "office" in p or "work" in p:
            buckets["usage_office_work"] = 1
        if "photo" in p:
            buckets["usage_photo"] = 1

    return buckets


# ============================================================
# Matching scores (soft constraints) — numeric-only features
# ============================================================
# --- Match Scores (Soft Constraints) ----------------------------------
# כאן אנחנו מחשבים ציוני התאמה רציפים במקום תנאי כן/לא:
# • screen_pref_score(): LARGE/MEDIUM/COMPACT → נותן 1.0 / 0.7 / 0.4 לפי קרבה.
# • os_pref_score(): התאמת מערכת הפעלה (חזק, אבל לא חסימה מוחלטת).
# • price_fit_score(): התאמת מחיר לטווח (כולל חריגה קטנה כפי שהגדרת).
# למה זה חשוב? כי במציאות יש פשרות: MEDIUM יכול להיות 'קרוב' ל-LARGE,
# וטלפון מעט מעל התקציב עדיין יכול להיות אופציה טובה.
# ----------------------------------------------------------------------

def screen_pref_score(device_cat: str, user_pref: str) -> float:
    """
    Strong preference but not hard-filter.
    user_pref in your dataset: 'Compact (up to 6.2")' / 'Medium (6.3-6.6")' / 'Large (6.7+")'
    HTML sends: COMPACT/MEDIUM/LARGE.
    We'll accept both.
    """
    u = normalize_text(user_pref).upper()
    if "COMPACT" in u:
        uc = "COMPACT"
    elif "LARGE" in u:
        uc = "LARGE"
    elif "MEDIUM" in u:
        uc = "MEDIUM"
    else:
        uc = "MEDIUM"

    dc = normalize_text(device_cat).upper()
    order = {"COMPACT": 0, "MEDIUM": 1, "LARGE": 2}
    diff = abs(order.get(dc, 1) - order.get(uc, 1))
    if diff == 0:
        return 1.0
    if diff == 1:
        return 0.7
    return 0.4


# ----------------------------------------------------------------------
# [Feature Engineering — Match Score] os_pref_score()
# מטרה: לתת ציון התאמה (0..1) בין העדפת מערכת ההפעלה של המשתמש (iOS/Android/No preference)
# לבין מערכת ההפעלה של הטלפון המועמד.
# שים לב: בקוד זה "חזק" אבל לא חסימה מוחלטת (כדי שתמיד יהיו המלצות גם אם אין התאמה מושלמת).
# ----------------------------------------------------------------------

def os_pref_score(device_os: str, user_os: str) -> float:
    u = normalize_text(user_os)
    if u.lower() == "no preference":
        return 1.0
    return 1.0 if normalize_text(device_os) == u else 0.4


# ----------------------------------------------------------------------
# [Feature Engineering — Match Score] price_score()
# מטרה: לתת ציון התאמה למחיר לפי טווח תקציב, כולל גמישות (למשל חריגה קטנה מעל המקסימום).
# למה זה חשוב: מחיר הוא constraint מרכזי בפרויקט, והוא אחד הדברים שהכי משפיעים על הבחירה.
# ----------------------------------------------------------------------

def price_score(price: float, min_budget: float, max_budget: float) -> float:
    """Budget emphasized; allow +150 above max."""
    if np.isnan(price):
        return 0.0

    min_b = float(min_budget)
    max_b = float(max_budget)
    p = float(price)

    if max_b < min_b:
        min_b, max_b = max_b, min_b

    if max_b == min_b:
        return 1.0 if p <= max_b + 150 else 0.0

    mid = (min_b + max_b) / 2.0

    if p <= max_b:
        s = 1.0 - (abs(p - mid) / (max_b - min_b))
        return float(max(0.0, min(1.0, s)))

    over = p - max_b
    s = 0.5 * (1.0 - (over / 150.0))
    return float(max(0.0, min(1.0, s)))


# ============================================================
# Build phone-spec table (ALLPHONES)
# ============================================================
# --- Data Ingestion + Feature Prep for ALLPHONES ----------------------
# המטרה: להפוך את קטלוג הטלפונים (ALLPHONES) לטבלה מספרית יציבה,
# עם עמודות שהמודלים יכולים להשתמש בהן (מחיר/ביצועים/מצלמה/סוללה/אחסון וכו').
# דוגמאות למה שקורה כאן:
# • נירמול DeviceLabel (כדי לעבוד עם autocomplete וחיפוש).
# • חישוב קטגוריית מסך (COMPACT/MEDIUM/LARGE).
# • יצירת 'איכות' מסכמת (quality) / דירוגים נורמליים.
# • דגלים ל-brand (cand_is_apple/samsung/xiaomi/google...) לתפיסת דפוסים ברורים.
# ----------------------------------------------------------------------

# ============================================================================
# [0→1] הכנת ALLPHONES (קטלוג) לפיצ'רים של ML
# build_allphones_features()
# מה הפונקציה עושה:
# 1) מנקה/ממירה עמודות (מספרים, נפחים, מסכים וכו') כדי שיהיו יציבים.
# 2) מחשבת פיצ'רים נגזרים (Derived Features) כמו:
#    - CameraScoreRaw: ציון מצלמה משוקלל (למשל דגש חזק יותר לאחורית).
#    - AdjBattery_mAh: "סוללה מותאמת" לפי היגיון שהגדרת (iPhone +600, Samsung S +200).
#    - PhoneQualityProxy: ציון איכות כללי משוער (פרוקסי) כדי לעזור בדלתאות/שדרוג.
# למה זה חשוב:
# זה מכין את הקטלוג כך שכל מכשיר יהיה "וקטור מספרים" שניתן להשוות וללמוד ממנו.
# ============================================================================

def build_allphones_features(allphones_raw: pd.DataFrame) -> pd.DataFrame:
    df = allphones_raw.copy()

    df["DeviceLabel"] = df.apply(allphones_device_label, axis=1).map(normalize_text)
    df["DeviceOS"] = df["Company Name"].apply(map_os_from_brand)
    df["Price_ILS"] = pd.to_numeric(df["Price (Shekel)"], errors="coerce")

    df["ScreenInches"] = df["Screen Size"].apply(parse_float_from_text)
    df["ScreenCat"] = df["ScreenInches"].apply(screen_category_from_inches)

    df["Battery_mAh"] = df["Battery Capacity"].apply(parse_int_from_text)
    df["AdjBattery_mAh"] = df.apply(
        lambda r: adjusted_battery_mAh(r.get("Company Name", ""), r.get("Model Name", ""), r.get("Battery_mAh")),
        axis=1,
    )

    df["Storage_GB"] = df["Internal_Storage"].apply(parse_storage_gb)
    df["RAM_GB"] = pd.to_numeric(df["RAM"], errors="coerce")

    df["FrontCamRating"] = pd.to_numeric(df["Front Camera"], errors="coerce")
    df["BackCamRating"] = pd.to_numeric(df["Back Main Camera"], errors="coerce")
    df["CameraScoreRaw"] = df.apply(
        lambda r: camera_score(r.get("BackCamRating"), r.get("FrontCamRating")),
        axis=1,
    )

    df["PerformanceRaw"] = pd.to_numeric(df["Performance_rating"], errors="coerce")
    df["Weight_g"] = pd.to_numeric(df["Mobile Weight"], errors="coerce")
    df["Year"] = pd.to_numeric(df["Launched Year"], errors="coerce")

    # Normalized features
    df["CameraNorm"] = minmax_norm(df["CameraScoreRaw"])
    df["BatteryNorm"] = minmax_norm(df["AdjBattery_mAh"])
    df["PerfNorm"] = minmax_norm(df["PerformanceRaw"])
    df["StorageNorm"] = minmax_norm(df["Storage_GB"])
    df["RamNorm"] = minmax_norm(df["RAM_GB"])

    # Simple overall proxy
    df["PhoneQualityProxy"] = (
        0.30 * df["CameraNorm"]
        + 0.25 * df["PerfNorm"]
        + 0.20 * df["BatteryNorm"]
        + 0.15 * df["StorageNorm"]
        + 0.10 * df["RamNorm"]
    )

    # Brand flags (numeric)
    b = df["Company Name"].map(lambda x: normalize_text(x).lower())
    df["is_apple"] = (b == "apple").astype(int)
    df["is_samsung"] = (b == "samsung").astype(int)
    df["is_xiaomi"] = (b == "xiaomi").astype(int)
    df["is_google"] = (b == "google").astype(int)

    return df


def find_phone_row(df: pd.DataFrame, device_label: str) -> Optional[pd.Series]:
    key = normalize_text(device_label)
    m = df["DeviceLabel"] == key
    if m.any():
        return df.loc[m].iloc[0]
    return None


# ============================================================
# Feature builder for ML (numeric-only, stable)
# ============================================================
# --- Feature Engineering (לב ה-ML) ------------------------------------
# FEATURES מגדיר את 'וקטור הקלט' לכל (משתמש, טלפון מועמד).
# למה numeric-only? כדי לאפשר גם Regression וגם Pairwise Learning-to-Rank על אותו ייצוג.
#
# build_abs_features(...): בונה וקטור תכונות עבור מועמד אחד:
# 1) Multi-hot לשימושים (usage_*).
# 2) Match-scores: price_score / os_match / screen_match.
# 3) Candidate specs: מחיר/שנה/ram/camera/battery/storage/quality/brand flags.
# 4) Delta features מול המכשיר הנוכחי (delta_*).
# 5) Importance weights (w_*) = spec * (importance/10) כדי לכייל לפי רצון המשתמש.
# ----------------------------------------------------------------------

FEATURES: List[str] = [
    # questionnaire (numericized)
    "budget_min",
    "budget_max",
    "cam_imp",
    "bat_imp",
    "perf_imp",
    "stor_imp",
    "usage_daily",
    "usage_gaming_heavy",
    "usage_office_work",
    "usage_photo",

    # match scores
    "price_score",
    "os_match",
    "screen_match",

    # candidate specs
    "cand_price",
    "cand_year",
    "cand_weight",
    "cand_ram",
    "cand_camera",
    "cand_battery",
    "cand_perf",
    "cand_storage",
    "cand_quality",
    "cand_is_apple",
    "cand_is_samsung",
    "cand_is_xiaomi",
    "cand_is_google",

    # deltas vs current
    "delta_camera",
    "delta_battery",
    "delta_perf",
    "delta_storage",
    "delta_quality",

    # weighted feature signals (importance * spec)
    "w_camera",
    "w_battery",
    "w_perf",
    "w_storage",
]


# ============================================================================
# [2] Feature Engineering המרכזי — בניית וקטור תכונות עבור (משתמש, מכשיר מועמד)
# build_abs_features()
# מה יוצא מפה:
# שורה מספרית אחת שמכילה:
# - Match Scores: price_score / os_match / screen_match
# - Multi-hot usage: דגלי שימוש (Gaming/Photo/Work...)
# - Deltas: ההפרשים בין המועמד למכשיר הנוכחי (delta_camera, delta_perf, ...)
# - Weighted signals: שילוב "כמה חשוב למשתמש" (1..10) × "כמה טוב במפרט"
# למה זה חשוב:
# זה לב הפרויקט: כאן אנחנו מתרגמים שאלון + מפרט לנתונים שמודלים יכולים להבין.
# ============================================================================

def build_abs_features(
    allphones: pd.DataFrame,
    *,
    budget_min: float,
    budget_max: float,
    os_pref: str,
    screen_pref: str,
    usage_text: str,
    cam_imp: float,
    bat_imp: float,
    perf_imp: float,
    stor_imp: float,
    current_device_label: str,
    candidate_label: str,
) -> Dict[str, float]:
    """
    Build one *absolute* feature vector for (user, candidate_phone).
    Numeric-only so we can easily use pairwise learning-to-rank.
    """
    pr_min = float(budget_min)
    pr_max = float(budget_max)
    if pr_max < pr_min:
        pr_min, pr_max = pr_max, pr_min

    usage = parse_usage_multihot(usage_text)

    cand = find_phone_row(allphones, candidate_label)
    if cand is None:
        # return NaNs; caller can drop
        return {k: np.nan for k in FEATURES}

    cur = find_phone_row(allphones, current_device_label)

    # match scores
    ps = price_score(float(cand.get("Price_ILS", np.nan)), pr_min, pr_max)
    os_m = os_pref_score(str(cand.get("DeviceOS", "")), os_pref)
    sc_m = screen_pref_score(str(cand.get("ScreenCat", "")), screen_pref)

    # candidate spec values (normalized where relevant)
    cand_cam = float(cand.get("CameraNorm", 0.5))
    cand_bat = float(cand.get("BatteryNorm", 0.5))
    cand_perf = float(cand.get("PerfNorm", 0.5))
    cand_stor = float(cand.get("StorageNorm", 0.5))
    cand_q = float(cand.get("PhoneQualityProxy", 0.5))

    # deltas
    if cur is not None:
        delta_cam = cand_cam - float(cur.get("CameraNorm", 0.5))
        delta_bat = cand_bat - float(cur.get("BatteryNorm", 0.5))
        delta_perf = cand_perf - float(cur.get("PerfNorm", 0.5))
        delta_stor = cand_stor - float(cur.get("StorageNorm", 0.5))
        delta_q = cand_q - float(cur.get("PhoneQualityProxy", 0.5))
    else:
        delta_cam = np.nan
        delta_bat = np.nan
        delta_perf = np.nan
        delta_stor = np.nan
        delta_q = np.nan

    ci, bi, pi, si = float(cam_imp), float(bat_imp), float(perf_imp), float(stor_imp)

    vec = {
        "budget_min": pr_min,
        "budget_max": pr_max,
        "cam_imp": ci,
        "bat_imp": bi,
        "perf_imp": pi,
        "stor_imp": si,
        "usage_daily": float(usage["usage_daily"]),
        "usage_gaming_heavy": float(usage["usage_gaming_heavy"]),
        "usage_office_work": float(usage["usage_office_work"]),
        "usage_photo": float(usage["usage_photo"]),

        "price_score": float(ps),
        "os_match": float(os_m),
        "screen_match": float(sc_m),

        "cand_price": float(cand.get("Price_ILS", np.nan)),
        "cand_year": float(cand.get("Year", np.nan)),
        "cand_weight": float(cand.get("Weight_g", np.nan)),
        "cand_ram": float(cand.get("RAM_GB", np.nan)),
        "cand_camera": cand_cam,
        "cand_battery": cand_bat,
        "cand_perf": cand_perf,
        "cand_storage": cand_stor,
        "cand_quality": cand_q,
        "cand_is_apple": float(cand.get("is_apple", 0)),
        "cand_is_samsung": float(cand.get("is_samsung", 0)),
        "cand_is_xiaomi": float(cand.get("is_xiaomi", 0)),
        "cand_is_google": float(cand.get("is_google", 0)),

        "delta_camera": float(delta_cam),
        "delta_battery": float(delta_bat),
        "delta_perf": float(delta_perf),
        "delta_storage": float(delta_stor),
        "delta_quality": float(delta_q),

        "w_camera": cand_cam * (ci / 10.0),
        "w_battery": cand_bat * (bi / 10.0),
        "w_perf": cand_perf * (pi / 10.0),
        "w_storage": cand_stor * (si / 10.0),
    }

    return vec


# ============================================================
# Build training set (regression + ranking pairs)
# ============================================================
# --- בניית דאטה לאימון (Supervised Learning) --------------------------
# build_regression_training(): הופך את PhoneRecommended לשורות אימון לרגרסיה.
# כל שורה = (תשובות משתמש, טלפון שנקנה) → יעד y = Satisfaction (1..10).
#
# Drop / cleaning: אם לא מוצאים את המכשיר שנקנה/נוכחי ב-ALLPHONES → לא מאמנים עליו
# (כדי לא להכניס רעש/שגיאות).
# ----------------------------------------------------------------------

# build_pairwise_ranking_data(): בונה זוגות לרנקינג:
# • Positive = הטלפון שנקנה (purchased).
# • Negatives = טלפונים חלופיים (negative sampling).
# • מאמנים על (x_pos - x_neg) → y=1 או y=0 (מי מנצח).
# ----------------------------------------------------------------------

# ============================================================================
# [5] בניית דאטה לאימון Regression (ניבוי שביעות רצון 1–10)
# build_regression_training()
# רעיון פשוט:
# לכל לקוח בעבר יש:
# - תשובות שאלון
# - המכשיר הנוכחי
# - המכשיר שהוא קנה בפועל
# - דירוג שביעות רצון (y)
# אנחנו מייצרים עבורו פיצ'רים מול המכשיר שקנה, ושומרים את y כיעד לאימון.
# למה זה ML:
# המודל לומד קשרים בין ההעדפות/מפרט לבין שביעות הרצון בפועל.
# ============================================================================

def build_regression_training(
    allphones: pd.DataFrame,
    phonerec: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    dropped = 0

    for _, r in phonerec.iterrows():
        purchased = normalize_text(r.get("Purchased_Device", ""))
        current = normalize_text(r.get("Current_Device", ""))

        y = r.get("Satisfaction_Rating", np.nan)
        if pd.isna(y):
            dropped += 1
            continue

        pr_min, pr_max = parse_price_range(r.get("Price_Range", ""))
        usage_text = normalize_text(r.get("Main_Usage", ""))

        vec = build_abs_features(
            allphones,
            budget_min=pr_min,
            budget_max=pr_max,
            os_pref=normalize_text(r.get("OS_Preference", "")),
            screen_pref=normalize_text(r.get("Screen_Size_Preference", "")),
            usage_text=usage_text,
            cam_imp=float(r.get("Camera_Importance", np.nan)),
            bat_imp=float(r.get("Battery_Importance", np.nan)),
            perf_imp=float(r.get("Performance_Importance", np.nan)),
            stor_imp=float(r.get("Storage_Importance", np.nan)),
            current_device_label=current,
            candidate_label=purchased,
        )

        if any(pd.isna(vec[k]) for k in ["cand_camera", "cand_perf", "cand_battery", "cand_storage"]):
            # tolerate NaNs; imputer will handle — but if everything NaN, skip
            pass

        vec["y"] = float(y)
        vec["Purchased_Device"] = purchased  # keep for offline ranking eval
        vec["Current_Device"] = current
        vec["OS_Preference_raw"] = normalize_text(r.get("OS_Preference", ""))

        rows.append(vec)

    df = pd.DataFrame(rows)
    df.attrs["dropped_rows"] = dropped
    return df


def sample_negatives(
    allphones: pd.DataFrame,
    *,
    purchased_label: str,
    budget_min: float,
    budget_max: float,
    n: int,
    seed: int,
) -> List[str]:
    rng = np.random.default_rng(seed)
    df = allphones.copy()
    df = df[df["DeviceLabel"] != purchased_label].copy()
    df = df[df["Price_ILS"].notna()].copy()

    # Keep negatives "reasonable": within budget_max+700 or above budget_min (loose)
    mn = float(min(budget_min, budget_max))
    mx = float(max(budget_min, budget_max))
    df = df[(df["Price_ILS"] >= max(0.0, mn - 500.0)) & (df["Price_ILS"] <= (mx + 700.0))].copy()
    if df.empty:
        df = allphones[allphones["DeviceLabel"] != purchased_label].copy()
        df = df[df["Price_ILS"].notna()].copy()

    labels = df["DeviceLabel"].tolist()
    if not labels:
        return []
    pick = rng.choice(labels, size=min(n, len(labels)), replace=False).tolist()
    return pick


# ============================================================================
# [6] Learning-to-Rank (Pairwise) — יצירת זוגות אימון לרנקינג
# build_pairwise_ranking_data()
# המטרה:
# ללמד מודל להשוות בין שני מכשירים עבור אותו משתמש: מי עדיף?
# איך:
# - Positive = המכשיר שהלקוח קנה בפועל
# - Negatives = מכשירים חלופיים (negative sampling)
# - בונים diff-vectors: (x_pos - x_neg) כדי לאמן מודל השוואה
# למה זה עוזר:
# רגרסיה נותנת "ציון", אבל רנקינג עוזר לסדר את הטופ-3 בצורה נכונה יותר.
# ============================================================================

def build_pairwise_ranking_data(
    allphones: pd.DataFrame,
    reg_df: pd.DataFrame,
    negatives_per_user: int = 25,
    seed: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Build pairwise dataset:
      diff = z(pos) - z(neg)  -> label 1
      diff = z(neg) - z(pos)  -> label 0

    We fit scaler on absolute X first (so weights map to a utility f(x)=w·z(x)).
    Returns:
      X_abs_all (absolute rows for fitting preprocess),
      X_pairs (pairwise diffs),
      y_pairs,
      w_pairs (sample weights)
    """
    rng = np.random.default_rng(seed)

    abs_rows = []
    pair_rows = []
    pair_y = []
    pair_w = []

    # Collect absolute rows (pos + neg) first
    for i, r in reg_df.iterrows():
        purchased = normalize_text(r["Purchased_Device"])
        current = normalize_text(r["Current_Device"])
        os_pref = normalize_text(r.get("OS_Preference_raw", ""))
        sat = float(r["y"])

        bmin = float(r["budget_min"])
        bmax = float(r["budget_max"])
        usage_text = ""  # already encoded into multi-hot inside reg_df, but we need it only when building new vectors
        # We'll rebuild usage from reg_df columns (stable)
        usage_flags = {
            "usage_daily": float(r.get("usage_daily", 0)),
            "usage_gaming_heavy": float(r.get("usage_gaming_heavy", 0)),
            "usage_office_work": float(r.get("usage_office_work", 0)),
            "usage_photo": float(r.get("usage_photo", 0)),
        }
        usage_text = " / ".join([k.replace("usage_", "").replace("_", " ").upper() for k,v in usage_flags.items() if v >= 0.5])

        # Positive absolute
        pos_vec = build_abs_features(
            allphones,
            budget_min=bmin,
            budget_max=bmax,
            os_pref=os_pref,
            screen_pref="MEDIUM",  # screen pref already in reg_df through screen_match; keep stable here
            usage_text=usage_text,
            cam_imp=float(r["cam_imp"]),
            bat_imp=float(r["bat_imp"]),
            perf_imp=float(r["perf_imp"]),
            stor_imp=float(r["stor_imp"]),
            current_device_label=current,
            candidate_label=purchased,
        )
        abs_rows.append(pos_vec)

        # Negatives
        neg_labels = sample_negatives(
            allphones,
            purchased_label=purchased,
            budget_min=bmin,
            budget_max=bmax,
            n=negatives_per_user,
            seed=int(seed + i * 101),
        )

        for nl in neg_labels:
            neg_vec = build_abs_features(
                allphones,
                budget_min=bmin,
                budget_max=bmax,
                os_pref=os_pref,
                screen_pref="MEDIUM",
                usage_text=usage_text,
                cam_imp=float(r["cam_imp"]),
                bat_imp=float(r["bat_imp"]),
                perf_imp=float(r["perf_imp"]),
                stor_imp=float(r["stor_imp"]),
                current_device_label=current,
                candidate_label=nl,
            )
            abs_rows.append(neg_vec)

            # We'll create pair rows later after scaling
            pair_rows.append((pos_vec, neg_vec))
            pair_y.append(1)
            pair_w.append(max(0.2, sat / 10.0))  # stronger weight if satisfaction high

            pair_rows.append((neg_vec, pos_vec))
            pair_y.append(0)
            pair_w.append(max(0.2, sat / 10.0))

    X_abs_all = pd.DataFrame(abs_rows)[FEATURES]

    # Fit numeric preprocessing on absolute rows
    pre = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    Z_abs_all = pre.fit_transform(X_abs_all)

    # Build a quick lookup to transform any single abs vec
    def z_of(vec: Dict[str, float]) -> np.ndarray:
        X1 = pd.DataFrame([vec])[FEATURES]
        return pre.transform(X1)[0]

    # Create pair diffs in Z-space
    X_pairs = []
    for pos_vec, neg_vec in pair_rows:
        zp = z_of(pos_vec)
        zn = z_of(neg_vec)
        X_pairs.append(zp - zn)

    X_pairs = np.asarray(X_pairs, dtype=float)
    y_pairs = np.asarray(pair_y, dtype=int)
    w_pairs = np.asarray(pair_w, dtype=float)

    return pre, X_pairs, y_pairs, w_pairs


# ============================================================
# Regression model (tabular)
# ============================================================
# --- Regression (ניבוי שביעות רצון 1..10) -----------------------------
# RegEnsemble = Ensemble של שני מודלים:
# 1) HistGradientBoostingRegressor: boosting trees לטבלאות (קשרים לא ליניאריים).
# 2) MLPRegressor: רשת נוירונים קטנה (fully-connected) ללמידת דפוסים אחרים.
#
# Preprocessing: SimpleImputer(median) + StandardScaler בתוך ה-pipeline כדי:
# • לטפל בחסרים בצורה יציבה,
# • ולהביא סקאלות שונות לאותו סדר גודל (חשוב במיוחד ל-MLP ול-LogReg).
#
# תוצר: pred_reg = צפי שביעות רצון למועמד.
# ----------------------------------------------------------------------

# ============================================================================
# [5] Regression Model — Ensemble (שילוב מודלים)
# class RegEnsemble
# מה יש בפנים:
# 1) Preprocessing pipeline:
#    - Imputer (median) להשלים חסרים
#    - StandardScaler כדי שכל פיצ'ר יהיה על סקאלה דומה
# 2) שני מודלים שונים:
#    - HistGradientBoostingRegressor (עצים+boosting) חזק לדאטה טבלאי
#    - MLPRegressor (רשת נוירונים קטנה) תופסת דפוסים בצורה אחרת
# 3) Ensemble: ממוצע התחזיות לקבלת יציבות
# למה זה טוב:
# שני מודלים שונים מפחיתים סיכון ש"מודל אחד" יטעה בצורה עקבית.
# ============================================================================

class RegEnsemble:
    """Average of Gradient Boosting + MLP (deep-ish) for satisfaction regression."""
    def __init__(self):
        self.pre = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        self.gbdt = HistGradientBoostingRegressor(
            max_depth=6, learning_rate=0.08, max_iter=350, random_state=42
        )
        self.mlp = MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            learning_rate_init=2e-3,
            max_iter=800,
            random_state=42,
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        Z = self.pre.fit_transform(X)
        self.gbdt.fit(Z, y)
        self.mlp.fit(Z, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Z = self.pre.transform(X)
        return (self.gbdt.predict(Z) + self.mlp.predict(Z)) / 2.0


# ----------------------------------------------------------------------
# [11] Evaluation — מדדי רגרסיה + F1 (לפי דרישת הקורס)
# eval_reg()
# מודדים:
# - MAE / RMSE / R² (מדדים טבעיים לרגרסיה, כי y הוא מספר 1..10)
# בנוסף, כדי לענות על דרישת F1:
# - מגדירים "מרוצה" אם y>=8 ואז מחשבים Precision/Recall/F1 על הסיווג הזה.
# ----------------------------------------------------------------------

def eval_reg(model: RegEnsemble, X_test: pd.DataFrame, y_test: np.ndarray) -> Dict[str, float]:
    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    rmse = math.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)

    # F1 demo: satisfied if >=8
    y_true = (y_test >= 8.0).astype(int)
    y_hat = (pred >= 8.0).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_hat, average="binary", zero_division=0)

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
        "F1_at_8": float(f1),
        "Precision_at_8": float(p),
        "Recall_at_8": float(r),
    }


# ============================================================
# Ranking model (pairwise Learning-to-Rank)
# ============================================================
# --- Learning-to-Rank (Pairwise) --------------------------------------
# PairwiseRanker מאמן LogisticRegression על הפרשי פיצ'רים:
# • קלט: (x_pos - x_neg)
# • פלט: הסתברות ש-pos עדיף על neg (Bradley–Terry / RankNet-style pairwise).
#
# אחרי האימון, משתמשים במשקולות כדי לחשב Utility לכל מועמד:
# utility(x) = w · z(x)  (כאשר z(x) הוא הוקטור אחרי preprocessing)
# ומדרגים לפי utility.
# ----------------------------------------------------------------------

# ============================================================================
# [6] Ranking Model — Pairwise Logistic Regression
# class PairwiseRanker
# מה המודל עושה:
# מאמן Logistic Regression על diff-vectors ומחזיר משקולות w.
# לאחר האימון:
# מחשבים לכל מכשיר "utility" = w · z(x) ומדרגים לפי utility.
# למה Logistic Regression:
# מהיר, יציב, וקל להסביר בכיתה (משקולות = "מה חשוב למודל" בדירוג).
# ============================================================================

class PairwiseRanker:
    """
    Pairwise logistic regression on feature differences.
    Utility for a candidate phone x is:
        u(x) = w · z(x)
    Then rank by u(x) (higher is better).
    """
    def __init__(self, pre: Pipeline):
        self.pre = pre
        self.clf = LogisticRegression(
            penalty="l2",
            C=2.0,
            solver="lbfgs",
            max_iter=3000,
            fit_intercept=False,
        )
        self.w: Optional[np.ndarray] = None

    def fit(self, X_pairs: np.ndarray, y_pairs: np.ndarray, sample_weight: np.ndarray):
        self.clf.fit(X_pairs, y_pairs, sample_weight=sample_weight)
        self.w = self.clf.coef_.reshape(-1)
        return self

    def utility(self, X_abs: pd.DataFrame) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("Ranker not fitted")
        Z = self.pre.transform(X_abs[FEATURES])
        return Z @ self.w


# ----------------------------------------------------------------------
# [11] Evaluation — מדדי רנקינג
# eval_rank_pairwise()
# מודדים Pairwise Accuracy: בכמה אחוז מההשוואות (A מול B) המודל צדק מי עדיף.
# ----------------------------------------------------------------------

def eval_rank_pairwise(ranker: PairwiseRanker, X_pairs_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    # predict win probability on pairs
    proba = ranker.clf.predict_proba(X_pairs_test)[:, 1]
    y_hat = (proba >= 0.5).astype(int)
    acc = accuracy_score(y_test, y_hat)
    return {"PairwiseAccuracy": float(acc)}


# ----------------------------------------------------------------------
# [11] Evaluation — Hit@K (המדד הכי מתאים לפרויקט המלצה)
# hit_at_k()
# בודק: האם המכשיר שהלקוח קנה בפועל נמצא בתוך הטופ-K שהמערכת החזירה.
# למה זה חשוב: כי מטרת הפרויקט היא Top-3, ולכן Hit@3 הוא מדד טבעי.
# ----------------------------------------------------------------------

def hit_at_k(
    allphones: pd.DataFrame,
    ranker: PairwiseRanker,
    reg_df_test: pd.DataFrame,
    k: int = 3,
    negatives: int = 60,
    seed: int = 42,
) -> float:
    """
    Offline ranking metric:
    For each test user:
      candidates = {purchased} + random negatives
      rank by ranker.utility
      Hit@K = 1 if purchased is in top-K
    """
    hits = 0
    total = 0
    for i, r in reg_df_test.reset_index(drop=True).iterrows():
        purchased = normalize_text(r["Purchased_Device"])
        current = normalize_text(r["Current_Device"])
        os_pref = normalize_text(r.get("OS_Preference_raw", ""))

        bmin = float(r["budget_min"])
        bmax = float(r["budget_max"])

        # usage reconstruction (rough)
        usage_text = " / ".join([name for name in [
            "DAILY USE" if float(r.get("usage_daily", 0)) >= 0.5 else "",
            "GAMING/HEAVY APPS" if float(r.get("usage_gaming_heavy", 0)) >= 0.5 else "",
            "OFFICE/WORK" if float(r.get("usage_office_work", 0)) >= 0.5 else "",
            "PHOTOGRAPHY" if float(r.get("usage_photo", 0)) >= 0.5 else "",
        ] if name])

        neg_labels = sample_negatives(
            allphones,
            purchased_label=purchased,
            budget_min=bmin,
            budget_max=bmax,
            n=negatives,
            seed=int(seed + i * 97),
        )
        cand_labels = [purchased] + neg_labels

        abs_rows = []
        for lab in cand_labels:
            abs_rows.append(build_abs_features(
                allphones,
                budget_min=bmin,
                budget_max=bmax,
                os_pref=os_pref,
                screen_pref="MEDIUM",
                usage_text=usage_text,
                cam_imp=float(r["cam_imp"]),
                bat_imp=float(r["bat_imp"]),
                perf_imp=float(r["perf_imp"]),
                stor_imp=float(r["stor_imp"]),
                current_device_label=current,
                candidate_label=lab,
            ))
        X_abs = pd.DataFrame(abs_rows)[FEATURES]
        u = ranker.utility(X_abs)
        topk_idx = np.argsort(-u)[:k]
        if 0 in topk_idx:  # purchased is index 0
            hits += 1
        total += 1

    return float(hits / total) if total else 0.0


# ============================================================
# Pitch text
# ============================================================
# --- Explainability (Pitch טקסטואלי בסגנון 'מוכר בחנות') --------------
# generate_pitch(...): מייצר הסבר קצר ואנושי לכל הצעה בטופ-3.
# העיקרון: להסביר 'למה זה מתאים' לפי הדברים שהשפיעו על הציון:
# • מצלמה/ביצועים/סוללה/אחסון בהתאם לחשיבות שהמשתמש בחר.
# • התאמות (OS/מסך/מחיר) + tradeoff הגיוני (למשל אותו דגם פחות אחסון כדי לחסוך כסף).
# הערה: זו Explainability ידידותית למשתמש (לא SHAP), אבל נותנת אמון ושקיפות.
# ----------------------------------------------------------------------


def _pick(choices: List[str], seed: int) -> str:
    return choices[seed % len(choices)]


def _fmt_ils(x: Optional[float]) -> str:
    if x is None:
        return "כמה מאות"
    try:
        x = float(x)
        if np.isnan(x) or np.isinf(x):
            return "כמה מאות"
        return f"{int(round(x)):,}₪".replace(",", ",")
    except Exception:
        return "כמה מאות"


_STORAGE_RE = re.compile(r"\b(\d+)\s*(gb|tb)\b", re.IGNORECASE)


def _canonical_model(label: str) -> str:
    """Normalize label to a 'model family' (remove storage tokens etc.)."""
    s = normalize_text(label)
    s = _STORAGE_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _storage_from_label_or_row(label: str, row: Optional[pd.Series]) -> Optional[int]:
    if row is not None:
        v = row.get("Storage_GB", None)
        try:
            if v is not None and np.isfinite(float(v)):
                return int(float(v))
        except Exception:
            pass
    m = _STORAGE_RE.search(normalize_text(label))
    if not m:
        return None
    n = int(m.group(1))
    unit = m.group(2).lower()
    return n * 1024 if unit == "tb" else n


# ============================================================================
# [10] Explanation / Pitch — "מוכר בחנות"
# pitch_for_device()
# המטרה:
# אחרי שהמודל מחזיר Top-3, אנחנו מוסיפים הסבר אנושי לכל מכשיר:
# - למה הוא מתאים לשאלון
# - מה נקודת החוזק שלו (מצלמה/ביצועים/מחיר)
# - ומה הטרייד-אוף (למשל אותו דגם עם פחות אחסון כדי לחסוך כסף)
# למה זה חשוב:
# זה מעלה אמון, וגורם לתוצאה להרגיש כמו עוזר אמיתי ולא כמו מספרים.
# ============================================================================

def pitch_for_device(
    device: str,
    pred_rating: float,
    ans: "Answers",
    rank: int,
    *,
    primary_device: Optional[str] = None,
    feat: Optional[Dict[str, Any]] = None,
) -> str:
    """Human-ish explanation, tailored per device (not copy/paste)."""
    seed = stable_int(device) + rank * 1009

    intent = normalize_text(getattr(ans, "upgrade_intent", "upgrade")).lower()
    want_upgrade = intent.startswith("up")

    # Rows (for price/storage info)
    dev_row = find_phone_row(allphones, device)
    cur_row = find_phone_row(allphones, normalize_text(ans.current_device)) if getattr(ans, "current_device", None) else None
    prim_row = find_phone_row(allphones, primary_device) if primary_device else None

    dev_price = float(dev_row["Price_ILS"]) if dev_row is not None and np.isfinite(dev_row.get("Price_ILS", np.nan)) else None
    prim_price = float(prim_row["Price_ILS"]) if prim_row is not None and np.isfinite(prim_row.get("Price_ILS", np.nan)) else None

    dev_storage = _storage_from_label_or_row(device, dev_row)
    prim_storage = _storage_from_label_or_row(primary_device or "", prim_row) if primary_device else None

    fam = _canonical_model(device)
    fam_primary = _canonical_model(primary_device) if primary_device else ""

    # What does the user care about most?
    imp = {
        "camera": float(ans.camera_importance),
        "battery": float(ans.battery_importance),
        "performance": float(ans.performance_importance),
        "storage": float(ans.storage_importance),
    }
    main_focus = max(imp, key=imp.get)

    usage = " / ".join(getattr(ans, "main_usage", []) or [])
    usage_l = usage.lower()

    # If usage strongly hints a focus, bias the wording a bit
    if "photography" in usage_l and imp["camera"] >= 5:
        main_focus = "camera"
    elif ("gaming" in usage_l or "heavy apps" in usage_l) and imp["performance"] >= 5:
        main_focus = "performance"

    # Deltas (from features, if provided)
    dq = float(feat.get("delta_quality", 0.0)) if feat else 0.0
    dc = float(feat.get("delta_camera", 0.0)) if feat else 0.0
    dp = float(feat.get("delta_perf", 0.0)) if feat else 0.0
    db = float(feat.get("delta_battery", 0.0)) if feat else 0.0
    ds = float(feat.get("delta_storage", 0.0)) if feat else 0.0

    # --- Intro line (rank-aware, but more context-aware) ---
    if rank == 1:
        intro = _pick(
            [
                "זה נראה הכי 'בול' על מה שסימנת — הייתי מתחיל ממנו.",
                "אם אתה רוצה המלצה אחת נקייה: זה המקום הראשון.",
                "מכל מה שיש בתקציב וההעדפות שלך — זה יוצא הכי חזק.",
            ],
            seed,
        )
    elif rank == 2:
        if primary_device and fam == fam_primary:
            if dev_storage and prim_storage and dev_storage < prim_storage:
                intro = (
                    f"זו אותה חוויה כמו המקום הראשון ({fam_primary}), פשוט עם פחות אחסון ({dev_storage}GB). "
                    f"אם אתה לא צריך המון מקום — זו דרך חכמה לחסוך ועדיין לקבל את אותו הדגם."
                )
            elif dev_storage and prim_storage and dev_storage > prim_storage:
                intro = (
                    f"זה עדיין {fam_primary}, אבל עם יותר אחסון ({dev_storage}GB). "
                    f"אם אתה מצלם הרבה/מוריד מלא דברים — זה יכול להיות שדרוג קטן שמרגישים ביום-יום."
                )
            else:
                intro = f"זה כמעט אותו דגם כמו המקום הראשון ({fam_primary}) — פשוט וריאציה קטנה להשוואה."
        else:
            intro = _pick(
                [
                    "כמקום שני, זו אופציה מצוינת אם אתה רוצה כיוון קצת שונה.",
                    "אם הראשון לא יושב לך בול — זה אופציה חזקה מאוד.",
                    "הוא קרוב מאוד למקום הראשון, פשוט עם דגש אחר.",
                ],
                seed,
            )
    else:
        if primary_device and fam == fam_primary:
            intro = f"גם כאן מדובר ב-{fam_primary} — עוד וריאציה, למקרה שאתה רוצה להשוות גרסאות."
        else:
            intro = _pick(
                [
                    "המקום השלישי הוא יותר 'למי שאוהב' את הסגנון הזה.",
                    "זה לא מספר 1, אבל יש לו יתרונות שיכולים לדבר אליך.",
                    "זו בחירה טובה אם אתה רוצה משהו קצת אחר, בלי לצאת מהקו של ההעדפות שלך.",
                ],
                seed,
            )

    # --- Middle: what makes it fit you (focus-based) ---
    focus_line_map = {
        "camera": _pick(
            [
                "הוא חזק בצילום, וזה מסתדר טוב עם מה שסימנת לגבי מצלמה.",
                "אם צילום חשוב לך — זה דגם שמביא תוצאה 'נקייה' מאוד יחסית לתקציב.",
                "בקטע של מצלמות זה מרגיש כמו קפיצה למעלה (בעיקר האחורית).",
            ],
            seed + 3,
        ),
        "battery": _pick(
            [
                "הוא נוטה להחזיק יפה ביום-יום, במיוחד אם חשוב לך סוללה.",
                "לשימוש רצוף בלי לחשוב על מטען — זו בחירה רגועה.",
                "אם אתה הרבה בחוץ/עבודה — הסוללה פה לרוב תרגיש יציבה.",
            ],
            seed + 5,
        ),
        "performance": _pick(
            [
                "הביצועים פה חזקים, וזה מתאים אם אתה על גיימינג/אפליקציות כבדות.",
                "אם אתה רוצה שהכול ירוץ חלק — זה דגם שמחזיק עומס בלי להתאמץ.",
                "זה מרגיש זריז ו'חד', במיוחד בתרחישים כבדים.",
            ],
            seed + 7,
        ),
        "storage": _pick(
            [
                "האחסון פה נותן מרווח נשימה — פחות דאגה לתמונות/וידאו/אפליקציות.",
                "אם אתה מצטבר עם הרבה תוכן, האחסון כאן עושה סדר בראש.",
                "זה פתרון טוב אם אתה לא רוצה כל חודש למחוק דברים.",
            ],
            seed + 11,
        ),
    }
    focus_line = focus_line_map.get(main_focus, "הוא יושב יפה על ההעדפות שסימנת.")

    # Small intent hint (keep it human)
    delta_hint = ""
    if want_upgrade and cur_row is not None:
        if dq >= 0.06 or dp >= 0.06 or dc >= 0.06:
            delta_hint = "וגם יש פה שדרוג מורגש לעומת המכשיר הנוכחי שלך."
        elif dq <= 0.0 and rank == 1:
            delta_hint = "רק שים לב: בתקציב הזה השדרוג מול הנוכחי יכול להיות עדין — אבל ההתאמה להעדפות עדיין טובה."

    tradeoff = ""
    if primary_device and prim_price is not None and dev_price is not None and fam == fam_primary:
        diff = dev_price - prim_price
        if diff <= -150:
            tradeoff = f"וגם מבחינת מחיר — זו בדרך כלל אופציה זולה יותר בכ-{_fmt_ils(abs(diff))}."
        elif diff >= 150:
            tradeoff = f"וזה לרוב קצת יותר יקר מהמקום הראשון (בערך {_fmt_ils(diff)}), בגלל הווריאציה."

    score_line = f"צפי שביעות רצון משוער: ~{float(pred_rating):.1f}/10."
    close = _pick(
        [
            "בשורה התחתונה — זו בחירה שקל להיות שלם איתה.",
            "אם הייתי מוכר בחנות — זה דגם שאני רגוע להמליץ עליו.",
            "בסוף זה שילוב טוב של התאמה ותמורה למה שחיפשת.",
        ],
        seed + 13,
    )

    parts = [intro, focus_line + (" " + delta_hint if delta_hint else "")]
    if tradeoff:
        parts.append(tradeoff)
    parts.append(score_line)
    parts.append(close)
    return " ".join([p for p in parts if p])
# ============================================================
# FastAPI app
# ============================================================
# --- Serving (FastAPI) ------------------------------------------------
# כאן הופכים את המודל לשירות אינטרנט שה-HTML קורא לו:
# • /phones  → autocomplete לשדה 'מכשיר נוכחי' (מחפש ב-ALLPHONES)
# • /predict → מחזיר Top-3 + pitch (המלצות + הסבר)
# • /metrics → מציג מדדי אימון/בדיקה (Regression + Ranking + Hit@3)
# ----------------------------------------------------------------------

app = FastAPI(title="Smartphone Recommender (ML v2 — Learning-to-Rank)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # demo
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Load + train at startup
# ============================================================
# --- Training at Startup (אימון בעת טעינת השרת) -----------------------
# בזמן עליית השרת אנחנו:
# 1) טוענים את Excelים.
# 2) בונים allphones features.
# 3) בונים reg_df לאימון רגרסיה (y = Satisfaction).
# 4) עושים Train/Test Split לרגרסיה + eval_reg (MAE/RMSE/R2).
# 5) בונים זוגות לרנקינג (negative sampling + pairwise diffs),
#    עושים Train/Test Split עם stratify, מאמנים PairwiseRanker ומודדים pairwise accuracy.
# 6) מודדים Hit@3 (האם הקנייה האמיתית נכנסה לטופ-3).
#
# בכיתה אפשר להגיד: 'המודלים מאומנים מראש, ואז בזמן אמת רק עושים inference מהיר'.
# ----------------------------------------------------------------------

ALLPHONES_XLSX = "AllPhones.xlsx"
PHONEREC_XLSX = "PhoneRecommended.xlsx"

allphones_raw = pd.read_excel(ALLPHONES_XLSX)
phonerec_raw = pd.read_excel(PHONEREC_XLSX)

allphones = build_allphones_features(allphones_raw)
device_labels = sorted(allphones["DeviceLabel"].dropna().unique().tolist())

reg_df = build_regression_training(allphones, phonerec_raw)
DROPPED_TRAIN_ROWS = int(reg_df.attrs.get("dropped_rows", 0))

# Regression train/test split
y = reg_df["y"].astype(float).to_numpy()
X = reg_df[FEATURES].copy()

X_train, X_test, y_train, y_test, reg_train_df, reg_test_df = train_test_split(
    X, y, reg_df, test_size=0.22, random_state=42
)

reg_model = RegEnsemble().fit(X_train, y_train)
REG_METRICS = eval_reg(reg_model, X_test, y_test)

# Ranking pairs (from whole train_df but split pairs for evaluation)
pre_rank, X_pairs, y_pairs, w_pairs = build_pairwise_ranking_data(
    allphones,
    reg_df,
    negatives_per_user=22,
    seed=42,
)

Xp_train, Xp_test, yp_train, yp_test, wp_train, wp_test = train_test_split(
    X_pairs, y_pairs, w_pairs, test_size=0.25, random_state=42, stratify=y_pairs
)

ranker = PairwiseRanker(pre_rank).fit(Xp_train, yp_train, wp_train)
RANK_METRICS = eval_rank_pairwise(ranker, Xp_test, yp_test)

try:
    HIT3 = hit_at_k(allphones, ranker, reg_test_df, k=3, negatives=60, seed=42)
except Exception:
    HIT3 = None


# ============================================================
# API Schemas
# ============================================================
# --- API Schemas (Pydantic) -------------------------------------------
# Answers = הסכמה של תשובות השאלון מה-HTML (ולידציה: טווחים, 1..10 וכו').
# זה לא ML, אבל זה חשוב כדי להבטיח קלט תקין ולא לקבל שגיאות בזמן ריצה.
# ----------------------------------------------------------------------

class Answers(BaseModel):
    budget_min: int = Field(..., ge=0, le=20000)
    budget_max: int = Field(..., ge=0, le=20000)
    os_preference: str
    screen_size: str
    main_usage: List[str] = []
    camera_importance: int = Field(..., ge=1, le=10)
    battery_importance: int = Field(..., ge=1, le=10)
    performance_importance: int = Field(..., ge=1, le=10)
    storage_importance: int = Field(..., ge=1, le=10)
    current_device: str

    upgrade_intent: str = Field("upgrade", description="upgrade = want a noticeable upgrade, match = just fit requirements")

# ============================================================
# Endpoints
# ============================================================
# --- Inference (מה קורה בזמן /predict) --------------------------------
# סדר הפעולות ב-/predict:
# 1) Candidate filtering: חיתוך קטלוג לפי מחיר/OS/מסך כדי לשמור על ביצועים ו-UX.
# 2) לכל מועמד בונים build_abs_features (match+multi-hot+deltas+weights).
# 3) Regression: pred_reg לכל מועמד.
# 4) Ranking: utility לכל מועמד.
# 5) Blending: final_score = שילוב pred_reg + utility (מנורמל).
# 6) Business rules: Upgrade vs Match (חיזוק deltas או התאמות), הודעות תקציב לשדרוג.
# 7) sort + Top-3 + generate_pitch (הסבר שונה לכל שורה).
# ----------------------------------------------------------------------

@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "train_rows": int(len(reg_df)),
        "dropped_train_rows": DROPPED_TRAIN_ROWS,
    }


@app.get("/metrics")
def metrics() -> Dict[str, Any]:
    out = {
        "TrainRows": int(len(reg_df)),
        "DroppedTrainRows": DROPPED_TRAIN_ROWS,
        **REG_METRICS,
        **RANK_METRICS,
    }
    if HIT3 is not None:
        out["Hit@3"] = float(HIT3)
    return out


@app.get("/phones")
# ----------------------------------------------------------------------
# [FastAPI Endpoint] /phones
# מה זה:
# Endpoint שמחזיר רשימת השלמות (Autocomplete) מתוך ALLPHONES לפי טקסט שהמשתמש מקליד.
# למה זה חשוב:
# כדי שבשאלת "מה המכשיר הנוכחי שלך" המשתמש יבחר מתוך רשימה אמיתית,
# ולא יכתוב חופשי (וככה הדלתאות יהיו נכונות).
# ----------------------------------------------------------------------

def phones(query: str = Query("", min_length=0, max_length=100), limit: int = 10) -> Dict[str, Any]:
    q = normalize_text(query).lower()
    if not q:
        return {"results": device_labels[:limit]}
    matches = [d for d in device_labels if q in d.lower()]
    return {"results": matches[:limit]}



@app.post("/predict")
# ----------------------------------------------------------------------
# [FastAPI Endpoint] /predict
# מה זה:
# מקבל תשובות לשאלון מה-HTML, בונה פיצ'רים מול כל מועמד ב-ALLPHONES,
# מחשב score סופי (Regression + Ranking + חוקים), מחזיר Top-3 + Pitch.
# ----------------------------------------------------------------------

def predict(ans: Answers) -> Dict[str, Any]:
    """
    Returns Top-3 device recommendations and short human-like explanations.
    New field: upgrade_intent
      - "upgrade": user wants a noticeable upgrade vs current device
      - "match": user just needs a new phone that fits requirements (not necessarily better than current)
    """
    current = normalize_text(ans.current_device)
    min_b = min(ans.budget_min, ans.budget_max)
    max_b = max(ans.budget_min, ans.budget_max)

    # 1) Candidate filtering (good UX + keeps runtime sane)
    cand_df = allphones.copy()
    cand_df = cand_df[cand_df["DeviceLabel"] != current].copy()
    cand_df = cand_df[cand_df["Price_ILS"].notna()].copy()
    cand_df = cand_df[(cand_df["Price_ILS"] >= min_b) & (cand_df["Price_ILS"] <= (max_b + 150))].copy()
    if cand_df.empty:
        # relax (still respect max +150)
        cand_df = allphones[allphones["Price_ILS"].notna()].copy()
        cand_df = cand_df[cand_df["DeviceLabel"] != current].copy()
        cand_df = cand_df[cand_df["Price_ILS"] <= (max_b + 150)].copy()

    intent = normalize_text(getattr(ans, "upgrade_intent", "upgrade")).lower()
    want_upgrade = intent.startswith("up")   # upgrade
    want_match = intent.startswith("ma")     # match

    # Current device row (for deltas and "no better in same OS" message)
    cur_row = find_phone_row(allphones, current)
    cur_price = float(cur_row["Price_ILS"]) if (cur_row is not None and np.isfinite(cur_row.get("Price_ILS", np.nan))) else None

    # 2) If user wants an upgrade, try a stricter candidate set; auto-relax if too few
    if want_upgrade and cur_row is not None and cur_price is not None:
        strict = cand_df[
            (cand_df["Price_ILS"] >= (cur_price + 400.0)) |
            ((cand_df["PhoneQualityProxy"] - float(cur_row.get("PhoneQualityProxy", 0.0))) >= 0.02)
        ].copy()
        if len(strict) >= 6:
            cand_df = strict

    # If we still have no candidates, return gracefully
    if cand_df.empty:
        return {"messages": ["לא נמצאו מועמדים מתאימים בטווח התקציב."], "top3": [], "candidates_considered": 0}

    usage_text = " / ".join(ans.main_usage) if ans.main_usage else ""

    # 3) Build absolute feature rows for each candidate
    abs_rows: List[Dict[str, float]] = []
    labels: List[str] = []

    for _, c in cand_df.iterrows():
        lab = normalize_text(c["DeviceLabel"])
        vec = build_abs_features(
            allphones,
            budget_min=float(min_b),
            budget_max=float(max_b),
            os_pref=ans.os_preference,
            screen_pref=ans.screen_size,
            usage_text=usage_text,
            cam_imp=float(ans.camera_importance),
            bat_imp=float(ans.battery_importance),
            perf_imp=float(ans.performance_importance),
            stor_imp=float(ans.storage_importance),
            current_device_label=current,
            candidate_label=lab,
        )
        abs_rows.append(vec)
        labels.append(lab)

    X_abs = pd.DataFrame(abs_rows)[FEATURES]

    # 4) Predict + rank
    pred_reg = reg_model.predict(X_abs)
    util = ranker.utility(X_abs)

    # normalize util to 0..1 inside this candidate set
    u_min = float(np.nanmin(util))
    u_max = float(np.nanmax(util))
    util01 = np.zeros_like(util, dtype=float) if u_max == u_min else (util - u_min) / (u_max - u_min)

    # base blend (1..10-ish)
    final_score = 0.70 * pred_reg + 0.30 * (util01 * 10.0)

    # 5) Intent-aware score shaping
    cam_w = float(ans.camera_importance) / 10.0
    bat_w = float(ans.battery_importance) / 10.0
    perf_w = float(ans.performance_importance) / 10.0
    stor_w = float(ans.storage_importance) / 10.0

    if want_upgrade:
        up_bonus = (
            0.40 * X_abs["delta_quality"].astype(float) +
            0.20 * (X_abs["delta_camera"].astype(float) * cam_w) +
            0.20 * (X_abs["delta_perf"].astype(float) * perf_w) +
            0.12 * (X_abs["delta_battery"].astype(float) * bat_w) +
            0.08 * (X_abs["delta_storage"].astype(float) * stor_w)
        )
        final_score = final_score + (up_bonus.fillna(0.0).to_numpy() * 8.0)
    else:
        match_bonus = (
            0.45 * X_abs["price_score"].astype(float) +
            0.30 * X_abs["os_match"].astype(float) +
            0.25 * X_abs["screen_match"].astype(float)
        )
        final_score = final_score + (match_bonus.fillna(0.0).to_numpy() * 2.0)

        # mild penalty if the phone is clearly worse than current
        if cur_row is not None:
            dq = X_abs["delta_quality"].astype(float).fillna(0.0).to_numpy()
            final_score = final_score - np.where(dq < -0.08, 1.2, 0.0)

    # 6) Messages (UX)
    messages: List[str] = []
    uos = normalize_text(ans.os_preference)

    # If user asked for a noticeable upgrade but the budget is too tight vs current price, mention it.
    if want_upgrade and cur_price is not None:
        headroom = (max_b + 150.0) - (cur_price + 400.0)
        if headroom < 0:
            need = int(round(abs(headroom)))
            messages.append(
                f"סימנת שאתה רוצה *שדרוג מורגש*, אבל לפי המכשיר הנוכחי שלך והתקציב שסימנת, ייתכן שהשדרוג יהיה עדין. "
                f"כדי לפתוח אפשרויות לשדרוג אמיתי, שווה לשקול להעלות את תקרת התקציב בערך בעוד ~{need}₪."
            )

    if want_upgrade and cur_row is not None and uos.lower() != "no preference" and normalize_text(cur_row.get("DeviceOS", "")) == uos:
        same_os = allphones[allphones["DeviceOS"] == uos].copy()
        if not same_os.empty:
            best_proxy = float(same_os["PhoneQualityProxy"].max())
            cur_proxy2 = float(cur_row.get("PhoneQualityProxy", 0.0))
            if best_proxy > 0 and (best_proxy - cur_proxy2) <= 0.01:
                messages.append(
                    f"נראה שהמכשיר הנוכחי שלך ({current}) כבר מהטובים ב-{uos}. "
                    f"אם המטרה היא שדרוג מורגש, אולי שווה לשקול גם דגמי דגל במערכת הפעלה אחרת (או להמתין לדגם הבא)."
                )

    # 7) Top-3
    order = np.argsort(-final_score)[:3]

    top3: List[Dict[str, Any]] = []
    for rank_idx, idx in enumerate(order, start=1):
        device = labels[int(idx)]
        score = float(final_score[int(idx)])
        pitch = pitch_for_device(device, pred_rating=float(pred_reg[int(idx)]), ans=ans, rank=rank_idx, primary_device=labels[int(order[0])], feat=X_abs.iloc[int(idx)].to_dict())
        top3.append({"device": device, "score": score, "pitch": pitch})

    return {"messages": messages, "top3": top3, "candidates_considered": int(len(labels))}
