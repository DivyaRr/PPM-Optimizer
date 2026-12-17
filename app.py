"""
PM Suggest - local app (backend)

Folder layout:
    pm_suggest/
      app.py
      index.html
      .env                         CBRE_USERNAME / CBRE_PASSWORD (never share)
      requirements.txt
      data/ifm/   BT_steps.csv, BT_requests.csv, JLP_steps.csv, JLP_requests.csv
      data/si/    Uber_*, UPS_*, IronMountain_*  (each <name>_steps.csv + <name>_requests.csv)
      SQL_queries/  queries used to extract the CSVs

Run:
    python3 app.py
Then open http://localhost:5001   (change PORT below if it is already in use)

Put CBRE_USERNAME and CBRE_PASSWORD in the .env file first.
"""
import csv
import hashlib
import json
import os
import re
import threading
import time
from datetime import datetime, timedelta

import pandas as pd
import requests
from flask import Flask, jsonify, request, send_from_directory

# ----------------------------- config ---------------------------------
FOLDER = os.path.dirname(os.path.abspath(__file__))
PORT = 5001
DEBUG = True   # auto-reloads the server when app.py changes

def load_env_file(path):
    """Minimal .env loader: KEY=VALUE lines; real environment variables take precedence."""
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))
    except OSError:
        pass


load_env_file(os.path.join(FOLDER, ".env"))
CBRE_USERNAME = os.environ.get("CBRE_USERNAME", "")
CBRE_PASSWORD = os.environ.get("CBRE_PASSWORD", "")

CUSTOMERS = {
    "British Telecom": {"schema": "ifm", "steps": "data/ifm/BT_steps.csv",           "requests": "data/ifm/BT_requests.csv",           "pm_worktypes": ["PM"]},
    "JLP":             {"schema": "ifm", "steps": "data/ifm/JLP_steps.csv",          "requests": "data/ifm/JLP_requests.csv",          "pm_worktypes": ["PM"]},
    "Uber":            {"schema": "si",  "steps": "data/si/Uber_steps.csv",          "requests": "data/si/Uber_requests.csv",          "pm_worktypes": ["PM", "INSPECTION", "PREVENTIVE", "PREVENTIVE MAINTENANCE"]},
    "UPS":             {"schema": "si",  "steps": "data/si/UPS_steps.csv",           "requests": "data/si/UPS_requests.csv",           "pm_worktypes": ["PM", "INSPECTION", "PREVENTIVE", "PREVENTIVE MAINTENANCE"]},
    "Iron Mountain":   {"schema": "si",  "steps": "data/si/IronMountain_steps.csv",  "requests": "data/si/IronMountain_requests.csv",  "pm_worktypes": ["PM", "INSPECTION", "PREVENTIVE", "PREVENTIVE MAINTENANCE"]},
}

CBRE_TOKEN_URL = "https://api-test.cbre.com/token"
GATEWAY = "https://api-test.cbre.com:443/t/digitaltech_us_edp/cbreopenaiendpoint/1/"
LLAMA_URL = GATEWAY + "aws/bedrock/model/us.meta.llama4-scout-17b-instruct-v1:0/invoke"
GEMINI_URL = GATEWAY + "gc/global/publishers/google/models/gemini-3.5-flash:generateContent"

MAIN_MODEL = "llama"       # writes the first answer: "llama" or "gemini"
REVIEW_MODEL = "gemini"    # quietly checks and corrects it: "gemini", "llama", or None for no review

# OPTIMIZATION: Set thinking budget to 0 to save ~2,300 thinking output tokens per call
GEMINI_THINKING = {"thinkingBudget": 0}

REVIEW_SEES_REQUESTS = True

CACHE_FILE = os.path.join(FOLDER, "results_cache.json")
LOG_FILE = os.path.join(FOLDER, "pm_suggest_log.csv")

LOGIC_VERSION = "2026-11-25-si-v6"    # added Iron Mountain + locationPath candidate support

MIN_REPEATS = 3
MIN_DAYS = 3
API_TIMEOUT = 120

app = Flask(__name__, static_folder=None)
HERE = FOLDER

STEP_COLUMNS = ["pm_steps", "locationalternateid", "assetalternateid", "frequency", "frequency_unit"]
REQUEST_COLUMNS = ["requestAlternateId", "workType", "requestDescription", "requestCreatedDate",
                   "locationAlternateId", "assetAlternateId"]

LOC_NAME_CANDIDATES = [
    "locationDescription", "locationdescription", "locationName", "locationname", "location_name",
    "locationPath", "locationpath", "location_path",
    "locationDesc", "locationdesc", "location_desc", "buildingName", "buildingname", "building_name",
    "siteName", "sitename", "site_name", "propertyName", "propertyname", "property_name",
    "client_property_name", "site", "building", "location",
]
ASSET_NAME_CANDIDATES = [
    "assetDescription", "assetdescription", "assetName", "assetname", "asset_name",
    "assetDesc", "assetdesc", "asset_desc", "equipment_name", "equipmentName",
]


# ----------------------------- load + clean ---------------------------
def clean_id(series):
    s = series.astype("string").str.strip()
    s = s.mask(s.isin(["", "nan", "NaN", "None", "NULL", "null", "NotAvailable", "NA", "-1", "0"]))
    return s.astype("object").where(s.notna(), None)


def clean_skey(series):
    s = series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    s = s.mask(s.isin(["", "nan", "NaN", "None", "NULL", "null", "NotAvailable", "NA", "-1", "0"]))
    return s.astype("object").where(s.notna(), None)


def clean_label(series):
    s = series.fillna("").astype(str).str.strip()
    return s.mask(s.str.lower().isin(["", "nan", "none", "null", "notavailable", "na"]), "")


ID_COLUMNS = {"locationalternateid", "assetalternateid", "locationAlternateId", "assetAlternateId", "requestAlternateId",
              "maintenance_skey", "property_skey", "equipment_skey", "client_property_id", "equipment_id", "workorder_number"}


def detect_column(path, candidates, exclude=()):
    header = list(pd.read_csv(path, nrows=0).columns)
    excl = {c.lower() for c in exclude}
    by_lower = {c.lower(): c for c in header if c.lower() not in excl}
    for cand in candidates:
        if cand.lower() in by_lower:
            return by_lower[cand.lower()]
    return None


def read_columns(path, wanted, optional=()):
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in wanted if c not in header]
    if missing:
        raise RuntimeError(f"{os.path.basename(path)} is missing these columns: {', '.join(missing)}")
    wanted = list(wanted) + [c for c in optional if c in header and c not in wanted]
    return pd.read_csv(path, usecols=wanted, dtype={c: str for c in wanted if c in ID_COLUMNS})


def parse_si_frequency(raw_freq, plan_desc=""):
    """
    Parse SI scheduled_frequency + plan_desc into (n, unit).
    In SI fm_dim_maintenance, integer scheduled_frequency stores runs per year:
      12 = Monthly, 4 = Quarterly, 2 = Every 6 months, 1 = Yearly, 0 = check plan_desc (e.g. Weekly).
    """
    s = str(raw_freq or "").strip().lower()
    desc = str(plan_desc or "").strip().lower()

    if "every 1 week" in desc or "weekly" in desc:
        return 1, "weekly"
    m_desc_wk = re.search(r"every\s+(\d+)\s+week", desc)
    if m_desc_wk:
        return int(m_desc_wk.group(1)), "weekly"

    if re.fullmatch(r"\d+(\.0+)?", s):
        runs_per_year = int(float(s))
        if runs_per_year >= 52:
            return 1, "weekly"
        if runs_per_year >= 24:
            return 2, "weekly"
        if runs_per_year == 12:
            return 1, "monthly"
        if runs_per_year == 6:
            return 2, "monthly"
        if runs_per_year == 4:
            return 1, "quarterly"
        if runs_per_year == 3:
            return 4, "monthly"
        if runs_per_year == 2:
            return 6, "monthly"
        if runs_per_year == 1:
            return 1, "yearly"
        if runs_per_year > 0:
            return max(1, round(12 / runs_per_year)), "monthly"
        return 1, "monthly"

    m = re.search(r"(\d+)\s*(d|day|days|w|wk|week|weeks|m|mo|month|months|q|qtr|quarter|quarters|y|yr|year|years)\b", s)
    if m:
        n = int(m.group(1))
        u = m.group(2)
        if u.startswith("d"):
            return n, "daily"
        if u.startswith("w"):
            return n, "weekly"
        if u.startswith("m"):
            return n, "monthly"
        if u.startswith("q"):
            return n, "quarterly"
        if u.startswith("y"):
            return n, "yearly"

    if "semi" in s or "bi-annual" in s or "biannual" in s or "half" in s:
        return 6, "monthly"
    if "bi-month" in s or "bimonth" in s:
        return 2, "monthly"
    if "bi-week" in s or "biweek" in s or "fortnight" in s:
        return 2, "weekly"
    if "daily" in s:
        return 1, "daily"
    if "week" in s:
        return 1, "weekly"
    if "quarter" in s:
        return 1, "quarterly"
    if "annual" in s or "year" in s:
        return 1, "yearly"
    return 1, "monthly"


SI_BOILERPLATE_RE = re.compile(
    r"^(?:10\s+©2019 CBRE|20\s+Remember Safety Before Service|30\s+WORK SAFELY|40\s+WORK SAFELY|"
    r"50\s+WORK SAFELY|60\s+WORK SAFELY|70\s+WORK SAFELY|80\s+WORK SAFELY|"
    r"\*\*\* ABIDE BY ALL LOCK OUT|\*\*\* FOLLOW ALL CONFINED SPACE)",
    re.I,
)


def clean_si_task_text(text):
    """Strip standard CBRE 10-80 safety/copyright preamble lines while keeping real task steps."""
    raw = str(text or "").strip()
    if not raw or raw.lower() in ("nan", "none", "null", "notavailable"):
        return ""
    kept = [ln.strip() for ln in raw.splitlines() if ln.strip() and not SI_BOILERPLATE_RE.match(ln.strip())]
    return "\n".join(kept).strip()


def build_customer_store(name, steps, req, pm_worktypes, extra_loc_desc=None):
    max_date = req["requestCreatedDate"].max()
    if pd.isna(max_date):
        max_date = pd.Timestamp.now()

    pm_types = {t.upper() for t in pm_worktypes}
    is_pm = req["workType"].fillna("").astype(str).str.strip().str.upper().isin(pm_types)
    req["type"] = is_pm.map({True: "PM", False: "Reactive"})

    pm_pairs = set(zip(steps["locationalternateid"], steps["assetalternateid"]))
    req["has_pm_steps"] = [(l, a) in pm_pairs for l, a in zip(req["locationAlternateId"], req["assetAlternateId"])]
    work = req[req["has_pm_steps"]]

    reactive = work[work["type"] == "Reactive"]
    reactive_pairs = set(zip(reactive["locationAlternateId"], reactive["assetAlternateId"]))
    pm_only_pairs = {p for p in pm_pairs if p[0] is not None and p[1] is not None and p not in reactive_pairs}

    pm_asset_desc = {}
    if "assetDescription" in work.columns:
        named_pm = work.dropna(subset=["assetDescription", "assetAlternateId"])
        named_pm = named_pm[named_pm["assetDescription"].astype(str).str.strip() != ""].drop_duplicates(["locationAlternateId", "assetAlternateId"])
        pm_asset_desc = {(l, a): str(t).strip() for l, a, t in
                         zip(named_pm["locationAlternateId"], named_pm["assetAlternateId"], named_pm["assetDescription"])}

    # Only location+asset pairs with at least MIN_REPEATS distinct reactive requests can produce a recurring problem
    pair_counts = {k: n for k, n in
                   reactive.drop_duplicates("requestAlternateId")
                   .groupby(["locationAlternateId", "assetAlternateId"]).size().items()
                   if n >= MIN_REPEATS}

    no_asset = req[(req["type"] == "Reactive") & req["assetAlternateId"].isna()]
    no_asset_counts = no_asset.groupby("locationAlternateId").size().to_dict()

    asset_desc = {}
    if "assetDescription" in reactive.columns:
        named = reactive.dropna(subset=["assetDescription", "assetAlternateId"])
        named = named[named["assetDescription"].astype(str).str.strip() != ""].drop_duplicates(["locationAlternateId", "assetAlternateId"])
        asset_desc = {(l, a): str(t).strip() for l, a, t in
                      zip(named["locationAlternateId"], named["assetAlternateId"], named["assetDescription"])}

    loc_desc = dict(extra_loc_desc or {})
    if "locationDescription" in req.columns:
        named_loc = req.dropna(subset=["locationDescription", "locationAlternateId"])
        named_loc = named_loc[named_loc["locationDescription"].astype(str).str.strip() != ""].drop_duplicates(["locationAlternateId"])
        for l, t in zip(named_loc["locationAlternateId"], named_loc["locationDescription"]):
            if l not in loc_desc or not loc_desc[l]:
                loc_desc[l] = str(t).strip()

    print(f"[{name}] {len(steps):,} PM step rows, {len(work):,} matched requests, "
          f"{len(pair_counts):,} location+asset pairs with {MIN_REPEATS}+ reactives, {len(loc_desc):,} named locations (anchor date: {max_date:%Y-%m-%d})")
    return {"steps": steps, "work": work, "pair_counts": pair_counts, "no_asset_counts": no_asset_counts,
            "pm_locations": set(steps["locationalternateid"].dropna()), "pm_pairs": pm_pairs,
            "pm_only_pairs": pm_only_pairs, "pm_asset_desc": pm_asset_desc,
            "asset_desc": asset_desc, "loc_desc": loc_desc, "max_date": max_date}


def load_ifm_customer(name, cfg):
    steps_path = os.path.join(FOLDER, cfg["steps"])
    req_path = os.path.join(FOLDER, cfg["requests"])

    steps_loc_col = detect_column(steps_path, LOC_NAME_CANDIDATES, exclude=["locationalternateid"])
    req_loc_col = detect_column(req_path, LOC_NAME_CANDIDATES, exclude=["locationalternateid"])
    req_asset_col = detect_column(req_path, ASSET_NAME_CANDIDATES, exclude=["assetalternateid"])

    steps = read_columns(steps_path, STEP_COLUMNS, optional=[steps_loc_col] if steps_loc_col else []).drop_duplicates()
    req_opt = [c for c in (req_asset_col, req_loc_col) if c]
    req = read_columns(req_path, REQUEST_COLUMNS, optional=req_opt)

    steps["locationalternateid"] = clean_id(steps["locationalternateid"])
    steps["assetalternateid"] = clean_id(steps["assetalternateid"])
    req["locationAlternateId"] = clean_id(req["locationAlternateId"])
    req["assetAlternateId"] = clean_id(req["assetAlternateId"])
    req["requestCreatedDate"] = pd.to_datetime(req["requestCreatedDate"])

    if req_asset_col and req_asset_col in req.columns:
        req["assetDescription"] = clean_label(req[req_asset_col])
    if req_loc_col and req_loc_col in req.columns:
        req["locationDescription"] = clean_label(req[req_loc_col])

    extra_loc_desc = {}
    if steps_loc_col and steps_loc_col in steps.columns:
        s_loc = steps.dropna(subset=["locationalternateid"]).copy()
        s_loc["_lname"] = clean_label(s_loc[steps_loc_col])
        s_loc = s_loc[s_loc["_lname"] != ""].drop_duplicates(["locationalternateid"])
        extra_loc_desc = {l: t for l, t in zip(s_loc["locationalternateid"], s_loc["_lname"])}

    return build_customer_store(name, steps[STEP_COLUMNS], req, cfg["pm_worktypes"], extra_loc_desc=extra_loc_desc)


def load_si_customer(name, cfg):
    maint_path = os.path.join(FOLDER, cfg["steps"])
    wo_path = os.path.join(FOLDER, cfg["requests"])

    maint = read_columns(
        maint_path,
        wanted=["maintenance_skey"],
        optional=["plan_task_list", "plan_desc", "plan_name", "scheduled_frequency", "site_id"],
    )
    wo = read_columns(
        wo_path,
        wanted=["workorder_number", "type_code", "workorder_desc"],
        optional=[
            "problem_code_desc", "local_workorder_creation_date_ts", "global_workorder_creation_date_ts",
            "client_property_id", "client_property_name", "property_skey",
            "maintenance_skey", "equipment_id", "equipment_skey", "equipment_name", "equipment_category_desc",
        ],
    )

    prop_id = clean_id(wo["client_property_id"]) if "client_property_id" in wo.columns else pd.Series([None] * len(wo))
    prop_skey = clean_skey(wo["property_skey"]) if "property_skey" in wo.columns else pd.Series([None] * len(wo))
    loc_key = prop_id.fillna(prop_skey)

    prop_name = clean_label(wo["client_property_name"]) if "client_property_name" in wo.columns else pd.Series([""] * len(wo))

    eq_id = clean_id(wo["equipment_id"]) if "equipment_id" in wo.columns else pd.Series([None] * len(wo))
    eq_skey = clean_skey(wo["equipment_skey"]) if "equipment_skey" in wo.columns else pd.Series([None] * len(wo))
    asset_key = eq_id.fillna(eq_skey)

    local_ts = pd.to_datetime(wo["local_workorder_creation_date_ts"], errors="coerce") if "local_workorder_creation_date_ts" in wo.columns else pd.Series([pd.NaT] * len(wo))
    global_ts = pd.to_datetime(wo["global_workorder_creation_date_ts"], errors="coerce") if "global_workorder_creation_date_ts" in wo.columns else pd.Series([pd.NaT] * len(wo))
    created_dt = local_ts.fillna(global_ts)

    desc = wo["workorder_desc"].fillna("").astype(str).str.strip()
    if "problem_code_desc" in wo.columns:
        pcode = wo["problem_code_desc"].fillna("").astype(str).str.strip()
        pcode = pcode.mask(pcode.isin(["", "nan", "NaN", "None", "NULL", "NotAvailable"]))
        desc = [f"{d} [{p}]" if (p and p.lower() not in d.lower()) else d for d, p in zip(desc, pcode)]

    eq_name = clean_label(wo["equipment_name"]) if "equipment_name" in wo.columns else pd.Series([""] * len(wo))
    eq_cat = clean_label(wo["equipment_category_desc"]) if "equipment_category_desc" in wo.columns else pd.Series([""] * len(wo))
    asset_descriptions = [en if en else ec for en, ec in zip(eq_name, eq_cat)]

    req = pd.DataFrame({
        "requestAlternateId": clean_id(wo["workorder_number"]),
        "workType": wo["type_code"].fillna("").astype(str).str.strip(),
        "requestDescription": desc,
        "requestCreatedDate": created_dt,
        "locationAlternateId": loc_key,
        "locationDescription": prop_name,
        "assetAlternateId": asset_key,
        "assetDescription": asset_descriptions,
        "_maint_skey": clean_skey(wo["maintenance_skey"]) if "maintenance_skey" in wo.columns else pd.Series([None] * len(wo)),
    })
    req = req.dropna(subset=["requestCreatedDate", "locationAlternateId"]).reset_index(drop=True)

    pm_types = {t.upper() for t in cfg["pm_worktypes"]}
    pm_links = req[
        req["workType"].str.upper().isin(pm_types)
        & req["_maint_skey"].notna()
        & req["assetAlternateId"].notna()
    ][["locationAlternateId", "assetAlternateId", "_maint_skey"]].drop_duplicates()

    maint["_maint_skey"] = clean_skey(maint["maintenance_skey"])
    maint = maint.dropna(subset=["_maint_skey"]).drop_duplicates(subset=["_maint_skey"])

    def pick_steps(row):
        for col in ("plan_task_list", "plan_name", "plan_desc"):
            cleaned = clean_si_task_text(row.get(col))
            if cleaned:
                return cleaned
        return ""

    maint["pm_steps"] = [pick_steps(r) for _, r in maint.iterrows()]
    maint = maint[maint["pm_steps"] != ""]

    freqs_raw = maint["scheduled_frequency"] if "scheduled_frequency" in maint.columns else pd.Series([""] * len(maint))
    descs_raw = maint["plan_desc"] if "plan_desc" in maint.columns else pd.Series([""] * len(maint))
    parsed_freqs = [parse_si_frequency(f, d) for f, d in zip(freqs_raw, descs_raw)]
    maint["frequency"] = [f[0] for f in parsed_freqs]
    maint["frequency_unit"] = [f[1] for f in parsed_freqs]

    merged = pm_links.merge(maint[["_maint_skey", "pm_steps", "frequency", "frequency_unit"]], on="_maint_skey", how="inner")
    steps = merged.rename(columns={
        "locationAlternateId": "locationalternateid",
        "assetAlternateId": "assetalternateid",
    })[STEP_COLUMNS].drop_duplicates().reset_index(drop=True)

    req = req.drop(columns=["_maint_skey"])
    print(f"[{name} SI Bridge] {len(pm_links):,} PM asset-plan links -> {len(steps):,} matched checklist rows")
    return build_customer_store(name, steps, req, cfg["pm_worktypes"])


def load_customer(name):
    cfg = CUSTOMERS[name]
    if cfg.get("schema") == "si":
        return load_si_customer(name, cfg)
    return load_ifm_customer(name, cfg)


DATA = {}
LOAD_LOCK = threading.Lock()
RESULT_CACHE = {}


def available_customers():
    return [n for n, c in CUSTOMERS.items()
            if os.path.exists(os.path.join(FOLDER, c["steps"])) and os.path.exists(os.path.join(FOLDER, c["requests"]))]


def get_data(name):
    if name not in available_customers():
        raise KeyError(name)
    with LOAD_LOCK:
        if name not in DATA:
            print(f"Loading {name}...")
            DATA[name] = load_customer(name)
    return DATA[name]


# ----------------------------- recency window -------------------------
UNIT_DAYS = {
    "daily": 1, "day": 1, "days": 1,
    "weekly": 7, "week": 7, "weeks": 7,
    "monthly": 30, "month": 30, "months": 30,
    "quarterly": 90, "quarter": 90, "quarters": 90,
    "yearly": 365, "year": 365, "years": 365, "annually": 365,
}


def compute_recency_window(pm_df):
    if pm_df.empty:
        return 90, "Monthly"

    cycle_days_list = []
    labels = []
    for r in pm_df.itertuples():
        unit = str(getattr(r, "frequency_unit", "")).strip().lower()
        try:
            n = int(float(getattr(r, "frequency", 1)))
        except (TypeError, ValueError):
            n = 1
        base_days = UNIT_DAYS.get(unit, 30)
        cycle_days_list.append(max(1, n) * base_days)
        labels.append(freq_label(n, unit))

    min_idx = min(range(len(cycle_days_list)), key=lambda i: cycle_days_list[i])
    cycle_days = cycle_days_list[min_idx]
    dominant_label = labels[min_idx]

    if cycle_days <= 35:
        return 90, dominant_label
    elif cycle_days <= 100:
        return 270, dominant_label
    elif cycle_days <= 200:
        return 365, dominant_label
    else:
        return 540, dominant_label


# ----------------------------- LLM ------------------------------------
TOKEN_CACHE = {"token": None, "fetched_at": 0}


def get_access_token():
    if not CBRE_USERNAME or not CBRE_PASSWORD:
        raise RuntimeError("CBRE_USERNAME and CBRE_PASSWORD are not set. Add them to the .env file.")
    if time.time() - TOKEN_CACHE["fetched_at"] > 45 * 60:
        r = requests.post(CBRE_TOKEN_URL, data={"grant_type": "client_credentials"},
                          auth=(CBRE_USERNAME, CBRE_PASSWORD), timeout=30)
        if r.status_code != 200:
            raise RuntimeError(f"Sign-in to the CBRE API failed ({r.status_code}). Check the username and password.")
        TOKEN_CACHE["token"] = r.json()["access_token"]
        TOKEN_CACHE["fetched_at"] = time.time()
    return TOKEN_CACHE["token"]


def _post(url, payload):
    for attempt in range(2):
        r = requests.post(url, headers={"Authorization": f"Bearer {get_access_token()}", "Content-Type": "application/json"},
                          json=payload, timeout=API_TIMEOUT)
        if r.status_code == 401 and attempt == 0:
            TOKEN_CACHE["fetched_at"] = 0
            continue
        if r.status_code != 200:
            raise RuntimeError(f"The LLM call failed ({r.status_code}): {r.text[:300]}")
        return r.json()


def call_gemini(prompt):
    config = {"temperature": 0, "maxOutputTokens": 8000}
    if GEMINI_THINKING:
        config["thinkingConfig"] = GEMINI_THINKING
    data = _post(GEMINI_URL, {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": config})
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"The model returned no answer: {str(data.get('promptFeedback') or data)[:300]}")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    if not text:
        raise RuntimeError(f"The model returned an empty answer (finish reason: {candidates[0].get('finishReason')}).")
    u = data.get("usageMetadata", {})
    return text, {"in": u.get("promptTokenCount"), "out": u.get("candidatesTokenCount"), "think": u.get("thoughtsTokenCount")}


def call_llama(prompt, max_gen_len=2000):
    body = {"prompt": f"<|begin_of_text|><|header_start|>user<|header_end|>\n\n{prompt}<|eot|><|header_start|>assistant<|header_end|>\n\n",
            "max_gen_len": max_gen_len, "temperature": 0}
    data = _post(LLAMA_URL, body)
    text = data.get("generation") or data.get("output") or ""
    if not text and data.get("choices"):
        text = data["choices"][0].get("message", {}).get("content") or data["choices"][0].get("text", "")
    if not text and data.get("content"):
        text = data["content"][0].get("text", "")
    text = str(text).strip()
    if not text:
        raise RuntimeError(f"Llama returned an empty answer: {str(data)[:300]}")
    return text, {"in": data.get("prompt_token_count"), "out": data.get("generation_token_count")}


MODELS = {"llama": call_llama, "gemini": call_gemini}


def ask(model, prompt, usage, role, **options):
    text, u = MODELS[model](prompt, **options)
    usage.append({"role": role, "model": model, **u})
    return text


PROMPT = """You are a facilities maintenance planner. Compare repeated breakdown requests with a PM checklist.

Asset: {asset_desc}

PM checklist (the checks a technician does on each visit):
{pm_text}

Recent breakdown requests on this asset (within the active {window_days}-day lookback window; each has a number and a date):
{rm_text}

Do these steps in order.

STEP 1 - Group the requests.
Put requests in the same group only if they are about the SAME kind of problem.
- Same group: "AC not cooling", "AC blowing warm air", "no cold air from AC" (all: AC not cooling).
- Different groups: "AC not cooling" and "AC making a loud noise". Being in the same room or area does not make them the same problem.
- A request that is not clearly like another request stays out. Never force it into a group.
- A request can be in only one group.
- Keep only groups with 3 or more requests.

STEP 2 - Compare each group with the checklist. Choose one value for "coverage":
- "covered": ONE checklist question would clearly make the technician find this exact problem.
- "partly": ONE checklist question is close, but misses part of the problem (for example it only names a related item).
- "not_covered": no checklist question is close.
If you are unsure, choose the less covered value.

STEP 3 - Fill in the steps.
- matching_step: for "covered" and "partly", copy ONE checklist question exactly as written (never a whole section). Use null for "not_covered".
- suggested_step: for "partly" and "not_covered", write ONE highly specific PM inspection check.
  - MUST start with an inspection verb like "Check", "Inspect", or "Verify" (never an action verb like "Clean", "Flush", or "Clear").
  - MUST explicitly incorporate the asset name/type ({asset_desc}) along with the exact sub-components and locations reported in the reactive requests.
  - MUST clearly define what condition, fixing, or indicator the technician needs to inspect so it is immediately actionable on-site.
  - Do not prescribe repair actions (e.g., "replace", "fix"). Use null for "covered". If the new check would only repeat or reword the closest step, the problem is "covered": use "covered" and null.
- request_detail: "specific" if the requests name particular items or places, "generic" if the wording is general.

Answer with JSON only and no other text. If no group has 3 or more requests, answer [].
[{{"problem": "short name of the problem", "request_numbers": [1, 4, 7], "coverage": "covered or partly or not_covered", "matching_step": null, "suggested_step": null, "request_detail": "specific or generic"}}]"""


# ----------------------------- free checks & review -------------------
FIX_WORDS = {"clear", "remove", "sweep", "empty", "clean", "tidy", "replace", "repair", "flush", "dispose",
             "fix", "arrange", "tighten", "paint", "organise", "organize"}
VALID_COVERAGE = ("covered", "partly", "not_covered")

REVIEW_PROMPT = """You are validating another model's work. Be strict and short.

Asset: {asset_desc}

The PM checklist for this location and asset (every question a technician is asked):
{checklist_lines}

The other model found these problems that keep being raised, and says how the checklist covers each one:
{problems_text}

Check the other model's work for each problem:
1. coverage: is its label right?
   - "covered": ONE checklist question would clearly make a technician find this exact problem.
   - "partly": one question is close but misses part of it (a related item, or only part of the problem).
   - "not_covered": no question is close.
   A broad question about a related topic is "partly" at most.
2. matching_step: must be ONE checklist line, copied exactly as written. Correct it if it is wrong. Null for "not_covered".
3. suggested_step (for "partly" and "not_covered" only): ensure the suggested step explicitly names the asset ({asset_desc}), includes the specific components/locations from the requests, and starts with an inspection verb ("Check", "Inspect", "Verify"). It must check for the problem, not describe a fix. If a checklist question already asks for exactly this, set coverage to "covered" and suggested_step to null.
   Compare your suggested step with the closest step. If it only rewords the closest step, or adds nothing the closest step does not already check, set coverage to "covered" and suggested_step to null.
{extra_rule}
Return JSON only, one object per problem, in the same order:
[{{"id": 1, "coverage": "covered | partly | not_covered", "matching_step": null, "suggested_step": null{extra_field}, "reason": "max 8 words"}}]"""


REVIEW_RULE_REQUESTS = ("4. same_problem: do ALL the listed requests describe ONE problem? If some do not belong, set same_problem to false and give "
                        "keep_request_numbers: the numbers of the requests that really are the same problem (3 or more), or [] if there is no such group. "
                        "When same_problem is false, coverage, matching_step and suggested_step must describe only the requests you keep.\n")
REVIEW_FIELD_REQUESTS = ', "same_problem": true, "keep_request_numbers": []'


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def clean_step(text):
    return (text or "").lstrip("-\u2022* ").strip() or None


def tidy_steps(text):
    return re.sub(r"(?<=[a-z\)])\.(?=[A-Z])", ". \n", str(text))


def checklist_lines(checklist):
    lines = []
    for c in checklist:
        if re.match(r"\s*task frequency", c["steps"], re.I):
            continue
        for line in tidy_steps(c["steps"]).splitlines():
            for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", re.sub(r"\s+", " ", line)):
                sentence = clean_step(sentence)
                if sentence and not re.match(r"(https?:|link to associated)", sentence, re.I):
                    lines.append(sentence[:300])
    return lines


def is_heading(line):
    return bool(re.match(r"^\d+[.)]?\s+[^?.]{2,40}$", str(line).strip()))


def check_problem(p, checklist_norm):
    issues = []
    if p["matching_step"] and norm(p["matching_step"]) not in checklist_norm:
        issues.append("closest step is not a line on the checklist")
    if p["matching_step"] and is_heading(p["matching_step"]):
        issues.append("closest step is a section heading, not a question or step")
    if p["coverage"] == "covered" and not p["matching_step"]:
        issues.append("called covered but no matching step given")
    if p["coverage"] != "covered" and not p["suggested_step"]:
        issues.append("no suggested step given")
    if p["suggested_step"]:
        words = norm(p["suggested_step"]).split()
        if words and words[0] in FIX_WORDS:
            issues.append("suggested step is a fix, not a check")
    return issues


def make_safe(p, checklist_norm):
    p = dict(p)
    if p["matching_step"] and norm(p["matching_step"]) not in checklist_norm:
        p["matching_step"] = None
    if p["coverage"] in ("covered", "partly") and not p["matching_step"]:
        p["coverage"] = "not_covered"
    p["matching_step"] = p["matching_step"] if p["coverage"] != "not_covered" else None
    p["suggested_step"] = p["suggested_step"] if p["coverage"] != "covered" else None
    p["covered"] = p["coverage"] == "covered"
    return p


def build_review_prompt(asset_desc, checklist, draft, reactives):
    by_number = {x["number"]: x for x in reactives}
    blocks = []
    for i, p in enumerate(draft, 1):
        block = (f"Problem {i}: {p['problem']}\nCoverage it gave: {p['coverage']}\n"
                 f"Closest step it gave: {p['matching_step'] or 'none'}\nSuggested step it gave: {p['suggested_step'] or 'none'}\n"
                 f"Automatic issues found: {'; '.join(p['issues']) if p['issues'] else 'none'}")
        if REVIEW_SEES_REQUESTS:
            reqs = "\n".join(f"- {by_number[n]['date']} | {by_number[n]['description'][:220]}" for n in p["request_numbers"][:8])
            block += f"\nRequests it was based on:\n{reqs}"
        blocks.append(block)
    return REVIEW_PROMPT.format(
        asset_desc=asset_desc or "(not given)",
        checklist_lines="\n".join(f"- {x}" for x in checklist_lines(checklist)),
        problems_text="\n\n".join(blocks),
        extra_rule=REVIEW_RULE_REQUESTS if REVIEW_SEES_REQUESTS else "",
        extra_field=REVIEW_FIELD_REQUESTS if REVIEW_SEES_REQUESTS else "")


def apply_review(draft, review, checklist_norm, reactives=()):
    by_id = {}
    for x in review:
        try:
            by_id[int(x.get("id"))] = x
        except (TypeError, ValueError):
            continue
    final, dropped = [], []
    for i, p in enumerate(draft, 1):
        r = by_id.get(i)
        if r is None:
            final.append({**p, "_idx": i, "_changed": False, "_reason": "not reviewed"})
            continue
        trimmed = None
        if r.get("same_problem") is False:
            keep = sorted({n for n in (r.get("keep_request_numbers") or []) if isinstance(n, int) and n in p["request_numbers"]})
            days = len({reactives[n - 1]["date"] for n in keep}) if reactives and keep else 0
            if len(keep) < MIN_REPEATS or days < MIN_DAYS:
                dropped.append((i, str(r.get("reason") or "not one problem"), r.get("keep_request_numbers")))
                continue
            trimmed = {"request_numbers": keep, "times_raised": len(keep), "days_raised": days}
            p = {**p, **trimmed}
        coverage = r.get("coverage") if r.get("coverage") in VALID_COVERAGE else p["coverage"]
        q = {**p, "coverage": coverage,
             "matching_step": clean_step(r.get("matching_step")) if coverage != "not_covered" else None,
             "suggested_step": clean_step(r.get("suggested_step")) if coverage != "covered" else None}
        if coverage != "covered" and not q["suggested_step"]:
            q["suggested_step"] = p["suggested_step"]
        changed = trimmed is not None or (q["coverage"], q["matching_step"], q["suggested_step"]) != (p["coverage"], p["matching_step"], p["suggested_step"])
        final.append({**q, "_idx": i, "_changed": changed, "_keep": (trimmed or {}).get("request_numbers", ""),
                      "_reason": ("trimmed to the requests that fit: " if trimmed else "") + str(r.get("reason") or "")[:100]})
    return final, dropped


FILE_LOCK = threading.Lock()


def load_disk_cache():
    try:
        with open(CACHE_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


DISK_CACHE = load_disk_cache()


def save_disk_cache(key, result):
    with FILE_LOCK:
        DISK_CACHE[key] = result
        with open(CACHE_FILE, "w") as f:
            json.dump(DISK_CACHE, f)


LOG_COLUMNS = ["time", "customer", "location", "asset", "problem", "first_answer", "final_answer", "changed", "reason",
               "issues_found", "main_model", "review_model", "review_note",
               "main_tokens_in", "main_tokens_out", "review_tokens_in", "review_tokens_out", "review_tokens_thinking", "final_issues",
               "llama_requests", "final_requests", "checker_keep"]


def write_log(customer, loc, asset, draft, final, dropped, usage, note):
    def total(role, field):
        return sum((u.get(field) or 0) for u in usage if u["role"] == role)
    final_by_idx = {p["_idx"]: p for p in final if "_idx" in p}
    dropped_by_idx = {i: reason for i, reason, _ in dropped}
    keep_by_idx = {i: keep for i, _, keep in dropped}
    rows = []
    for i, p in enumerate(draft, 1):
        f = final_by_idx.get(i)
        rows.append([datetime.now().isoformat(timespec="seconds"), customer, loc, asset, p["problem"], p["coverage"],
                     "dropped" if i in dropped_by_idx else (f["coverage"] if f else p["coverage"]),
                     "yes" if (i in dropped_by_idx or (f and f.get("_changed"))) else "no",
                     dropped_by_idx.get(i) or (f.get("_reason") if f else ""), "; ".join(p["issues"]),
                     MAIN_MODEL, REVIEW_MODEL or "", note,
                     total("main", "in"), total("main", "out"), total("review", "in"), total("review", "out"), total("review", "think"),
                     "; ".join(f.get("_final_issues", [])) if f else "",
                     " ".join(map(str, p["request_numbers"])), " ".join(map(str, f["request_numbers"])) if f else "",
                     " ".join(map(str, (keep_by_idx.get(i) if i in dropped_by_idx else (f.get("_keep") if f else "")) or ""))])
    if not rows:
        rows.append([datetime.now().isoformat(timespec="seconds"), customer, loc, asset,
                     "(error)" if note.startswith("main model failed") else "(none found)", "", "", "no", "", "",
                     MAIN_MODEL, REVIEW_MODEL or "", note, total("main", "in"), total("main", "out"), 0, 0, 0, "", "", "", ""])
    with FILE_LOCK:
        if os.path.exists(LOG_FILE):
            with open(LOG_FILE) as f:
                first_line = f.readline().strip()
            if first_line != ",".join(LOG_COLUMNS):
                os.replace(LOG_FILE, LOG_FILE.replace(".csv", f"_old_{datetime.now():%Y%m%d_%H%M%S}.csv"))
        new_file = not os.path.exists(LOG_FILE)
        with open(LOG_FILE, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(LOG_COLUMNS)
            w.writerows(rows)
        print(f"[log] wrote {len(rows)} row(s) to {LOG_FILE}")


def parse_json_list(text):
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "[":
            try:
                obj, _ = decoder.raw_decode(text[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, list) and all(isinstance(x, dict) for x in obj):
                return obj
    raise ValueError("The model's reply did not contain the expected list: " + text[:200])


def get_pair(d, loc, asset):
    steps, work = d["steps"], d["work"]
    pm = steps[(steps["locationalternateid"] == loc) & (steps["assetalternateid"] == asset)]
    rm = (work[(work["locationAlternateId"] == loc) & (work["assetAlternateId"] == asset)
               & (work["type"] == "Reactive")]
          .sort_values("requestCreatedDate").reset_index(drop=True))
    return pm, rm


def freq_label(n, unit):
    unit = str(unit).strip().lower()
    single = {"daily": "Daily", "weekly": "Weekly", "monthly": "Monthly", "quarterly": "Quarterly",
              "yearly": "Yearly", "annually": "Yearly"}
    plural_name = {"daily": "days", "weekly": "weeks", "monthly": "months", "quarterly": "quarters",
                   "yearly": "years", "annually": "years"}
    try:
        n = int(float(n))
    except (TypeError, ValueError):
        return f"{n} {unit.title()}"
    if n == 1:
        return single.get(unit, f"Every {unit}")
    return f"Every {n} {plural_name.get(unit, unit)}"


def analyse(d, loc, asset, customer=""):
    pm, rm = get_pair(d, loc, asset)

    clean_pm = pm.drop_duplicates(subset=["pm_steps"])
    checklist = [{"frequency": freq_label(r.frequency, r.frequency_unit), "steps": str(r.pm_steps).strip()}
                 for r in clean_pm.itertuples()]

    work = d["work"]
    pm_req = work[(work["locationAlternateId"] == loc) & (work["assetAlternateId"] == asset) & (work["type"] == "PM")]
    last_pm = f"{pm_req['requestCreatedDate'].max():%Y-%m-%d}" if len(pm_req) else None

    rm_all = rm.drop_duplicates(subset=["requestAlternateId"]).reset_index(drop=True)

    window_days, schedule_label = compute_recency_window(clean_pm)
    anchor_date = d.get("max_date") or pd.Timestamp.now()
    cutoff_date = anchor_date - pd.Timedelta(days=window_days)

    rm_recent = rm_all[rm_all["requestCreatedDate"] >= cutoff_date].reset_index(drop=True)
    stale_count = len(rm_all) - len(rm_recent)

    reactives = [{"number": i + 1,
                  "id": str(r.requestAlternateId),
                  "date": f"{r.requestCreatedDate:%Y-%m-%d}",
                  "description": "" if pd.isna(r.requestDescription) else str(r.requestDescription).strip(),
                  "is_recent": True}
                 for i, r in enumerate(rm_recent.itertuples())]

    all_reactives = [{"number": (i + 1) if r.requestCreatedDate >= cutoff_date else None,
                      "id": str(r.requestAlternateId),
                      "date": f"{r.requestCreatedDate:%Y-%m-%d}",
                      "description": "" if pd.isna(r.requestDescription) else str(r.requestDescription).strip(),
                      "is_recent": bool(r.requestCreatedDate >= cutoff_date)}
                     for i, r in enumerate(rm_all.itertuples())]

    asset_desc = d["asset_desc"].get((loc, asset), "")
    loc_desc = d.get("loc_desc", {}).get(loc, "")

    base = {
        "location": loc,
        "location_description": loc_desc,
        "asset": asset,
        "asset_description": asset_desc,
        "checklist": checklist,
        "reactives": reactives,
        "all_reactives": all_reactives,
        "reactive_count": len(rm_recent),
        "total_reactive_count": len(rm_all),
        "stale_excluded_count": stale_count,
        "recency_window_days": window_days,
        "recency_cutoff_date": f"{cutoff_date:%Y-%m-%d}",
        "schedule_label": schedule_label,
        "problems": [],
        "pm_count": len(pm_req),
        "last_pm": last_pm,
    }

    if len(rm_all) == 0:
        return {**base, "status": "none",
                "message": "No reactive requests are linked to this asset, so there is nothing to check."}
    if len(rm_recent) == 0:
        return {**base, "status": "stale_only",
                "message": f"All {len(rm_all)} reactive request{'s' if len(rm_all) != 1 else ''} on this asset occurred before "
                           f"{cutoff_date:%Y-%m-%d} (outside the {window_days}-day {schedule_label} recency window). No recent issues to suggest."}
    if len(rm_recent) < MIN_REPEATS:
        stale_note = f" ({stale_count} older request{'s' if stale_count != 1 else ''} prior to {cutoff_date:%Y-%m-%d} excluded)." if stale_count else ""
        return {**base, "status": "not_enough",
                "message": f"Only {len(rm_recent)} recent reactive request{'s' if len(rm_recent) != 1 else ''} in the last {window_days} days{stale_note} "
                           f"A problem needs to be raised {MIN_REPEATS} times within the active window to be checked."}

    distinct_days = len({x["date"] for x in reactives})
    if distinct_days < MIN_DAYS:
        return {**base, "status": "few_days",
                "message": f"These {len(rm_recent)} recent requests were raised on only {distinct_days} different day{'s' if distinct_days != 1 else ''}. "
                           f"That looks like one job or inspection split into several requests, not a problem that keeps coming back."}

    pm_text = "\n\n".join(f"[{c['frequency']}]\n{tidy_steps(c['steps'])}" for c in checklist)
    rm_text = "\n".join(f"[{x['number']}] {x['date']} | {x['description']}" for x in reactives)

    first_prompt = PROMPT.format(
        asset_desc=asset_desc or "(not given)",
        pm_text=pm_text,
        window_days=window_days,
        rm_text=rm_text,
    )

    key_hash = hashlib.md5("|".join([first_prompt, REVIEW_PROMPT, str(MAIN_MODEL), str(REVIEW_MODEL), str(REVIEW_SEES_REQUESTS), json.dumps(GEMINI_THINKING), REVIEW_RULE_REQUESTS, REVIEW_FIELD_REQUESTS, LOGIC_VERSION]).encode()).hexdigest()[:16]
    cache_key = f"{customer}|{loc}|{asset}|{key_hash}"
    if cache_key in DISK_CACHE:
        return {**base, **DISK_CACHE[cache_key]}

    usage = []
    try:
        found = parse_json_list(ask(MAIN_MODEL, first_prompt, usage, "main"))
    except Exception as e:
        write_log(customer, loc, asset, [], [], [], usage, f"main model failed: {str(e)[:150]}")
        raise
    checklist_norm = norm(" ".join(c["steps"] for c in checklist))

    draft, used = [], set()
    for f in found:
        nums = sorted({n for n in f.get("request_numbers", [])
                       if isinstance(n, int) and 1 <= n <= len(rm_recent) and n not in used})
        days = len({reactives[n - 1]["date"] for n in nums})
        if len(nums) < MIN_REPEATS or days < MIN_DAYS:
            continue
        used.update(nums)

        coverage = f.get("coverage")
        if coverage not in VALID_COVERAGE:
            coverage = "covered" if f.get("covered_by_pm_step") else "not_covered"
        p = {"problem": f.get("problem", ""), "times_raised": len(nums), "days_raised": days, "request_numbers": nums,
             "coverage": coverage,
             "matching_step": clean_step(f.get("matching_step")) if coverage != "not_covered" else None,
             "suggested_step": clean_step(f.get("suggested_step")) if coverage != "covered" else None,
             "request_detail": f.get("request_detail") if f.get("request_detail") in ("specific", "generic") else None}
        p["issues"] = check_problem(p, checklist_norm)
        draft.append(p)

    final, dropped, note = draft, [], "no review"
    if draft and REVIEW_MODEL:
        try:
            review = parse_json_list(ask(REVIEW_MODEL, build_review_prompt(asset_desc, checklist, draft, reactives), usage, "review"))
            final, dropped = apply_review(draft, review, checklist_norm, reactives)
            note = "reviewed"
        except Exception as e:
            final, note = draft, f"review failed: {str(e)[:100]}"

    final = [make_safe(p, checklist_norm) for p in final]
    for p in final:
        p["_final_issues"] = check_problem(p, checklist_norm)
    write_log(customer, loc, asset, draft, final, dropped, usage, note)

    out = [{k: v for k, v in p.items() if not k.startswith("_") and k != "issues"} for p in final]
    if not out:
        stale_note = f" ({stale_count} older request{'s' if stale_count != 1 else ''} excluded)." if stale_count else ""
        result = {"status": "no_recurring", "problems": [],
                  "message": f"No recurring problem was raised 3 or more times within the last {window_days} days{stale_note}"}
    else:
        if any(p["coverage"] == "not_covered" for p in out):
            status = "new_step"
        elif any(p["coverage"] == "partly" for p in out):
            status = "partly"
        else:
            status = "covered"
        result = {"status": status, "problems": out, "message": ""}
    save_disk_cache(cache_key, result)
    return {**base, **result}


# ----------------------------- routes ---------------------------------
def customer_data():
    name = request.args.get("customer", "")
    try:
        return name, get_data(name)
    except KeyError:
        raise ValueError(f"No data files found for '{name}'. Put its two CSV files in the app folder.")


@app.errorhandler(ValueError)
def bad_request(e):
    return jsonify({"error": str(e)}), 404


@app.errorhandler(Exception)
def any_error(e):
    return jsonify({"error": str(e)}), 500


@app.get("/")
def index():
    return send_from_directory(HERE, "index.html")


@app.get("/api/overview")
def overview():
    _, d = customer_data()
    steps = d["steps"]
    work = d["work"]
    all_locs = {l for l in steps["locationalternateid"].dropna() if str(l).strip()} | set(d.get("loc_desc", {}).keys())
    all_assets = {
        (l, a) for l, a in zip(steps["locationalternateid"], steps["assetalternateid"])
        if l is not None and a is not None
    } | set(d.get("pm_pairs", set()))
    reactive_count = int((work["type"] == "Reactive").sum()) if len(work) else 0
    pm_count = int((work["type"] == "PM").sum()) if len(work) else 0
    return jsonify({
        "locations": len(all_locs),
        "assets": len(all_assets),
        "reactives": reactive_count,
        "preventives": pm_count,
    })


@app.get("/api/customers")
def customers():
    return jsonify(available_customers())


@app.get("/api/locations")
def locations():
    _, d = customer_data()
    loc_desc = d.get("loc_desc", {})
    by_loc = {}
    for (loc, _asset), n in d["pair_counts"].items():
        x = by_loc.setdefault(loc, {"reactives": 0, "assets": 0})
        x["reactives"] += n
        x["assets"] += 1
    rows = [{"id": k, "description": loc_desc.get(k, ""), **v} for k, v in by_loc.items()]
    rows.sort(key=lambda r: (-r["reactives"], str(r["description"] or r["id"])))
    return jsonify(rows)


@app.get("/api/assets")
def assets():
    _, d = customer_data()
    loc = request.args.get("location", "")
    if loc not in d["pm_locations"]:
        return jsonify({"error": "Unknown location"}), 404
    rows = [{"id": a, "reactives": int(n), "description": d["asset_desc"].get((l, a), "")}
            for (l, a), n in d["pair_counts"].items() if l == loc]
    rows.sort(key=lambda r: (-r["reactives"], str(r["description"] or r["id"])))
    return jsonify({"assets": rows, "no_asset_reactives": int(d["no_asset_counts"].get(loc, 0))})


# ----------------------------- PM Simplifier --------------------------
# Reads the Excel files written by pm_simplifier.py (simplified/<steps file name>.xlsx) and lists only
# PM-only location+asset pairs whose checklist has a suggested simplification.
SIMPLIFIED_DIR = os.path.join(FOLDER, "simplified")
SIMPLIFIED_CACHE = {}


def plan_id_for(text):
    """Stable id of a checklist text. pm_simplifier.py uses the same function, so results can be matched back to assets."""
    return hashlib.md5(str(text).strip().encode()).hexdigest()[:12]


def simplified_path(name):
    stem = os.path.splitext(os.path.basename(CUSTOMERS[name]["steps"]))[0]
    return os.path.join(SIMPLIFIED_DIR, stem + ".xlsx")


def load_simplified(name):
    """plan_id -> simplification, only for plans that have changes. Re-read when the Excel file changes."""
    path = simplified_path(name)
    if not os.path.exists(path):
        return {}
    mtime = os.path.getmtime(path)
    cached = SIMPLIFIED_CACHE.get(name)
    if cached and cached[0] == mtime:
        return cached[1]

    results = pd.read_excel(path, sheet_name="Results", dtype={"plan_id": str})
    removed = pd.read_excel(path, sheet_name="Removed or merged", dtype={"plan_id": str})
    removed_by_plan = {}
    text = lambda v: "" if pd.isna(v) else str(v)
    for r in removed.itertuples():
        removed_by_plan.setdefault(r.plan_id, []).append({
            "original": text(r.original), "reason": text(r.reason),
            "action": text(getattr(r, "action", "")), "replacement": text(getattr(r, "replacement", ""))})
    plans = {}
    for r in results[results["status"] == "ok"].itertuples():
        removed_here = removed_by_plan.get(r.plan_id, [])
        fewer = pd.notna(r.original_step_count) and pd.notna(r.simplified_step_count) and r.simplified_step_count < r.original_step_count
        if not (removed_here or fewer):
            continue
        plans[r.plan_id] = {
            "plan_id": r.plan_id,
            "frequencies": "" if pd.isna(r.frequencies) else str(r.frequencies),
            "original_plan": "" if pd.isna(r.original_plan) else str(r.original_plan),
            "simplified_plan": "" if pd.isna(r.simplified_plan) else str(r.simplified_plan),
            "summary": "" if pd.isna(r.summary) else str(r.summary),
            "original_step_count": None if pd.isna(r.original_step_count) else int(r.original_step_count),
            "simplified_step_count": None if pd.isna(r.simplified_step_count) else int(r.simplified_step_count),
            "removed_or_merged": removed_here,
        }
    SIMPLIFIED_CACHE[name] = (mtime, plans)
    print(f"[{name}] {len(plans):,} plans with simplifications loaded from {os.path.basename(path)}")
    return plans


def simplifier_pairs(name, d):
    """PM-only location+asset pairs -> list of changed plan ids on that asset. Cached on the customer store."""
    plans = load_simplified(name)
    token = id(plans)
    if d.get("_simplifier_token") != token:
        steps = d["steps"]
        steps_ids = [plan_id_for(t) for t in steps["pm_steps"]]
        pm_only = d["pm_only_pairs"]
        pairs = {}
        for loc, asset, pid in zip(steps["locationalternateid"], steps["assetalternateid"], steps_ids):
            if pid in plans and (loc, asset) in pm_only:
                lst = pairs.setdefault((loc, asset), [])
                if pid not in lst:
                    lst.append(pid)
        d["_simplifier_pairs"], d["_simplifier_token"] = pairs, token
    return d["_simplifier_pairs"]


def simplifications_for(name, result):
    """Redundancy suggestions for each of an asset's PM plans (only plans with changes), with the new steps from
    the recurring-problem analysis appended to the proposed plan. A 'partly' step goes to the plan that holds its
    matching step; other new steps go to the first plan that has changes."""
    plans = load_simplified(name)
    if not plans:
        return []
    found = []
    for c in result.get("checklist", []):
        plan = plans.get(plan_id_for(c["steps"]))
        if plan and plan["plan_id"] not in {p["plan_id"] for p in found}:
            found.append({**plan, "frequencies": c["frequency"] or plan["frequencies"], "new_steps": [],
                          "_norm": norm(c["steps"])})
    if not found:
        return []
    for prob in result.get("problems", []):
        step = prob.get("suggested_step")
        if prob.get("coverage") == "covered" or not step:
            continue
        match = norm(prob.get("matching_step") or "")
        target = next((p for p in found if match and match in p["_norm"]), found[0])
        target["new_steps"].append(step)
    for p in found:
        del p["_norm"]
    return found


@app.get("/api/simplifier/customers")
def simplifier_customers():
    return jsonify([n for n in available_customers() if os.path.exists(simplified_path(n))])


# PM-only = location+asset pairs that have a PM checklist and no reactive requests at all.
@app.get("/api/pm-only/locations")
def pm_only_locations():
    name, d = customer_data()
    loc_desc = d.get("loc_desc", {})
    by_loc = {}
    for loc, _asset in simplifier_pairs(name, d):
        by_loc[loc] = by_loc.get(loc, 0) + 1
    rows = [{"id": k, "description": loc_desc.get(k, ""), "assets": n} for k, n in by_loc.items()]
    rows.sort(key=lambda r: (-r["assets"], str(r["description"] or r["id"])))
    return jsonify(rows)


@app.get("/api/pm-only/assets")
def pm_only_assets():
    name, d = customer_data()
    loc = request.args.get("location", "")
    rows = [{"id": a, "description": d["pm_asset_desc"].get((l, a), ""), "changed_plans": len(pids)}
            for (l, a), pids in simplifier_pairs(name, d).items() if l == loc]
    if not rows:
        return jsonify({"error": "No PM-only assets with simplifications at this location."}), 404
    rows.sort(key=lambda r: str(r["description"] or r["id"]))
    return jsonify({"assets": rows})


@app.get("/api/pm-only/asset")
def pm_only_asset():
    name, d = customer_data()
    loc, asset = request.args.get("location", ""), request.args.get("asset", "")
    pids = simplifier_pairs(name, d).get((loc, asset))
    if not pids:
        return jsonify({"error": "No simplifications for this location and asset."}), 404
    plans = load_simplified(name)
    work = d["work"]
    pm_req = work[(work["locationAlternateId"] == loc) & (work["assetAlternateId"] == asset) & (work["type"] == "PM")]
    return jsonify({"location": loc, "location_description": d["loc_desc"].get(loc, ""),
                    "asset": asset, "asset_description": d["pm_asset_desc"].get((loc, asset), ""),
                    "plans": [plans[p] for p in pids], "pm_count": len(pm_req),
                    "last_pm": f"{pm_req['requestCreatedDate'].max():%Y-%m-%d}" if len(pm_req) else None})




def all_simplifier_pairs(name, d):
    """All (location, asset) pairs with a PM checklist that matches a simplified plan with changes."""
    plans = load_simplified(name)
    if not plans:
        return {}
    token = id(plans)
    if d.get("_all_simplifier_token") != token:
        steps = d["steps"]
        pairs = {}
        for loc, asset, text in zip(steps["locationalternateid"], steps["assetalternateid"], steps["pm_steps"]):
            if loc is None or asset is None:
                continue
            pid = plan_id_for(text)
            if pid in plans:
                lst = pairs.setdefault((loc, asset), [])
                if pid not in lst:
                    lst.append(pid)
        d["_all_simplifier_pairs"], d["_all_simplifier_token"] = pairs, token
    return d["_all_simplifier_pairs"]


@app.get("/api/simplifier/locations")
def simplifier_locations():
    name, d = customer_data()
    loc_desc = d.get("loc_desc", {})
    by_loc = {}
    for loc, _asset in all_simplifier_pairs(name, d):
        by_loc[loc] = by_loc.get(loc, 0) + 1
    rows = [{"id": k, "description": loc_desc.get(k, ""), "assets": n} for k, n in by_loc.items()]
    rows.sort(key=lambda r: (-r["assets"], str(r["description"] or r["id"])))
    return jsonify(rows)


@app.get("/api/simplifier/assets")
def simplifier_assets():
    name, d = customer_data()
    loc = request.args.get("location", "")
    rows = [{"id": a,
             "description": d["pm_asset_desc"].get((l, a)) or d["asset_desc"].get((l, a), ""),
             "changed_plans": len(pids)}
            for (l, a), pids in all_simplifier_pairs(name, d).items() if l == loc]
    if not rows:
        return jsonify({"error": "No assets with simplified PM plans at this location."}), 404
    rows.sort(key=lambda r: str(r["description"] or r["id"]))
    return jsonify({"assets": rows})


@app.get("/api/simplifier/asset")
def simplifier_asset_detail():
    name, d = customer_data()
    loc, asset = request.args.get("location", ""), request.args.get("asset", "")
    pids = all_simplifier_pairs(name, d).get((loc, asset))
    if not pids:
        return jsonify({"error": "No simplified PM plans for this location and asset."}), 404
    plans = load_simplified(name)
    work = d["work"]
    pm_req = work[(work["locationAlternateId"] == loc) & (work["assetAlternateId"] == asset) & (work["type"] == "PM")]
    return jsonify({
        "location": loc,
        "location_description": d.get("loc_desc", {}).get(loc, ""),
        "asset": asset,
        "asset_description": d["pm_asset_desc"].get((loc, asset)) or d["asset_desc"].get((loc, asset), ""),
        "plans": [plans[p] for p in pids],
        "pm_count": len(pm_req),
        "last_pm": f"{pm_req['requestCreatedDate'].max():%Y-%m-%d}" if len(pm_req) else None,
    })

@app.get("/api/analyse")
def analyse_route():
    name, d = customer_data()
    loc, asset = request.args.get("location", ""), request.args.get("asset", "")
    if (loc, asset) not in d["pm_pairs"]:
        return jsonify({"error": "This location and asset have no PM checklist."}), 404
    if (loc, asset) not in d["pair_counts"]:
        return jsonify({"error": f"This asset has fewer than {MIN_REPEATS} reactive requests, so there is nothing to analyse."}), 404
    key = (name, loc, asset)
    if key not in RESULT_CACHE:
        RESULT_CACHE[key] = analyse(d, loc, asset, name)
    result = RESULT_CACHE[key]
    return jsonify({**result, "simplifications": simplifications_for(name, result)})


if __name__ == "__main__":
    ready = available_customers()
    print("Customers found:", ", ".join(ready) if ready else "none (check the CSV file names)")
    if ready and (not DEBUG or os.environ.get("WERKZEUG_RUN_MAIN") == "true"):
        get_data(ready[0])
    print(f"Saved results: {CACHE_FILE}")
    print(f"Log file:      {LOG_FILE}")
    print(f"Ready. Open http://localhost:{PORT}")
    app.run(host="127.0.0.1", port=PORT, debug=DEBUG, threaded=True)
