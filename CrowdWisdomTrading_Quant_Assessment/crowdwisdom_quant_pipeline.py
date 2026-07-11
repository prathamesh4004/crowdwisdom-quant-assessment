"""
==============================================================================
 CrowdWisdomTrading — Quantitative Data Scientist Intern Assessment
 ML Pipeline: Predicting Optimal Trading-Strategy Permutations
==============================================================================

WHAT THIS SCRIPT DOES (matches the assignment spec section by section)
------------------------------------------------------------------------
1) Macroeconomic Event Ingestion (Apify-based)
   - Scrapes a macro calendar (CPI, FOMC, NFP/Employment) for the last 180
     days via an Apify actor, aligning timestamps to UTC/EST, and stores the
     structured records in SQLite.
   - No Apify token was provided for this take-home, so the script falls
     back to a *realistic synthetic* macro calendar generator that mimics
     the real release cadence (monthly CPI/PPI, first-Friday NFP, weekly
     jobless claims, ~6-week FOMC cycle) so the rest of the pipeline is
     fully runnable and testable offline. Point `--apify-token` (or the
     APIFY_TOKEN env var) plus a real actor id at `_scrape_via_apify()` to
     switch to live scraping — no other code needs to change.

2) Quantitative Feature Engineering & Data Preparation
   - Ingests historical trading logs (timestamp, account, permutation,
     direction, quantity, price, pnl). Again, no real log export was given,
     so a synthetic-but-structurally-realistic log generator is included
     (`TradingLogIngestion.generate_synthetic_logs`) — swap in
     `load_real_logs(csv_path)` for production data.
   - Cleans logs: 500ms same-key deduplication + account-level activity
     filtering.
   - Joins trades against the macro_events table *inside SQLite* (via
     correlated-subquery SQL, not a pandas merge) to build macro-proximity
     features, plus weekday/hour time features.

3) ML Model & Walk-Forward Validation
   - Builds an (date, hour, permutation) performance panel with strictly
     causal lag/rolling features.
   - Trains an LightGBM regressor to forecast expected P&L per slot.
   - Walk-Forward Validation: train on a rolling 30-day window, test on the
     next 7 days, slide forward 7 days at a time — never trains on future
     data relative to its own test fold.
   - Produces an out-of-sample predicted-vs-actual P&L table.

4) Matrix Output Generator
   - Heatmap: best-scoring permutation recommendation per (hour, weekday)
     cell, based on averaged out-of-sample predictions.
   - Equity curve: cumulative P&L of the model-selected strategy portfolio
     (best predicted permutation realized per date/hour slot) vs a naive
     baseline (always running a single default permutation).

USAGE
------------------------------------------------------------------------
    python pipeline.py
    python pipeline.py --trading-logs-csv real_logs.csv --apify-token XXXX

OUTPUTS (written to ./outputs/ and crowdwisdom_pipeline.db)
------------------------------------------------------------------------
    outputs/out_of_sample_predictions.csv
    outputs/walk_forward_folds.csv
    outputs/recommended_permutation_matrix.csv   (best permutation per cell)
    outputs/recommended_permutation_scores.csv   (predicted P&L per cell)
    outputs/strategy_heatmap.png
    outputs/equity_curve.png
    crowdwisdom_pipeline.db  (macro_events, trading_logs_raw/clean,
                               trade_features, model_panel, oos_predictions,
                               walk_forward_folds tables)

Reading material referenced while designing the walk-forward framework and
overfitting safeguards (per the assignment's suggested reading list):
  - Overfitting taxonomy: qoppac.blogspot.com "three kinds of overfitting"
  - Walk-forward validation mechanics: Sarit Maitra (Medium)
  - Backtest trustworthiness: "AI in Finance" (TDS)
  - Kaggle backtesting/CV-for-timeseries notebook
==============================================================================
"""

import os
import sys
import argparse
import sqlite3
import warnings
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, r2_score
import lightgbm as lgb

warnings.filterwarnings("ignore")

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

_EST = ZoneInfo("America/New_York")

DB_PATH = "crowdwisdom_pipeline.db"
OUTPUT_DIR = "outputs"


# ==============================================================================
# CONFIG
# ==============================================================================
class Config:
    LOOKBACK_DAYS = 180            # macro calendar + trading log history window
    DEDUP_WINDOW_MS = 500          # trade dedup window
    TRAIN_WINDOW_DAYS = 30         # walk-forward train window
    TEST_WINDOW_DAYS = 7           # walk-forward test window
    STEP_DAYS = 7                  # slide step
    MIN_TRADES_PER_ACCOUNT = 20    # account-level activity filter
    PERMUTATIONS = [f"PERM_{i:02d}" for i in range(1, 9)]   # 8 strategy permutations
    ACCOUNTS = (1001, 1002, 1003)
    APIFY_TOKEN = os.environ.get("APIFY_TOKEN", "")
    APIFY_ACTOR_ID = "your-apify-actor/economic-calendar-scraper"  # placeholder actor id
    RUN_DATE = datetime.now(timezone.utc)


# ==============================================================================
# STEP 1 — Macroeconomic Event Ingestion (Apify-based)
# ==============================================================================
class MacroEventIngestion:
    """Scrapes (or, absent credentials, synthesizes) a macro calendar and
    stores it into the `macro_events` SQLite table."""

    def __init__(self, conn, lookback_days=180, apify_token=""):
        self.conn = conn
        self.lookback_days = lookback_days
        self.apify_token = apify_token

    def run(self):
        if self.apify_token:
            try:
                df = self._scrape_via_apify()
                print(f"[MacroIngestion] Pulled {len(df)} events from Apify actor "
                      f"'{Config.APIFY_ACTOR_ID}'.")
            except Exception as e:
                print(f"[MacroIngestion] Apify scrape failed ({e}); "
                      f"falling back to synthetic calendar.")
                df = self._synthesize_calendar()
        else:
            print("[MacroIngestion] No APIFY_TOKEN provided -> generating a realistic "
                  "synthetic macro calendar (CPI/PPI/Retail Sales monthly, NFP first "
                  "Friday, jobless claims weekly, FOMC ~6-week cycle) so the pipeline "
                  "runs end-to-end offline. Pass --apify-token / set APIFY_TOKEN and "
                  "point APIFY_ACTOR_ID at a real economic-calendar actor to scrape "
                  "live data instead — see _scrape_via_apify().")
            df = self._synthesize_calendar()

        df.to_sql("macro_events", self.conn, if_exists="replace", index=False)
        self.conn.commit()
        return df

    # ---- Real scraping path (used when an Apify token is supplied) --------
    def _scrape_via_apify(self):
        from apify_client import ApifyClient
        client = ApifyClient(self.apify_token)
        run_input = {
            "dateFrom": (Config.RUN_DATE - timedelta(days=self.lookback_days)).strftime("%Y-%m-%d"),
            "dateTo": Config.RUN_DATE.strftime("%Y-%m-%d"),
            "countries": ["US"],
            "importance": ["high", "medium"],
        }
        run = client.actor(Config.APIFY_ACTOR_ID).call(run_input=run_input)
        items = list(client.dataset(run["defaultDatasetId"]).iterate_items())
        records = []
        for it in items:
            ts = pd.to_datetime(it.get("date") or it.get("timestamp"), utc=True)
            records.append({
                "event_name": it.get("event") or it.get("title"),
                "timestamp_utc": ts,
                "timestamp_est": ts.tz_convert(_EST),
                "actual": pd.to_numeric(it.get("actual"), errors="coerce"),
                "forecast": pd.to_numeric(it.get("forecast"), errors="coerce"),
                "previous": pd.to_numeric(it.get("previous"), errors="coerce"),
            })
        return pd.DataFrame(records)

    # ---- Offline fallback: realistic synthetic calendar --------------------
    def _synthesize_calendar(self):
        rng = np.random.default_rng(RANDOM_SEED)
        start = Config.RUN_DATE - timedelta(days=self.lookback_days)
        events = []
        d = start
        while d <= Config.RUN_DATE:
            if d.day in (10, 13, 14):  # monthly cluster (CPI-style release dates)
                for name in ["CPI m/m", "Core CPI m/m", "PPI m/m", "Retail Sales m/m"]:
                    if rng.random() < 0.25:
                        events.append(self._make_event(name, d, 13, 30, rng))
            if d.weekday() == 4 and d.day <= 7:  # first Friday -> NFP + unemployment
                events.append(self._make_event("Nonfarm Payrolls", d, 13, 30, rng))
                events.append(self._make_event("Unemployment Rate", d, 13, 30, rng))
            if d.weekday() == 3:  # every Thursday -> jobless claims
                events.append(self._make_event("Initial Jobless Claims", d, 13, 30, rng))
            if d.weekday() == 2 and (d - start).days % 42 == 0:  # ~6-week FOMC cycle
                events.append(self._make_event("FOMC Rate Decision", d, 18, 0, rng))
            d += timedelta(days=1)

        df = pd.DataFrame(events).sort_values("timestamp_utc").reset_index(drop=True)
        return df

    @staticmethod
    def _make_event(name, date, hour, minute, rng):
        ts = datetime(date.year, date.month, date.day, hour, minute, tzinfo=timezone.utc)
        prev = round(rng.normal(2.5, 1.2), 2)
        forecast = round(prev + rng.normal(0, 0.3), 2)
        actual = round(forecast + rng.normal(0, 0.4), 2)  # surprise component
        return {
            "event_name": name,
            "timestamp_utc": ts,
            "timestamp_est": ts.astimezone(_EST),
            "actual": actual,
            "forecast": forecast,
            "previous": prev,
        }


# ==============================================================================
# STEP 2a — Trading Log Ingestion
# ==============================================================================
class TradingLogIngestion:
    """Loads real trading logs from CSV if provided, otherwise generates a
    structurally realistic synthetic log so the pipeline is fully runnable.
    Real logs must contain: timestamp, account, permutation, direction,
    quantity, price, pnl."""

    def __init__(self, conn, macro_df, lookback_days=180, accounts=Config.ACCOUNTS):
        self.conn = conn
        self.macro_df = macro_df
        self.lookback_days = lookback_days
        self.accounts = accounts

    def run(self, csv_path=None):
        if csv_path and os.path.exists(csv_path):
            df = self.load_real_logs(csv_path)
            print(f"[TradingLogIngestion] Loaded {len(df)} real trade records from {csv_path}")
        else:
            df = self.generate_synthetic_logs()
            print(f"[TradingLogIngestion] No CSV supplied -> generated {len(df)} synthetic "
                  f"trade records across {len(self.accounts)} accounts and "
                  f"{len(Config.PERMUTATIONS)} strategy permutations "
                  f"(pass --trading-logs-csv to use real logs instead).")
        df.to_sql("trading_logs_raw", self.conn, if_exists="replace", index=False)
        self.conn.commit()
        return df

    def load_real_logs(self, csv_path):
        df = pd.read_csv(csv_path, parse_dates=["timestamp"])
        required = {"timestamp", "account", "permutation", "direction", "quantity", "price", "pnl"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Trading log CSV missing required columns: {missing}")
        df["trade_id"] = range(1, len(df) + 1)
        return df

    def generate_synthetic_logs(self):
        rng = np.random.default_rng(RANDOM_SEED + 1)
        start = Config.RUN_DATE - timedelta(days=self.lookback_days)

        # Hidden "true edge" per permutation so a model can learn *something real*
        perm_hour_bias = {p: rng.normal(0, 1.0, size=24) for p in Config.PERMUTATIONS}
        perm_weekday_bias = {p: rng.normal(0, 0.6, size=7) for p in Config.PERMUTATIONS}
        perm_macro_sensitivity = {p: rng.uniform(-1.5, 1.5) for p in Config.PERMUTATIONS}

        macro_times = pd.to_datetime(self.macro_df["timestamp_utc"], utc=True).tolist()

        rows = []
        trade_id = 0
        d = start
        while d < Config.RUN_DATE:
            if d.weekday() < 5:  # weekdays only
                n_trades_today = int(rng.integers(15, 40))
                for _ in range(n_trades_today):
                    hour = int(rng.choice(range(6, 20)))
                    minute = int(rng.integers(0, 60))
                    second = int(rng.integers(0, 60))
                    ts = datetime(d.year, d.month, d.day, hour, minute, second, tzinfo=timezone.utc)
                    account = int(rng.choice(self.accounts, p=[0.5, 0.3, 0.2]))
                    perm = str(rng.choice(Config.PERMUTATIONS))
                    direction = str(rng.choice(["LONG", "SHORT"]))
                    qty = int(rng.integers(1, 10))
                    price = round(float(rng.uniform(50, 500)), 2)

                    deltas = [abs((ts - mt).total_seconds()) / 60.0 for mt in macro_times]
                    min_dist = min(deltas) if deltas else 1e9
                    macro_effect = perm_macro_sensitivity[perm] * np.exp(-min_dist / 45.0)

                    base_edge = perm_hour_bias[perm][hour] + perm_weekday_bias[perm][d.weekday()]
                    noise = rng.normal(0, 3.0)
                    pnl = round((base_edge + macro_effect) * qty * 2 + noise, 2)

                    trade_id += 1
                    rows.append(dict(trade_id=trade_id, timestamp=ts, account=account,
                                      permutation=perm, direction=direction, quantity=qty,
                                      price=price, pnl=pnl))

                    # occasional duplicate fills within the 500ms window to exercise dedup
                    if rng.random() < 0.15:
                        dup_ts = ts + timedelta(milliseconds=int(rng.integers(1, 400)))
                        trade_id += 1
                        rows.append(dict(trade_id=trade_id, timestamp=dup_ts, account=account,
                                          permutation=perm, direction=direction, quantity=qty,
                                          price=price, pnl=pnl))
            d += timedelta(days=1)

        # low-activity "junk" account that account-level filtering should drop
        for _ in range(5):
            trade_id += 1
            rows.append(dict(
                trade_id=trade_id,
                timestamp=start + timedelta(days=int(rng.integers(0, self.lookback_days))),
                account=9999, permutation=str(rng.choice(Config.PERMUTATIONS)),
                direction="LONG", quantity=1, price=100.0, pnl=round(float(rng.normal(0, 2)), 2),
            ))

        return pd.DataFrame(rows)


# ==============================================================================
# STEP 2b/2c — Cleaning + Feature Engineering (with in-database join)
# ==============================================================================
class DataPreparation:
    """Deduplicates, filters, and joins trading logs against macro_events
    inside SQLite to build the feature table used for modeling."""

    def __init__(self, conn):
        self.conn = conn

    def run(self):
        raw = pd.read_sql("SELECT * FROM trading_logs_raw", self.conn)
        raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True, format="mixed")

        clean = self._dedup(raw)
        clean = self._filter_accounts(clean)
        clean.drop(columns=["timestamp"]).assign(
            timestamp=clean["timestamp"].astype(str)
        ).to_sql("trading_logs_clean", self.conn, if_exists="replace", index=False)
        self.conn.commit()

        featured = self._engineer_features(clean)
        featured.assign(trade_ts=featured["trade_ts"].astype(str)).to_sql(
            "trade_features", self.conn, if_exists="replace", index=False
        )
        self.conn.commit()

        print(f"[DataPreparation] {len(raw)} raw trades -> {len(clean)} after 500ms dedup "
              f"& account filtering -> {len(featured)} feature rows.")
        return featured

    # ---- 500ms deduplication -------------------------------------------------
    def _dedup(self, df):
        key_cols = ["account", "permutation", "direction", "quantity", "price"]
        df = df.sort_values(key_cols + ["timestamp"]).reset_index(drop=True)
        keep = np.ones(len(df), dtype=bool)
        last_key = None
        last_ts = None
        keys = df[key_cols].itertuples(index=False, name=None)
        timestamps = df["timestamp"].tolist()
        for i, (key, ts) in enumerate(zip(keys, timestamps)):
            if key == last_key and last_ts is not None and (ts - last_ts).total_seconds() * 1000 <= Config.DEDUP_WINDOW_MS:
                keep[i] = False
            else:
                last_ts = ts
            last_key = key
        deduped = df[keep].sort_values("timestamp").reset_index(drop=True)
        n_dropped = (~keep).sum()
        print(f"[DataPreparation] Dropped {n_dropped} duplicate fills within "
              f"{Config.DEDUP_WINDOW_MS}ms window.")
        return deduped

    # ---- account-level filtering ---------------------------------------------
    def _filter_accounts(self, df):
        counts = df.groupby("account").size()
        valid = counts[counts >= Config.MIN_TRADES_PER_ACCOUNT].index.tolist()
        dropped = sorted(set(df["account"].unique()) - set(valid))
        if dropped:
            print(f"[DataPreparation] Dropping low-activity accounts "
                  f"(< {Config.MIN_TRADES_PER_ACCOUNT} trades): {dropped}")
        return df[df["account"].isin(valid)].copy()

    # ---- in-database join with macro_events + feature engineering -----------
    def _engineer_features(self, clean_df):
        clean_df = clean_df.copy()
        clean_df["ts_iso"] = clean_df["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None).astype(str)
        clean_df[["trade_id", "ts_iso"]].to_sql("_ts_lookup", self.conn, if_exists="replace", index=False)

        macro = pd.read_sql("SELECT * FROM macro_events", self.conn)
        macro["ts_iso"] = pd.to_datetime(macro["timestamp_utc"], utc=True).dt.tz_localize(None).astype(str)
        macro[["event_name", "ts_iso", "actual", "forecast"]].to_sql(
            "_macro_lookup", self.conn, if_exists="replace", index=False
        )
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_macro_ts ON _macro_lookup(ts_iso)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_trade_ts ON _ts_lookup(ts_iso)")
        self.conn.commit()

        # Correlated-subquery SQL JOIN performed inside the SQLite database itself
        query = """
        SELECT
          t.trade_id,
          (SELECT m.ts_iso FROM _macro_lookup m
             WHERE m.ts_iso <= t.ts_iso ORDER BY m.ts_iso DESC LIMIT 1) AS last_event_ts,
          (SELECT m.event_name FROM _macro_lookup m
             WHERE m.ts_iso <= t.ts_iso ORDER BY m.ts_iso DESC LIMIT 1) AS last_event_name,
          (SELECT (m.actual - m.forecast) FROM _macro_lookup m
             WHERE m.ts_iso <= t.ts_iso ORDER BY m.ts_iso DESC LIMIT 1) AS last_event_surprise,
          (SELECT MIN(ABS(julianday(m.ts_iso) - julianday(t.ts_iso))) * 24 * 60
             FROM _macro_lookup m) AS minutes_to_nearest_event
        FROM _ts_lookup t
        """
        joined = pd.read_sql(query, self.conn)

        featured = clean_df.merge(joined, on="trade_id", how="left")
        featured["trade_ts"] = pd.to_datetime(featured["ts_iso"])
        last_event_ts_parsed = pd.to_datetime(featured["last_event_ts"])
        featured["hours_since_last_event"] = (
            (featured["trade_ts"] - last_event_ts_parsed).dt.total_seconds() / 3600.0
        )
        featured["hours_since_last_event"] = featured["hours_since_last_event"].fillna(999.0)
        featured["last_event_surprise"] = featured["last_event_surprise"].fillna(0.0)
        featured["weekday"] = featured["trade_ts"].dt.weekday
        featured["hour"] = featured["trade_ts"].dt.hour
        featured["is_near_macro_event"] = (featured["minutes_to_nearest_event"] <= 60).astype(int)

        self.conn.execute("DROP TABLE IF EXISTS _ts_lookup")
        self.conn.execute("DROP TABLE IF EXISTS _macro_lookup")
        self.conn.commit()

        keep_cols = ["trade_id", "trade_ts", "account", "permutation", "direction", "quantity",
                     "price", "pnl", "weekday", "hour", "last_event_name", "last_event_surprise",
                     "hours_since_last_event", "minutes_to_nearest_event", "is_near_macro_event"]
        return featured[keep_cols]


# ==============================================================================
# STEP 3a — Build (date, hour, permutation) modeling panel
# ==============================================================================
class FeatureMatrixBuilder:
    """Aggregates trade-level features into a per (date, hour, permutation)
    panel with strictly causal lag/rolling performance features."""

    def build(self, trade_features):
        df = trade_features.copy()
        df["date"] = df["trade_ts"].dt.date

        panel = df.groupby(["date", "hour", "weekday", "permutation"]).agg(
            pnl_sum=("pnl", "sum"),
            pnl_mean=("pnl", "mean"),
            trade_count=("pnl", "size"),
            win_rate=("pnl", lambda s: (s > 0).mean()),
            avg_minutes_to_event=("minutes_to_nearest_event", "mean"),
            avg_last_event_surprise=("last_event_surprise", "mean"),
            avg_hours_since_event=("hours_since_last_event", "mean"),
        ).reset_index()

        panel["date"] = pd.to_datetime(panel["date"])
        panel = panel.sort_values(["permutation", "hour", "date"])

        # causal (shift(1)) lag features — never look at the current/future slot
        panel["perm_hour_pnl_lag1"] = panel.groupby(["permutation", "hour"])["pnl_mean"].shift(1)
        panel["perm_hour_pnl_roll5"] = panel.groupby(["permutation", "hour"])["pnl_mean"] \
            .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
        panel["perm_pnl_roll5_allhours"] = panel.groupby(["permutation"])["pnl_mean"] \
            .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())

        panel = panel.dropna(subset=["perm_hour_pnl_lag1"]).reset_index(drop=True)
        return panel


# ==============================================================================
# STEP 3b — Walk-Forward Validation
# ==============================================================================
class WalkForwardValidator:
    """Train on a rolling window of TRAIN_WINDOW_DAYS, test on the next
    TEST_WINDOW_DAYS, slide forward STEP_DAYS at a time. No fold ever trains
    on data from its own (or a later) test period."""

    FEATURE_COLS = ["hour", "weekday", "avg_minutes_to_event", "avg_last_event_surprise",
                     "avg_hours_since_event", "trade_count", "perm_hour_pnl_lag1",
                     "perm_hour_pnl_roll5", "perm_pnl_roll5_allhours"]
    TARGET_COL = "pnl_mean"

    def __init__(self, train_days=30, test_days=7, step_days=7):
        self.train_days = train_days
        self.test_days = test_days
        self.step_days = step_days

    def run(self, panel):
        panel = panel.copy()
        panel["permutation_code"] = panel["permutation"].astype("category").cat.codes

        min_date, max_date = panel["date"].min(), panel["date"].max()
        train_start = min_date
        fold_id = 0
        fold_results, oos_rows = [], []
        last_model = None

        while True:
            train_end = train_start + pd.Timedelta(days=self.train_days)
            test_end = train_end + pd.Timedelta(days=self.test_days)
            if test_end > max_date + pd.Timedelta(days=1):
                break

            train_mask = (panel["date"] >= train_start) & (panel["date"] < train_end)
            test_mask = (panel["date"] >= train_end) & (panel["date"] < test_end)
            train_df, test_df = panel[train_mask], panel[test_mask]

            if len(train_df) < 30 or len(test_df) < 5:
                train_start += pd.Timedelta(days=self.step_days)
                continue

            X_train = train_df[self.FEATURE_COLS + ["permutation_code"]]
            y_train = train_df[self.TARGET_COL]
            X_test = test_df[self.FEATURE_COLS + ["permutation_code"]]
            y_test = test_df[self.TARGET_COL]

            model = lgb.LGBMRegressor(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                random_state=RANDOM_SEED, verbosity=-1,
            )
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            last_model = model

            mae = mean_absolute_error(y_test, preds)
            r2 = r2_score(y_test, preds) if y_test.nunique() > 1 else np.nan

            fold_results.append(dict(fold=fold_id, train_start=train_start, train_end=train_end,
                                      test_start=train_end, test_end=test_end,
                                      n_train=len(train_df), n_test=len(test_df),
                                      mae=mae, r2=r2))

            out = test_df[["date", "hour", "weekday", "permutation", "pnl_mean",
                            "win_rate", "trade_count"]].copy()
            out["predicted_pnl"] = preds
            out["fold"] = fold_id
            oos_rows.append(out)

            fold_id += 1
            train_start += pd.Timedelta(days=self.step_days)

        oos_df = pd.concat(oos_rows, ignore_index=True) if oos_rows else pd.DataFrame()
        folds_df = pd.DataFrame(fold_results)
        return folds_df, oos_df, last_model


# ==============================================================================
# STEP 4 — Matrix Output Generator
# ==============================================================================
class MatrixOutputGenerator:
    """Builds the hour x weekday recommendation heatmap and the model-vs-
    baseline out-of-sample equity curve from walk-forward OOS predictions."""

    WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    def __init__(self, oos_df, baseline_perm=None):
        self.oos_df = oos_df
        self.baseline_perm = baseline_perm or Config.PERMUTATIONS[0]

    def build_recommendation_matrix(self):
        agg = self.oos_df.groupby(["weekday", "hour", "permutation"])["predicted_pnl"] \
            .mean().reset_index()
        idx = agg.groupby(["weekday", "hour"])["predicted_pnl"].idxmax()
        best = agg.loc[idx].reset_index(drop=True)

        matrix_score = best.pivot(index="hour", columns="weekday", values="predicted_pnl")
        matrix_perm = best.pivot(index="hour", columns="weekday", values="permutation")
        matrix_score.columns = [self.WEEKDAY_NAMES[int(c)] for c in matrix_score.columns]
        matrix_perm.columns = [self.WEEKDAY_NAMES[int(c)] for c in matrix_perm.columns]
        return matrix_score, matrix_perm

    def plot_heatmap(self, matrix_score, matrix_perm, path):
        fig, ax = plt.subplots(figsize=(9, 7))
        im = ax.imshow(matrix_score.values, aspect="auto", cmap="RdYlGn")
        ax.set_xticks(range(len(matrix_score.columns)))
        ax.set_xticklabels(matrix_score.columns)
        ax.set_yticks(range(len(matrix_score.index)))
        ax.set_yticklabels(matrix_score.index)
        ax.set_xlabel("Day of Week")
        ax.set_ylabel("Hour of Day (UTC)")
        ax.set_title("Recommended Strategy Permutation per Hour / Weekday\n"
                      "(color = mean predicted OOS P&L, label = best permutation)")
        for i in range(matrix_score.shape[0]):
            for j in range(matrix_score.shape[1]):
                val = matrix_perm.values[i, j]
                if pd.notna(val):
                    ax.text(j, i, val.replace("PERM_", ""), ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, label="Predicted P&L")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def build_equity_curves(self):
        # Model-selected: per (date, hour) slot, realize the actual pnl_mean of
        # whichever permutation the model predicted best for that slot.
        best_pick = self.oos_df.loc[self.oos_df.groupby(["date", "hour"])["predicted_pnl"].idxmax()]
        model_curve = best_pick.sort_values(["date", "hour"]).groupby("date")["pnl_mean"].sum().cumsum()

        baseline = self.oos_df[self.oos_df["permutation"] == self.baseline_perm]
        baseline_curve = baseline.sort_values(["date", "hour"]).groupby("date")["pnl_mean"].sum().cumsum()

        # align indices for a clean plot
        all_dates = model_curve.index.union(baseline_curve.index)
        model_curve = model_curve.reindex(all_dates).ffill().fillna(0)
        baseline_curve = baseline_curve.reindex(all_dates).ffill().fillna(0)
        return model_curve, baseline_curve

    def plot_equity_curve(self, model_curve, baseline_curve, path):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(model_curve.index, model_curve.values, label="Model-Selected Portfolio", linewidth=2)
        ax.plot(baseline_curve.index, baseline_curve.values,
                 label=f"Baseline (always {self.baseline_perm})", linewidth=2, linestyle="--")
        ax.set_title("Out-of-Sample Equity Curve: Model-Selected vs Baseline")
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative P&L")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)


# ==============================================================================
# MAIN ORCHESTRATION
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="CrowdWisdomTrading quant intern pipeline")
    parser.add_argument("--trading-logs-csv", default=None,
                         help="Path to a real trading log CSV (optional; synthetic data used otherwise)")
    parser.add_argument("--apify-token", default=None,
                         help="Apify API token (optional; falls back to synthetic macro calendar)")
    args = parser.parse_args()

    if args.apify_token:
        Config.APIFY_TOKEN = args.apify_token

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    conn = sqlite3.connect(DB_PATH)

    print("=" * 78)
    print("STEP 1: Macroeconomic Event Ingestion (Apify)")
    print("=" * 78)
    macro_df = MacroEventIngestion(conn, Config.LOOKBACK_DAYS, Config.APIFY_TOKEN).run()

    print("\n" + "=" * 78)
    print("STEP 2: Trading Log Ingestion + Cleaning + Feature Engineering")
    print("=" * 78)
    TradingLogIngestion(conn, macro_df, Config.LOOKBACK_DAYS).run(args.trading_logs_csv)
    trade_features = DataPreparation(conn).run()

    print("\n" + "=" * 78)
    print("STEP 3: Model Training with Walk-Forward Validation")
    print("=" * 78)
    panel = FeatureMatrixBuilder().build(trade_features)
    panel.assign(date=panel["date"].astype(str)).to_sql(
        "model_panel", conn, if_exists="replace", index=False
    )

    folds_df, oos_df, _ = WalkForwardValidator(
        Config.TRAIN_WINDOW_DAYS, Config.TEST_WINDOW_DAYS, Config.STEP_DAYS
    ).run(panel)

    if folds_df.empty:
        print("[WalkForwardValidator] Not enough history for a single walk-forward fold. "
              "Increase LOOKBACK_DAYS or reduce TRAIN/TEST windows.")
        conn.close()
        sys.exit(1)

    oos_df.assign(date=oos_df["date"].astype(str)).to_sql(
        "oos_predictions", conn, if_exists="replace", index=False
    )
    folds_df.astype(str).to_sql("walk_forward_folds", conn, if_exists="replace", index=False)
    conn.commit()

    print(folds_df.drop(columns=["train_start", "train_end", "test_start", "test_end"])
          .assign(train_start=folds_df["train_start"].dt.date,
                  test_start=folds_df["test_start"].dt.date,
                  test_end=folds_df["test_end"].dt.date)
          .to_string(index=False))
    print(f"\nAvg OOS MAE across {len(folds_df)} folds: {folds_df['mae'].mean():.4f}")
    print(f"Avg OOS R^2 across {len(folds_df)} folds:  {folds_df['r2'].mean():.4f}")

    oos_table_path = os.path.join(OUTPUT_DIR, "out_of_sample_predictions.csv")
    oos_df.to_csv(oos_table_path, index=False)
    folds_df.to_csv(os.path.join(OUTPUT_DIR, "walk_forward_folds.csv"), index=False)
    print(f"\nOut-of-sample prediction table -> {oos_table_path}")

    print("\n" + "=" * 78)
    print("STEP 4: Matrix Output Generator")
    print("=" * 78)
    mog = MatrixOutputGenerator(oos_df, baseline_perm=Config.PERMUTATIONS[0])
    matrix_score, matrix_perm = mog.build_recommendation_matrix()
    matrix_perm.to_csv(os.path.join(OUTPUT_DIR, "recommended_permutation_matrix.csv"))
    matrix_score.to_csv(os.path.join(OUTPUT_DIR, "recommended_permutation_scores.csv"))
    mog.plot_heatmap(matrix_score, matrix_perm, os.path.join(OUTPUT_DIR, "strategy_heatmap.png"))

    model_curve, baseline_curve = mog.build_equity_curves()
    mog.plot_equity_curve(model_curve, baseline_curve, os.path.join(OUTPUT_DIR, "equity_curve.png"))

    outperf = model_curve.iloc[-1] - baseline_curve.iloc[-1]
    print(f"Recommendation matrix, heatmap and equity curve saved to '{OUTPUT_DIR}/'")
    print(f"\nModel-selected portfolio cumulative out-performance vs baseline: {outperf:.2f} P&L")

    conn.close()
    print(f"\nPipeline complete. SQLite database written to: {DB_PATH}")


if __name__ == "__main__":
    main()
