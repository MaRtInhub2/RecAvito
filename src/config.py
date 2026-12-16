"""Общие пути, константы, подключение к DuckDB и расчёт метрик."""
from pathlib import Path
import duckdb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
WORK_DIR = ROOT / "work"
MODELS_DIR = ROOT / "models"
ANSWER_PATH = ROOT / "answer.csv"

CAT_PATH = (DATA_DIR / "catalog.parquet").as_posix()
HIST_PATH = (DATA_DIR / "history.parquet").as_posix()
REQ_PATH = (DATA_DIR / "requests.parquet").as_posix()
REQE_PATH = (
    (DATA_DIR / "requests_extra.parquet").as_posix()
    if (DATA_DIR / "requests_extra.parquet").exists()
    else REQ_PATH
)

HOUR_US = 3_600_000_000
DAY_US = 24 * HOUR_US

# Параметры iALS (обучается отдельно по каждой микрокатегории)
IALS_FACTORS = 48
IALS_ITERS = 8

# Скользящие временные срезы: val на последних сутках, обучение на 3 предыдущих окнах
SPLITS = [
    ("val", -24 * HOUR_US),
    ("tr1", -48 * HOUR_US),
    ("tr2", -72 * HOUR_US),
    ("tr3", -96 * HOUR_US),
]


def ensure_dirs() -> None:
    for path in (WORK_DIR, WORK_DIR / "duckdb_tmp", WORK_DIR / "test_i2i_mc", MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def make_con(mem_limit: str = "6GB", threads: int = 4) -> duckdb.DuckDBPyConnection:
    """Подключение к DuckDB с ограничением по памяти (чтобы укладываться в 15 ГБ RAM)."""
    ensure_dirs()
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{mem_limit}'")
    con.execute(f"SET threads = {threads}")
    # Отключаем сохранение порядка строк в оконных функциях, иначе большие джойны упираются в память
    con.execute("SET preserve_insertion_order = false")
    con.execute(f"SET temp_directory = '{(WORK_DIR / 'duckdb_tmp').as_posix()}'")
    return con


_DISCOUNTS = 1.0 / np.log2(np.arange(2, 1002, dtype=np.float64))
_IDCG_PREFIX = np.cumsum(_DISCOUNTS)


def recall_at_k(preds, truth_set: set, k: int = 100) -> float:
    if not truth_set:
        return 0.0
    seen = set()
    hits = 0
    for item in preds:
        if item in seen:
            continue
        seen.add(item)
        if item in truth_set:
            hits += 1
        if len(seen) >= k:
            break
    return hits / len(truth_set)


def ndcg_at_k(preds, truth_set: set, k: int = 10) -> float:
    if not truth_set:
        return 0.0
    seen = set()
    dcg = 0.0
    pos = 0
    for item in preds:
        if item in seen:
            continue
        seen.add(item)
        if item in truth_set:
            dcg += _DISCOUNTS[pos]
        pos += 1
        if pos >= k:
            break
    return dcg / _IDCG_PREFIX[min(k, len(truth_set)) - 1]


def evaluate_predictions(preds_dict: dict, truth_dict: dict, k: int = 10) -> tuple[float, float]:
    recs, ndcgs = [], []
    for rid, tset in truth_dict.items():
        if not tset:
            continue
        p = preds_dict.get(rid, ())
        recs.append(recall_at_k(p, tset, k=k))
        ndcgs.append(ndcg_at_k(p, tset, k=k))
    return float(np.mean(recs)), float(np.mean(ndcgs))


def eval_scores_df(
    df_ids: pl.DataFrame,
    scores: np.ndarray,
    truth_dict: dict,
    k: int = 10,
) -> tuple[float, float]:
    ordered = (
        df_ids.with_columns(pl.Series("_s", scores))
        .sort(["request_id", "_s"], descending=[False, True])
        .group_by("request_id", maintain_order=False)
        .agg(pl.col("cand_item_id").head(k))
    )
    preds = dict(zip(ordered["request_id"].to_list(), ordered["cand_item_id"].to_list()))
    return evaluate_predictions(preds, truth_dict, k=k)


def zscore_per_query(req_ids: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Нормализация скоров внутри каждого запроса перед блендингом моделей."""
    return (
        pl.DataFrame({"r": req_ids, "s": scores.astype(np.float64)})
        .select(
            (
                (pl.col("s") - pl.col("s").mean().over("r"))
                / (pl.col("s").std().over("r").fill_null(0.0) + 1e-6)
            )
            .fill_nan(0.0)
            .alias("z")
        )["z"]
        .to_numpy()
    )
