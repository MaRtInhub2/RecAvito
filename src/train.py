"""Обучение финального ансамбля из 3 GBDT-моделей (LGB binary + XGB rank:ndcg + XGB binary)."""
import gc
import json
import time

import lightgbm as lgb
import numpy as np
import polars as pl
import xgboost as xgb

from src.config import (
    DATA_DIR,
    MODELS_DIR,
    WORK_DIR,
    ensure_dirs,
    eval_scores_df,
    zscore_per_query,
)

# Веса бленда в шкале raw log-odds (подобраны на валидации val: lgb_bin, xgb_rank, xgb_bin)
BLEND_WEIGHTS = [0.365, 0.287, 0.348]


def run() -> None:
    ensure_dirs()
    t0 = time.time()

    val_truth_df = pl.read_parquet(WORK_DIR / "split_val_truth.parquet")
    truth_dict = {}
    for rid, tid in zip(val_truth_df["request_id"].to_list(), val_truth_df["target_item_id"].to_list()):
        truth_dict.setdefault(rid, set()).add(tid)

    # Кодируем microcat_id и region_id в плотные индексы по каталогу
    cat_df = pl.read_parquet(DATA_DIR / "catalog.parquet", columns=["microcat_id", "region_id"])
    mc_map = {int(v): i for i, v in enumerate(sorted(cat_df["microcat_id"].drop_nulls().unique().to_list()))}
    reg_map = {int(v): i for i, v in enumerate(sorted(cat_df["region_id"].drop_nulls().unique().to_list()))}
    del cat_df
    gc.collect()

    def encode(df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns([
            pl.col("microcat_id").replace_strict(mc_map, default=-1).cast(pl.Int32).alias("microcat_idx"),
            pl.col("region_id").replace_strict(reg_map, default=-1).cast(pl.Int32).alias("region_idx"),
        ])

    df_tr = encode(
        pl.concat([pl.read_parquet(WORK_DIR / f"feats_{t}.parquet") for t in ("tr1", "tr2", "tr3")], how="vertical")
        .sort(["request_id", "stage1_rank"])
    )
    df_val = encode(pl.read_parquet(WORK_DIR / "feats_val.parquet").sort(["request_id", "stage1_rank"]))

    drop_cols = {
        "request_id", "user_id", "anchor_item_id", "cand_item_id",
        "y", "microcat_id", "region_id", "stage1_rank",
    }
    feat_cols = [c for c in df_tr.columns if c not in drop_cols]
    cat_cols = ["microcat_idx", "region_idx"]
    cat_idx = [feat_cols.index(c) for c in cat_cols]

    print(
        f"[train] train={len(df_tr):,} строк ({df_tr['request_id'].n_unique():,} запросов, {int(df_tr['y'].sum()):,} позитивов) | "
        f"val={len(df_val):,} строк | признаков={len(feat_cols)}",
        flush=True,
    )

    X_tr = df_tr.select(feat_cols).to_numpy().astype(np.float32)
    y_tr = df_tr["y"].to_numpy().astype(np.int32)
    tr_rids = df_tr["request_id"].to_numpy()
    tr_groups = np.diff(np.concatenate([[0], np.flatnonzero(tr_rids[1:] != tr_rids[:-1]) + 1, [len(tr_rids)]]))

    df_val_ids = df_val.select(["request_id", "cand_item_id"])
    X_val = df_val.select(feat_cols).to_numpy().astype(np.float32)
    val_rids = df_val["request_id"].to_numpy()
    _, s1_ndcg = eval_scores_df(df_val_ids, df_val["stage1_full_score"].to_numpy(), truth_dict, k=10)
    print(f"[train] Стадия 1 (6 источников) VAL NDCG@10 = {s1_ndcg:.5f}", flush=True)

    # Для ранней остановки берём подмножество val-запросов, где цель попала в пул кандидатов;
    # итоговые метрики при этом честно считаются по ВСЕМ 9 711 запросам валидации.
    pos_rids = df_val.group_by("request_id").agg(pl.col("y").max().alias("m")).filter(pl.col("m") == 1).select("request_id")
    df_vp = df_val.join(pos_rids, on="request_id", how="semi").sort(["request_id", "stage1_rank"])
    X_vp = df_vp.select(feat_cols).to_numpy().astype(np.float32)
    y_vp = df_vp["y"].to_numpy().astype(np.int32)
    vp_rids = df_vp["request_id"].to_numpy()
    vp_groups = np.diff(np.concatenate([[0], np.flatnonzero(vp_rids[1:] != vp_rids[:-1]) + 1, [len(vp_rids)]]))
    del df_tr, df_vp, df_val
    gc.collect()

    # 1. LightGBM binary (логит-шкала через raw_score=True)
    t1 = time.time()
    ds_tr = lgb.Dataset(X_tr, label=y_tr, feature_name=feat_cols, categorical_feature=cat_idx, free_raw_data=False)
    ds_vp = lgb.Dataset(X_vp, label=y_vp, reference=ds_tr, feature_name=feat_cols, categorical_feature=cat_idx, free_raw_data=False)
    m_lgb_bin = lgb.train(
        {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.04,
            "num_leaves": 63,
            "min_child_samples": 100,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.65,
            "reg_alpha": 1.5,
            "reg_lambda": 6.0,
            "n_jobs": 8,
            "verbose": -1,
            "random_state": 101,
        },
        ds_tr,
        num_boost_round=2000,
        valid_sets=[ds_vp],
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    p_lgb_bin = m_lgb_bin.predict(X_val, num_iteration=m_lgb_bin.best_iteration, raw_score=True)
    _, n_lgb_bin = eval_scores_df(df_val_ids, p_lgb_bin, truth_dict, k=10)
    print(f"[1/3] LightGBM binary (trees={m_lgb_bin.best_iteration}, {time.time() - t1:.1f} с) -> VAL NDCG@10 = {n_lgb_bin:.5f}", flush=True)
    del ds_tr, ds_vp
    gc.collect()

    # 2. XGBoost rank:ndcg
    t2 = time.time()
    dtr_r = xgb.DMatrix(X_tr, label=y_tr)
    dtr_r.set_group(tr_groups)
    dvp_r = xgb.DMatrix(X_vp, label=y_vp)
    dvp_r.set_group(vp_groups)
    dval = xgb.DMatrix(X_val)

    m_xgb_rank = xgb.train(
        {
            "objective": "rank:ndcg",
            "eval_metric": "ndcg@10",
            "tree_method": "hist",
            "max_depth": 6,
            "max_bin": 128,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.65,
            "min_child_weight": 50,
            "reg_alpha": 1.5,
            "reg_lambda": 8.0,
            "nthread": 8,
            "seed": 42,
        },
        dtr_r,
        num_boost_round=1500,
        evals=[(dvp_r, "val")],
        early_stopping_rounds=80,
        verbose_eval=False,
    )
    p_xgb_rank = m_xgb_rank.predict(dval, iteration_range=(0, m_xgb_rank.best_iteration + 1))
    _, n_xgb_rank = eval_scores_df(df_val_ids, p_xgb_rank, truth_dict, k=10)
    print(f"[2/3] XGBoost rank:ndcg (trees={m_xgb_rank.best_iteration + 1}, {time.time() - t2:.1f} с) -> VAL NDCG@10 = {n_xgb_rank:.5f}", flush=True)
    del dtr_r, dvp_r
    gc.collect()

    # 3. XGBoost binary:logistic (логит-шкала через output_margin=True)
    t3 = time.time()
    dtr_b = xgb.DMatrix(X_tr, label=y_tr)
    dvp_b = xgb.DMatrix(X_vp, label=y_vp)
    m_xgb_bin = xgb.train(
        {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "max_depth": 6,
            "max_bin": 128,
            "learning_rate": 0.04,
            "subsample": 0.8,
            "colsample_bytree": 0.65,
            "min_child_weight": 80,
            "reg_alpha": 1.5,
            "reg_lambda": 8.0,
            "nthread": 8,
            "seed": 101,
        },
        dtr_b,
        num_boost_round=1800,
        evals=[(dvp_b, "val")],
        early_stopping_rounds=80,
        verbose_eval=False,
    )
    p_xgb_bin = m_xgb_bin.predict(dval, iteration_range=(0, m_xgb_bin.best_iteration + 1), output_margin=True)
    _, n_xgb_bin = eval_scores_df(df_val_ids, p_xgb_bin, truth_dict, k=10)
    print(f"[3/3] XGBoost binary (trees={m_xgb_bin.best_iteration + 1}, {time.time() - t3:.1f} с) -> VAL NDCG@10 = {n_xgb_bin:.5f}", flush=True)
    del dtr_b, dvp_b, dval, X_tr, y_tr, X_vp, y_vp
    gc.collect()

    # Блендинг в шкале raw log-odds (сигмоида сжимает хвосты и ухудшает ранжирование при z-score)
    w_lgb, w_xr, w_xb = BLEND_WEIGHTS
    blend = (
        w_lgb * zscore_per_query(val_rids, p_lgb_bin)
        + w_xr * zscore_per_query(val_rids, p_xgb_rank)
        + w_xb * zscore_per_query(val_rids, p_xgb_bin)
    )
    _, n_ens = eval_scores_df(df_val_ids, blend, truth_dict, k=10)
    print(f"[train] Ансамбль (веса {BLEND_WEIGHTS}) -> VAL NDCG@10 = {n_ens:.5f}", flush=True)

    m_lgb_bin.save_model(str(MODELS_DIR / "lgb_bin.txt"))
    m_xgb_rank.save_model(str(MODELS_DIR / "xgb_rank.ubj"))
    m_xgb_bin.save_model(str(MODELS_DIR / "xgb_bin.ubj"))

    imp = sorted(
        zip(feat_cols, m_lgb_bin.feature_importance(importance_type="gain")),
        key=lambda x: -x[1],
    )
    meta = {
        "feat_cols": feat_cols,
        "cat_cols": cat_cols,
        "mc_map": mc_map,
        "reg_map": reg_map,
        "blend_weights": BLEND_WEIGHTS,
        "val_metrics": {
            "stage1_ndcg10": s1_ndcg,
            "lgb_bin": n_lgb_bin,
            "xgb_rank": n_xgb_rank,
            "xgb_bin": n_xgb_bin,
            "ensemble": n_ens,
        },
        "best_iters": {
            "lgb_bin": int(m_lgb_bin.best_iteration),
            "xgb_rank": int(m_xgb_rank.best_iteration + 1),
            "xgb_bin": int(m_xgb_bin.best_iteration + 1),
        },
        "top20_features": [(f, round(float(v), 1)) for f, v in imp[:20]],
    }
    (MODELS_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[train] Модели и meta.json сохранены за {time.time() - t0:.1f} с", flush=True)


if __name__ == "__main__":
    run()
