"""Генерация кандидатов (6 источников, топ-200) и расчёт 143 признаков для сплитов."""
import gc
import time
from pathlib import Path

import numpy as np
import polars as pl
from implicit.als import AlternatingLeastSquares
from implicit.nearest_neighbours import bm25_weight
from scipy.sparse import csr_matrix

from src.config import (
    CAT_PATH,
    DAY_US,
    HIST_PATH,
    HOUR_US,
    IALS_FACTORS,
    IALS_ITERS,
    SPLITS,
    WORK_DIR,
    make_con,
)


def add_query_group_features(df: pl.DataFrame) -> pl.DataFrame:
    """Относительные признаки кандидата внутри пула своего запроса (z-score, отступ от макс., перцентиль)."""
    cols = [
        "stage1_full_score",
        "stage1_base_score",
        "rev_score",
        "anchor_i2i_score",
        "u2i_score",
        "u2i_fav_msg_score",
        "u2u_score",
        "u2u_msg_score",
        "ials_score",
        "ials_udot",
        "ials_acos",
        "cand_msg_rate_7d",
        "trend_score",
        "views_24h",
        "msgs_6h",
    ]
    exprs = []
    for col in cols:
        exprs.extend([
            (
                (pl.col(col) - pl.col(col).mean().over("request_id"))
                / (pl.col(col).std().over("request_id").fill_null(0.0) + 1e-6)
            )
            .cast(pl.Float32)
            .alias(f"{col}_qz"),
            (pl.col(col) - pl.col(col).max().over("request_id"))
            .cast(pl.Float32)
            .alias(f"{col}_qdmax"),
            (
                pl.col(col).rank(method="average", descending=True).over("request_id")
                / pl.len().over("request_id")
            )
            .cast(pl.Float32)
            .alias(f"{col}_qrpct"),
        ])
    return df.with_columns(exprs)


def fit_microcat_ials(con, ui_all_p: str, reqs_df: pl.DataFrame, pm_set: set, reqs_path: str):
    """Обучает BM25 iALS отдельно по каждой микрокатегории и возвращает:
    - таблицу топ-70 iALS-кандидатов на запрос;
    - компактные словари факторов для расчёта скалярных/косинусных признаков на всех 200 кандидатах.
    """
    t0 = time.time()
    mc_list = sorted(reqs_df["microcat_id"].unique().to_list())
    ials_rows = []
    mc_factors = {}

    for mc in mc_list:
        sub_reqs = reqs_df.filter(pl.col("microcat_id") == mc)
        if len(sub_reqs) == 0:
            continue

        # В матрицу включаем и уже снятые объявления как мостики между пользователями,
        # но рекомендовать будем только активные (is_active = 1)
        ui_mc = pl.from_arrow(con.sql(f"""
        WITH raw AS (
            SELECT user_id, item_id, is_active, region_id, active_loc_id, w_ui
            FROM read_parquet('{ui_all_p}') WHERE microcat_id = {mc}
        ),
        icnt AS (SELECT item_id FROM raw GROUP BY 1 HAVING COUNT(*) >= 2),
        ucnt AS (
            SELECT user_id FROM raw GROUP BY 1 HAVING COUNT(*) >= 2
            UNION
            SELECT DISTINCT user_id FROM read_parquet('{reqs_path}') WHERE microcat_id = {mc}
        )
        SELECT r.* FROM raw r
        SEMI JOIN icnt i ON r.item_id = i.item_id
        SEMI JOIN ucnt u ON r.user_id = u.user_id
        """).to_arrow_table())
        if len(ui_mc) < 100:
            continue

        u_uniq = ui_mc["user_id"].unique().to_numpy()
        i_uniq = ui_mc["item_id"].unique().to_numpy()
        u_map = {int(u): idx for idx, u in enumerate(u_uniq)}
        i_map = {int(i): idx for idx, i in enumerate(i_uniq)}

        u_idx = np.fromiter((u_map[x] for x in ui_mc["user_id"].to_numpy()), dtype=np.int32, count=len(ui_mc))
        i_idx = np.fromiter((i_map[x] for x in ui_mc["item_id"].to_numpy()), dtype=np.int32, count=len(ui_mc))
        vals = ui_mc["w_ui"].to_numpy().astype(np.float32)

        mat = csr_matrix((vals, (u_idx, i_idx)), shape=(len(u_uniq), len(i_uniq)), dtype=np.float32)
        mat_w = bm25_weight(mat, K1=1.2, B=0.75).tocsr().astype(np.float32)

        model = AlternatingLeastSquares(
            factors=IALS_FACTORS,
            regularization=0.05,
            iterations=IALS_ITERS,
            num_threads=8,
            random_state=42,
        )
        model.fit(mat_w, show_progress=False)

        U_fac = model.user_factors.astype(np.float32)
        I_fac = model.item_factors.astype(np.float32)
        U_norm = U_fac / (np.linalg.norm(U_fac, axis=1, keepdims=True) + 1e-8)
        I_norm = I_fac / (np.linalg.norm(I_fac, axis=1, keepdims=True) + 1e-8)

        # Сохраняем факторы только для нужных пользователей и активных объявлений (экономит память)
        req_uids = set(sub_reqs["user_id"].to_list())
        u_sub_map = {}
        u_sub_list, un_sub_list = [], []
        for uid in req_uids:
            ui = u_map.get(uid, -1)
            if ui >= 0:
                u_sub_map[uid] = len(u_sub_list)
                u_sub_list.append(U_fac[ui])
                un_sub_list.append(U_norm[ui])
        U_sub = np.asarray(u_sub_list, dtype=np.float32) if u_sub_list else np.zeros((0, IALS_FACTORS), dtype=np.float32)
        Un_sub = np.asarray(un_sub_list, dtype=np.float32) if un_sub_list else np.zeros((0, IALS_FACTORS), dtype=np.float32)

        act_df = (
            ui_mc.filter(pl.col("is_active") == 1)
            .select(["region_id", "item_id", "active_loc_id"])
            .unique(subset=["item_id"])
        )
        act_iids = act_df["item_id"].to_numpy()
        act_orig_idx = np.fromiter((i_map[int(x)] for x in act_iids), dtype=np.int32, count=len(act_iids))
        i_sub_map = {int(iid): idx for idx, iid in enumerate(act_iids)}
        I_sub = I_fac[act_orig_idx]
        In_sub = I_norm[act_orig_idx]
        mc_factors[mc] = (u_sub_map, U_sub, Un_sub, i_sub_map, I_sub, In_sub)

        reg_items = {}
        for reg, grp in act_df.group_by("region_id"):
            iids = grp["item_id"].to_numpy()
            locs = grp["active_loc_id"].to_numpy()
            idxs = np.fromiter((i_sub_map[int(x)] for x in iids), dtype=np.int32, count=len(iids))
            reg_items[reg[0]] = (iids, locs, I_sub[idxs], In_sub[idxs])

        for reg_key, rgrp in sub_reqs.group_by("region_id"):
            r_id = reg_key[0]
            if r_id not in reg_items:
                continue
            c_iids, c_locs, V_reg, Vn_reg = reg_items[r_id]
            n_c = len(c_iids)
            top_k = min(80, n_c)

            rids = rgrp["request_id"].to_list()
            uids = rgrp["user_id"].to_list()
            aids = rgrp["anchor_item_id"].to_list()
            alocs = rgrp["anchor_location_id"].to_list()

            Q_u = np.zeros((len(rids), IALS_FACTORS), dtype=np.float32)
            Q_un = np.zeros((len(rids), IALS_FACTORS), dtype=np.float32)
            Q_a = np.zeros((len(rids), IALS_FACTORS), dtype=np.float32)
            for j, (uid, aid) in enumerate(zip(uids, aids)):
                ui = u_sub_map.get(uid, -1)
                ai = i_sub_map.get(aid, -1)
                if ui >= 0:
                    Q_u[j] = U_sub[ui]
                    Q_un[j] = Un_sub[ui]
                if ai >= 0:
                    Q_a[j] = In_sub[ai]

            scores = 0.50 * (Q_u @ V_reg.T) + 0.30 * (Q_un @ Vn_reg.T) + 0.35 * (Q_a @ Vn_reg.T)
            for j, (rid, uid, aid, aloc) in enumerate(zip(rids, uids, aids, alocs)):
                row = scores[j]
                if aloc is not None:
                    row = row + 0.08 * (c_locs == aloc)
                if n_c > top_k:
                    top_idx = np.argpartition(row, -top_k)[-top_k:]
                    top_idx = top_idx[np.argsort(-row[top_idx])]
                else:
                    top_idx = np.argsort(-row)
                rank = 0
                for idx_c in top_idx:
                    cid = int(c_iids[idx_c])
                    if cid == aid or (uid, cid) in pm_set:
                        continue
                    rank += 1
                    ials_rows.append((rid, cid, float(row[idx_c]), rank))
                    if rank >= 70:
                        break

        del ui_mc, mat, mat_w, model, U_fac, I_fac, U_norm, I_norm, reg_items
        gc.collect()

    ials_df = pl.DataFrame(
        ials_rows,
        schema={
            "request_id": pl.String,
            "cand_item_id": pl.Int32,
            "ials_score": pl.Float32,
            "ials_rank": pl.Int16,
        },
        orient="row",
    )
    print(f"  [iALS] готово за {time.time() - t0:.1f} с ({len(ials_df):,} кандидатов)", flush=True)
    return ials_df, mc_factors


def attach_dense_ials_features(df: pl.DataFrame, mc_factors: dict) -> pl.DataFrame:
    """Считает точные iALS-признаки (user-cand и anchor-cand) для всех кандидатов пула."""
    n = len(df)
    udot = np.zeros(n, dtype=np.float32)
    ucos = np.zeros(n, dtype=np.float32)
    adot = np.zeros(n, dtype=np.float32)
    acos = np.zeros(n, dtype=np.float32)

    mcs = df["microcat_id"].to_numpy()
    uids = df["user_id"].to_numpy()
    aids = df["anchor_item_id"].to_numpy()
    cids = df["cand_item_id"].to_numpy()

    for mc, (u_map, U_sub, Un_sub, i_map, I_sub, In_sub) in mc_factors.items():
        mask = np.flatnonzero(mcs == mc)
        if len(mask) == 0:
            continue
        u_idx = np.fromiter((u_map.get(int(x), -1) for x in uids[mask]), dtype=np.int32, count=len(mask))
        a_idx = np.fromiter((i_map.get(int(x), -1) for x in aids[mask]), dtype=np.int32, count=len(mask))
        c_idx = np.fromiter((i_map.get(int(x), -1) for x in cids[mask]), dtype=np.int32, count=len(mask))

        valid_uc = (u_idx >= 0) & (c_idx >= 0)
        if np.any(valid_uc):
            pos = mask[valid_uc]
            udot[pos] = np.einsum("ij,ij->i", U_sub[u_idx[valid_uc]], I_sub[c_idx[valid_uc]])
            ucos[pos] = np.einsum("ij,ij->i", Un_sub[u_idx[valid_uc]], In_sub[c_idx[valid_uc]])

        valid_ac = (a_idx >= 0) & (c_idx >= 0)
        if np.any(valid_ac):
            pos = mask[valid_ac]
            adot[pos] = np.einsum("ij,ij->i", I_sub[a_idx[valid_ac]], I_sub[c_idx[valid_ac]])
            acos[pos] = np.einsum("ij,ij->i", In_sub[a_idx[valid_ac]], In_sub[c_idx[valid_ac]])

    return df.with_columns([
        pl.Series("ials_udot", udot),
        pl.Series("ials_ucos", ucos),
        pl.Series("ials_adot", adot),
        pl.Series("ials_acos", acos),
    ])


def build_split_features(tag: str, t_cutoff_us: int, keep_only_pos_queries: bool, max_cands: int = 200) -> None:
    out_p = WORK_DIR / f"feats_{tag}.parquet"
    if out_p.exists():
        print(f"[features] {tag}: используем кэш ({out_p.name})", flush=True)
        return

    t0 = time.time()
    reqs_p = (WORK_DIR / f"split_{tag}_reqs.parquet").as_posix()
    truth_p = (WORK_DIR / f"split_{tag}_truth.parquet").as_posix()
    i2i_p = (WORK_DIR / f"i2i_{tag}.parquet").as_posix()
    ui_all_p = (WORK_DIR / f"ui_all_{tag}.parquet").as_posix()
    u2u_p = (WORK_DIR / f"u2u_{tag}.parquet").as_posix()

    con = make_con()

    # 1. История взаимодействий (активные + снятые объявления) для U2U CF и BM25 iALS
    if not Path(ui_all_p).exists():
        t1 = time.time()
        con.execute(f"""
        COPY (
            WITH cat AS (SELECT item_id, microcat_id, region_id, location_id FROM read_parquet('{CAT_PATH}')),
            agg AS (
                SELECT h.user_id, COALESCE(c.microcat_id, h.microcat_id) AS microcat_id,
                       COALESCE(c.region_id, h.region_id) AS region_id, c.location_id AS active_loc_id,
                       (CASE WHEN c.item_id IS NOT NULL THEN 1 ELSE 0 END)::TINYINT AS is_active,
                       h.item_id, MAX(h.event_time_offset_us) AS last_t,
                       MAX(CASE WHEN h.event_type='first_text_message' THEN 1 ELSE 0 END)::TINYINT AS has_msg,
                       MAX(CASE WHEN h.event_type='favorite' THEN 1 ELSE 0 END)::TINYINT AS has_fav,
                       COUNT(*) FILTER (WHERE h.event_type='view')::INT AS n_view
                FROM read_parquet('{HIST_PATH}') h LEFT JOIN cat c ON h.item_id = c.item_id
                WHERE h.event_time_offset_us <= {t_cutoff_us}
                GROUP BY 1, 2, 3, 4, 5, 6
            )
            SELECT user_id, microcat_id, region_id, active_loc_id, is_active, item_id, last_t, has_msg, has_fav,
                   ((CASE WHEN has_msg=1 THEN 6.0 WHEN has_fav=1 THEN 3.0 ELSE 1.0 END + 0.25*LN(1.0+n_view))
                    * EXP(-({t_cutoff_us} - last_t) / (14.0 * {DAY_US})))::FLOAT AS w_ui
            FROM agg WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL
            ORDER BY microcat_id, region_id, user_id
        ) TO '{ui_all_p}' (FORMAT PARQUET);
        """)
        print(f"  [{tag}] таблица ui_all готова ({time.time() - t1:.1f} с)", flush=True)

    # 2. User-to-User CF: ищем 60 похожих покупателей в бакете по общим товарам (включая снятые)
    if not Path(u2u_p).exists():
        t2 = time.time()
        con.execute(f"""
        COPY (
            WITH r AS (
                SELECT request_id, user_id, anchor_item_id, microcat_id, region_id, anchor_location_id
                FROM read_parquet('{reqs_p}')
            ),
            ui_all AS (SELECT * FROM read_parquet('{ui_all_p}')),
            target_u AS (
                SELECT * FROM (
                    SELECT r.request_id, r.user_id, r.anchor_item_id, r.microcat_id, r.region_id, r.anchor_location_id,
                           u.item_id, u.w_ui, ROW_NUMBER() OVER (PARTITION BY r.request_id ORDER BY u.last_t DESC) AS rn
                    FROM r JOIN ui_all u ON r.user_id=u.user_id AND r.microcat_id=u.microcat_id AND r.region_id=u.region_id
                ) WHERE rn <= 30
            ),
            bridge_items AS (SELECT DISTINCT item_id FROM target_u),
            -- Отсекаем слишком массовые объявления, которые дают шум вместо реального сходства вкусов
            item_deg AS (
                SELECT u.item_id, COUNT(*)::FLOAT AS deg
                FROM ui_all u SEMI JOIN bridge_items b ON u.item_id=b.item_id
                GROUP BY 1 HAVING COUNT(*) BETWEEN 2 AND 1500
            ),
            neighbors_raw AS (
                SELECT t.request_id, v.user_id AS nb_user_id, t.microcat_id, t.region_id,
                       t.anchor_item_id, t.anchor_location_id, t.user_id,
                       SUM(t.w_ui * v.w_ui / LN(2.0 + d.deg))::FLOAT AS u2u_sim
                FROM target_u t JOIN item_deg d ON t.item_id=d.item_id
                JOIN ui_all v ON t.item_id=v.item_id AND t.microcat_id=v.microcat_id AND t.region_id=v.region_id AND t.user_id!=v.user_id
                GROUP BY 1, 2, 3, 4, 5, 6, 7
            ),
            top_nb AS (
                SELECT * FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY request_id ORDER BY u2u_sim DESC) AS nb_rn FROM neighbors_raw)
                WHERE nb_rn <= 60
            ),
            past_msg AS (
                SELECT DISTINCT user_id, item_id FROM read_parquet('{HIST_PATH}')
                WHERE event_type='first_text_message' AND event_time_offset_us <= {t_cutoff_us}
                  AND user_id IN (SELECT DISTINCT user_id FROM r)
            ),
            cand_raw AS (
                SELECT nb.request_id, v.item_id AS cand_item_id,
                       SUM(nb.u2u_sim * v.w_ui * (CASE WHEN v.active_loc_id=nb.anchor_location_id THEN 1.5 ELSE 1.0 END))::FLOAT AS u2u_score,
                       SUM(CASE WHEN v.has_msg=1 THEN nb.u2u_sim ELSE 0.0 END)::FLOAT AS u2u_msg_score,
                       SUM(CASE WHEN v.has_fav=1 THEN nb.u2u_sim ELSE 0.0 END)::FLOAT AS u2u_fav_score,
                       COUNT(*)::FLOAT AS u2u_n_nb, MAX(nb.u2u_sim)::FLOAT AS u2u_max_nb_sim
                FROM top_nb nb
                JOIN ui_all v ON nb.nb_user_id=v.user_id AND nb.microcat_id=v.microcat_id AND nb.region_id=v.region_id AND v.is_active=1
                LEFT JOIN past_msg pm ON nb.user_id=pm.user_id AND v.item_id=pm.item_id
                WHERE v.item_id != nb.anchor_item_id AND pm.item_id IS NULL
                GROUP BY 1, 2
            )
            SELECT * FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY request_id ORDER BY u2u_score DESC)::SMALLINT AS u2u_rank FROM cand_raw)
            WHERE u2u_rank <= 100
        ) TO '{u2u_p}' (FORMAT PARQUET);
        """)
        print(f"  [{tag}] U2U CF готов ({time.time() - t2:.1f} с)", flush=True)

    # 3. BM25 iALS по микрокатегориям
    reqs_df = pl.read_parquet(reqs_p)
    pm_df = pl.from_arrow(con.sql(f"""
    SELECT DISTINCT user_id, item_id FROM read_parquet('{HIST_PATH}')
    WHERE event_type='first_text_message' AND event_time_offset_us <= {t_cutoff_us}
      AND user_id IN (SELECT DISTINCT user_id FROM read_parquet('{reqs_p}'))
    """).to_arrow_table())
    pm_set = set(zip(pm_df["user_id"].to_list(), pm_df["item_id"].to_list()))
    ials_cands_df, mc_factors = fit_microcat_ials(con, ui_all_p, reqs_df, pm_set, reqs_p)
    con.register("_ials_cands", ials_cands_df.to_arrow())

    # 4. Статистики товаров, локальные/свежие тренды и необрезанная история юзеров
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE _bucket_sizes AS
    SELECT microcat_id, region_id, LN(1.0 + COUNT(*))::FLOAT AS log_bucket_size
    FROM read_parquet('{CAT_PATH}') GROUP BY 1, 2;

    CREATE OR REPLACE TEMP TABLE _item_stats AS
    WITH agg AS (
        SELECT item_id,
               SUM(CASE WHEN event_type='view' AND event_time_offset_us > {t_cutoff_us - HOUR_US} THEN 1 ELSE 0 END)::FLOAT AS views_1h,
               SUM(CASE WHEN event_type='view' AND event_time_offset_us > {t_cutoff_us - 6*HOUR_US} THEN 1 ELSE 0 END)::FLOAT AS views_6h,
               SUM(CASE WHEN event_type='view' AND event_time_offset_us > {t_cutoff_us - DAY_US} THEN 1 ELSE 0 END)::FLOAT AS views_24h,
               SUM(CASE WHEN event_type='view' AND event_time_offset_us > {t_cutoff_us - 3*DAY_US} THEN 1 ELSE 0 END)::FLOAT AS views_72h,
               SUM(CASE WHEN event_type='view' AND event_time_offset_us > {t_cutoff_us - 7*DAY_US} THEN 1 ELSE 0 END)::FLOAT AS views_7d,
               SUM(CASE WHEN event_type='view' THEN 1 ELSE 0 END)::FLOAT AS views_28d,
               SUM(CASE WHEN event_type='favorite' AND event_time_offset_us > {t_cutoff_us - 6*HOUR_US} THEN 1 ELSE 0 END)::FLOAT AS favs_6h,
               SUM(CASE WHEN event_type='favorite' AND event_time_offset_us > {t_cutoff_us - DAY_US} THEN 1 ELSE 0 END)::FLOAT AS favs_24h,
               SUM(CASE WHEN event_type='favorite' AND event_time_offset_us > {t_cutoff_us - 3*DAY_US} THEN 1 ELSE 0 END)::FLOAT AS favs_72h,
               SUM(CASE WHEN event_type='favorite' AND event_time_offset_us > {t_cutoff_us - 7*DAY_US} THEN 1 ELSE 0 END)::FLOAT AS favs_7d,
               SUM(CASE WHEN event_type='favorite' THEN 1 ELSE 0 END)::FLOAT AS favs_28d,
               SUM(CASE WHEN event_type='first_text_message' AND event_time_offset_us > {t_cutoff_us - 6*HOUR_US} THEN 1 ELSE 0 END)::FLOAT AS msgs_6h,
               SUM(CASE WHEN event_type='first_text_message' AND event_time_offset_us > {t_cutoff_us - DAY_US} THEN 1 ELSE 0 END)::FLOAT AS msgs_24h,
               SUM(CASE WHEN event_type='first_text_message' AND event_time_offset_us > {t_cutoff_us - 3*DAY_US} THEN 1 ELSE 0 END)::FLOAT AS msgs_72h,
               SUM(CASE WHEN event_type='first_text_message' AND event_time_offset_us > {t_cutoff_us - 7*DAY_US} THEN 1 ELSE 0 END)::FLOAT AS msgs_7d,
               SUM(CASE WHEN event_type='first_text_message' THEN 1 ELSE 0 END)::FLOAT AS msgs_28d,
               MIN(event_time_offset_us) AS first_seen_t, MAX(event_time_offset_us) AS last_seen_t
        FROM read_parquet('{HIST_PATH}') WHERE event_time_offset_us <= {t_cutoff_us} GROUP BY item_id
    )
    SELECT a.item_id, c.microcat_id, c.region_id, c.location_id,
           a.views_1h, a.views_6h, a.views_24h, a.views_72h, a.views_7d, a.views_28d,
           a.favs_6h, a.favs_24h, a.favs_7d, a.favs_28d,
           a.msgs_6h, a.msgs_24h, a.msgs_7d, a.msgs_28d,
           a.first_seen_t, a.last_seen_t,
           (
               (10.0*a.msgs_6h + 4.0*a.favs_6h + 0.8*a.views_6h)
             + (6.0*a.msgs_24h + 2.5*a.favs_24h + 0.4*a.views_24h)
             + 0.35*(6.0*a.msgs_72h + 2.5*a.favs_72h + 0.4*a.views_72h)
             + 0.12*(6.0*a.msgs_7d  + 2.5*a.favs_7d  + 0.4*a.views_7d)
           )::FLOAT AS trend_score
    FROM agg a JOIN read_parquet('{CAT_PATH}') c ON a.item_id = c.item_id;

    CREATE OR REPLACE TEMP TABLE _loc_msgs_24h AS
    SELECT microcat_id, region_id, location_id, SUM(msgs_24h)::FLOAT AS loc_tot_msgs_24h
    FROM _item_stats GROUP BY 1, 2, 3;

    CREATE OR REPLACE TEMP TABLE _top_loc AS
    SELECT microcat_id, region_id, location_id, item_id, rn_loc FROM (
        SELECT microcat_id, region_id, location_id, item_id,
               ROW_NUMBER() OVER (PARTITION BY microcat_id, region_id, location_id ORDER BY trend_score DESC) AS rn_loc
        FROM _item_stats WHERE trend_score > 0
    ) WHERE rn_loc <= 45;

    CREATE OR REPLACE TEMP TABLE _top_fresh_loc AS
    SELECT microcat_id, region_id, location_id, item_id, rn_fresh FROM (
        SELECT microcat_id, region_id, location_id, item_id,
               ROW_NUMBER() OVER (PARTITION BY microcat_id, region_id, location_id ORDER BY trend_score DESC) AS rn_fresh
        FROM _item_stats WHERE first_seen_t > {t_cutoff_us - 2*DAY_US} AND trend_score > 0
    ) WHERE rn_fresh <= 25;

    CREATE OR REPLACE TEMP TABLE _top_reg AS
    SELECT microcat_id, region_id, item_id, rn_reg FROM (
        SELECT microcat_id, region_id, item_id,
               ROW_NUMBER() OVER (PARTITION BY microcat_id, region_id ORDER BY trend_score DESC) AS rn_reg
        FROM _item_stats WHERE trend_score > 0
    ) WHERE rn_reg <= 30;

    CREATE OR REPLACE TEMP TABLE _req_users_hist AS
    WITH r AS (SELECT * FROM read_parquet('{reqs_p}')),
    cat AS (SELECT item_id, microcat_id, region_id, location_id FROM read_parquet('{CAT_PATH}')),
    u_ev AS (
        SELECT h.user_id, h.item_id, h.event_type, h.event_time_offset_us, c.microcat_id, c.region_id, c.location_id
        FROM read_parquet('{HIST_PATH}') h JOIN cat c ON h.item_id = c.item_id
        WHERE h.event_time_offset_us <= {t_cutoff_us} AND h.user_id IN (SELECT DISTINCT user_id FROM r)
    ),
    agg AS (
        SELECT r.request_id, r.user_id, r.anchor_item_id, r.anchor_view_offset_us,
               r.microcat_id, r.region_id, r.anchor_location_id,
               h.item_id AS hist_item_id, h.location_id AS hist_loc_id,
               MAX(h.event_time_offset_us) AS last_t,
               COUNT(*) FILTER (WHERE h.event_type='view')::FLOAT AS n_view,
               COUNT(DISTINCT CAST(FLOOR(h.event_time_offset_us / {HOUR_US}.0) AS INT)) FILTER (WHERE h.event_type='view')::FLOAT AS u_distinct_hours_viewed,
               COUNT(DISTINCT CAST(FLOOR(h.event_time_offset_us / {DAY_US}.0) AS INT)) FILTER (WHERE h.event_type='view')::FLOAT AS u_distinct_days_viewed,
               MAX(CASE WHEN h.event_type='favorite' THEN 1 ELSE 0 END)::TINYINT AS has_fav,
               MAX(CASE WHEN h.event_type='first_text_message' THEN 1 ELSE 0 END)::TINYINT AS has_msg,
               MAX(CASE WHEN h.event_type='favorite' THEN h.event_time_offset_us ELSE NULL END) AS last_fav_t,
               MAX(CASE WHEN h.event_type='view' THEN h.event_time_offset_us ELSE NULL END) AS last_view_t
        FROM r JOIN u_ev h
          ON r.user_id=h.user_id AND r.microcat_id=h.microcat_id AND r.region_id=h.region_id
        GROUP BY 1, 2, 3, 4, 5, 6, 7, 8, 9
    )
    SELECT *,
           ROW_NUMBER() OVER (PARTITION BY request_id ORDER BY last_t DESC) AS rn_h,
           SUM(n_view) OVER (PARTITION BY request_id)::FLOAT AS u_bucket_views,
           COUNT(*) OVER (PARTITION BY request_id)::FLOAT AS u_bucket_items,
           SUM(has_fav) OVER (PARTITION BY request_id)::FLOAT AS u_bucket_favs
    FROM agg;

    CREATE OR REPLACE TEMP TABLE _user_loc_share AS
    SELECT request_id, hist_loc_id AS location_id, (COUNT(*)::FLOAT / MAX(u_bucket_items)::FLOAT)::FLOAT AS u_loc_share
    FROM _req_users_hist GROUP BY 1, 2;

    CREATE OR REPLACE TEMP TABLE _user_global_stats AS
    WITH r_u AS (SELECT DISTINCT user_id FROM read_parquet('{reqs_p}'))
    SELECT h.user_id,
           COUNT(*) FILTER (WHERE h.event_type='view')::FLOAT AS u_tot_views_28d,
           COUNT(*) FILTER (WHERE h.event_type='favorite')::FLOAT AS u_tot_favs_28d,
           COUNT(*) FILTER (WHERE h.event_type='first_text_message')::FLOAT AS u_tot_msgs_28d,
           ((COUNT(*) FILTER (WHERE h.event_type='first_text_message')+0.5)/(COUNT(*) FILTER (WHERE h.event_type='view')+20.0))::FLOAT AS u_tot_msg_rate
    FROM read_parquet('{HIST_PATH}') h SEMI JOIN r_u ON h.user_id=r_u.user_id
    WHERE h.event_time_offset_us <= {t_cutoff_us} GROUP BY 1;
    """)

    # 5. Объединение 6 источников, отсечение топ-200 кандидатов и расчёт всех признаков
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE _feats_raw AS
    WITH r AS (SELECT * FROM read_parquet('{reqs_p}')),
    truth_tbl AS (SELECT request_id, target_item_id, 1::TINYINT AS y FROM read_parquet('{truth_p}')),
    past_msg AS (
        SELECT DISTINCT user_id, item_id FROM read_parquet('{HIST_PATH}')
        WHERE event_type='first_text_message' AND event_time_offset_us <= {t_cutoff_us}
          AND user_id IN (SELECT DISTINCT user_id FROM r)
    ),
    s1_raw AS (
        SELECT h.request_id, h.hist_item_id AS cand_item_id,
               h.n_view::FLOAT AS u_view_cnt, h.has_fav::TINYINT AS u_fav,
               h.u_distinct_hours_viewed, h.u_distinct_days_viewed,
               h.last_t AS u_last_t, h.last_view_t AS u_last_view_t, h.last_fav_t AS u_last_fav_t,
               h.rn_h::SMALLINT AS u_recency_rank, (h.n_view::FLOAT/(h.u_bucket_views+1.0))::FLOAT AS u_view_share,
               ABS(h.anchor_view_offset_us - h.last_t)::FLOAT / {HOUR_US}.0 AS abs_dt_cand_to_anchor_h,
               ((CASE WHEN h.has_fav=1 THEN 3.5*EXP(-({t_cutoff_us}-h.last_fav_t)/{DAY_US}.0) ELSE 0.0 END)
                + (CASE WHEN h.last_view_t IS NOT NULL THEN 1.0*EXP(-({t_cutoff_us}-h.last_view_t)/{DAY_US}.0) ELSE 0.0 END)
                + 0.15*LN(1.0+h.n_view) + 0.35*GREATEST(0.0, h.u_distinct_hours_viewed - 1.0))::FLOAT AS rev_score,
               ROW_NUMBER() OVER (PARTITION BY h.request_id ORDER BY h.has_fav DESC, h.last_t DESC) AS rev_rank
        FROM _req_users_hist h WHERE h.hist_item_id != h.anchor_item_id AND h.has_msg = 0
    ),
    s1 AS (SELECT * FROM s1_raw WHERE rev_rank <= 60),
    s2 AS (
        SELECT r.request_id, i.dst_item_id AS cand_item_id,
               i.co_cnt::FLOAT AS anchor_co_cnt, i.sim_cos::FLOAT AS anchor_sim_cos,
               i.sim_sess::FLOAT AS anchor_sim_sess, i.sim_v2m::FLOAT AS anchor_sim_v2m,
               i.sim_cond::FLOAT AS anchor_sim_cond, i.sim_recent::FLOAT AS anchor_sim_recent,
               i.i2i_score::FLOAT AS anchor_i2i_score, i.i2i_rank::SMALLINT AS anchor_i2i_rank
        FROM r JOIN read_parquet('{i2i_p}') i ON r.anchor_item_id = i.src_item_id
        WHERE i.i2i_rank <= 110
    ),
    s3_raw AS (
        SELECT h.request_id, i.dst_item_id AS cand_item_id,
               SUM((CASE WHEN h.has_msg=1 THEN 5.0 WHEN h.has_fav=1 THEN 3.0 ELSE 1.0 END)
                   * EXP(-({t_cutoff_us}-h.last_t)/(2.0*{DAY_US}.0)) * i.i2i_score)::FLOAT AS u2i_score,
               MAX(i.i2i_score)::FLOAT AS u2i_max_sim, COUNT(*)::FLOAT AS u2i_hits,
               SUM(CASE WHEN h.has_msg=1 OR h.has_fav=1 THEN (CASE WHEN h.has_msg=1 THEN 5.0 ELSE 3.0 END)*i.i2i_score ELSE 0.0 END)::FLOAT AS u2i_fav_msg_score,
               MAX(CASE WHEN h.has_msg=1 OR h.has_fav=1 THEN i.i2i_score ELSE 0.0 END)::FLOAT AS u2i_fav_msg_max,
               SUM(CASE WHEN h.has_msg=1 THEN i.i2i_score ELSE 0.0 END)::FLOAT AS u2i_msg_only_score,
               MAX(CASE WHEN h.has_msg=1 THEN i.i2i_score ELSE 0.0 END)::FLOAT AS u2i_msg_only_max,
               SUM(CASE WHEN h.last_t > {t_cutoff_us - 6*HOUR_US} THEN i.i2i_score ELSE 0.0 END)::FLOAT AS u2i_recent_6h_score
        FROM _req_users_hist h JOIN read_parquet('{i2i_p}') i ON h.hist_item_id = i.src_item_id
        WHERE h.rn_h <= 20 AND h.hist_item_id != h.anchor_item_id AND i.i2i_rank <= 60
        GROUP BY 1, 2
    ),
    s3 AS (
        SELECT *, u2i_rank::SMALLINT AS u2i_rank_s
        FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY request_id ORDER BY u2i_score DESC) AS u2i_rank FROM s3_raw)
        WHERE u2i_rank <= 90
    ),
    s4_loc AS (SELECT r.request_id, tl.item_id AS cand_item_id, tl.rn_loc FROM r JOIN _top_loc tl ON r.microcat_id=tl.microcat_id AND r.region_id=tl.region_id AND r.anchor_location_id=tl.location_id),
    s4_fresh AS (SELECT r.request_id, tf.item_id AS cand_item_id, tf.rn_fresh FROM r JOIN _top_fresh_loc tf ON r.microcat_id=tf.microcat_id AND r.region_id=tf.region_id AND r.anchor_location_id=tf.location_id),
    s4_reg AS (SELECT r.request_id, tr.item_id AS cand_item_id, tr.rn_reg FROM r JOIN _top_reg tr ON r.microcat_id=tr.microcat_id AND r.region_id=tr.region_id),
    s5_u2u AS (SELECT * FROM read_parquet('{u2u_p}')),
    s6_ials AS (SELECT * FROM _ials_cands),
    all_pairs AS (
        SELECT request_id, cand_item_id FROM s1
        UNION SELECT request_id, cand_item_id FROM s2
        UNION SELECT request_id, cand_item_id FROM s3
        UNION SELECT request_id, cand_item_id FROM s4_loc
        UNION SELECT request_id, cand_item_id FROM s4_fresh
        UNION SELECT request_id, cand_item_id FROM s4_reg
        UNION SELECT request_id, cand_item_id FROM s5_u2u
        UNION SELECT request_id, cand_item_id FROM s6_ials
    ),
    u_bkt AS (
        SELECT request_id, MAX(u_bucket_views)::FLOAT AS u_bucket_views,
               MAX(u_bucket_items)::FLOAT AS u_bucket_items, MAX(u_bucket_favs)::FLOAT AS u_bucket_favs
        FROM _req_users_hist GROUP BY 1
    ),
    merged AS (
        SELECT
            p.request_id, r.user_id, r.anchor_item_id, p.cand_item_id, r.microcat_id, r.region_id,
            COALESCE(tt.y, 0)::TINYINT AS y,

            COALESCE(s1.rev_score, 0.0)::FLOAT AS rev_score, COALESCE(s1.rev_rank, 999)::FLOAT AS rev_rank,
            COALESCE(s2.anchor_i2i_score, 0.0)::FLOAT AS anchor_i2i_score, COALESCE(s2.anchor_i2i_rank, 999)::FLOAT AS anchor_i2i_rank,
            COALESCE(s3.u2i_score, 0.0)::FLOAT AS u2i_score, COALESCE(s3.u2i_rank_s, 999)::FLOAT AS u2i_rank,
            COALESCE(s4l.rn_loc, 999)::FLOAT AS trend_loc_rank, COALESCE(s4f.rn_fresh, 999)::FLOAT AS fresh_loc_rank,
            COALESCE(s4r.rn_reg, 999)::FLOAT AS trend_reg_rank,
            COALESCE(s5.u2u_score, 0.0)::FLOAT AS u2u_score, COALESCE(s5.u2u_msg_score, 0.0)::FLOAT AS u2u_msg_score,
            COALESCE(s5.u2u_fav_score, 0.0)::FLOAT AS u2u_fav_score, COALESCE(s5.u2u_n_nb, 0.0)::FLOAT AS u2u_n_nb,
            COALESCE(s5.u2u_max_nb_sim, 0.0)::FLOAT AS u2u_max_nb_sim, COALESCE(s5.u2u_rank, 999)::FLOAT AS u2u_rank,
            COALESCE(s6.ials_score, 0.0)::FLOAT AS ials_score, COALESCE(s6.ials_rank, 999)::FLOAT AS ials_rank,

            ((CASE WHEN s1.rev_rank IS NOT NULL THEN 2.5/(4.0+s1.rev_rank) + 0.18*LEAST(s1.rev_score,5.0) ELSE 0.0 END)
             + (CASE WHEN s2.anchor_i2i_rank IS NOT NULL THEN 1.4/(9.0+s2.anchor_i2i_rank) ELSE 0.0 END)
             + (CASE WHEN s3.u2i_rank_s IS NOT NULL THEN 1.35/(9.0+s3.u2i_rank_s) ELSE 0.0 END)
             + (CASE WHEN s4l.rn_loc IS NOT NULL THEN 0.35/(16.0+s4l.rn_loc) ELSE 0.0 END)
             + (CASE WHEN s4f.rn_fresh IS NOT NULL THEN 0.28/(18.0+s4f.rn_fresh) ELSE 0.0 END)
             + (CASE WHEN s4r.rn_reg IS NOT NULL THEN 0.16/(22.0+s4r.rn_reg) ELSE 0.0 END))::FLOAT AS stage1_base_score,

            ((CASE WHEN s1.rev_rank IS NOT NULL THEN 2.5/(4.0+s1.rev_rank) + 0.18*LEAST(s1.rev_score,5.0) ELSE 0.0 END)
             + (CASE WHEN s2.anchor_i2i_rank IS NOT NULL THEN 1.4/(9.0+s2.anchor_i2i_rank) ELSE 0.0 END)
             + (CASE WHEN s3.u2i_rank_s IS NOT NULL THEN 1.35/(9.0+s3.u2i_rank_s) ELSE 0.0 END)
             + (CASE WHEN s5.u2u_rank IS NOT NULL THEN 1.30/(9.0+s5.u2u_rank) ELSE 0.0 END)
             + (CASE WHEN s6.ials_rank IS NOT NULL THEN 0.75/(12.0+s6.ials_rank) ELSE 0.0 END)
             + (CASE WHEN s4l.rn_loc IS NOT NULL THEN 0.35/(16.0+s4l.rn_loc) ELSE 0.0 END)
             + (CASE WHEN s4f.rn_fresh IS NOT NULL THEN 0.28/(18.0+s4f.rn_fresh) ELSE 0.0 END)
             + (CASE WHEN s4r.rn_reg IS NOT NULL THEN 0.16/(22.0+s4r.rn_reg) ELSE 0.0 END))::FLOAT AS stage1_full_score,

            (CASE WHEN s1.cand_item_id IS NOT NULL THEN 1.0 ELSE 0.0 END)::FLOAT AS u_viewed,
            COALESCE(s1.u_view_cnt, 0.0)::FLOAT AS u_view_cnt, COALESCE(s1.u_fav, 0)::FLOAT AS u_fav,
            COALESCE(s1.u_distinct_hours_viewed, 0.0)::FLOAT AS u_distinct_hours_viewed,
            COALESCE(s1.u_distinct_days_viewed, 0.0)::FLOAT AS u_distinct_days_viewed,
            COALESCE(s1.abs_dt_cand_to_anchor_h, -1.0)::FLOAT AS abs_dt_cand_to_anchor_h,
            COALESCE(s1.u_view_share, 0.0)::FLOAT AS u_view_share, COALESCE(s1.u_recency_rank, 999)::FLOAT AS u_recency_rank,
            (CASE WHEN s1.u_last_view_t IS NOT NULL THEN ({t_cutoff_us}-s1.u_last_view_t)/{HOUR_US}.0 ELSE -1.0 END)::FLOAT AS hours_since_u_view,
            (CASE WHEN s1.u_last_fav_t IS NOT NULL THEN ({t_cutoff_us}-s1.u_last_fav_t)/{HOUR_US}.0 ELSE -1.0 END)::FLOAT AS hours_since_u_fav,
            (CASE WHEN s1.u_last_t IS NOT NULL THEN ({t_cutoff_us}-s1.u_last_t)/{HOUR_US}.0 ELSE -1.0 END)::FLOAT AS hours_since_u_any,
            (CASE WHEN s1.u_last_t IS NOT NULL AND s1.u_last_t > {t_cutoff_us - HOUR_US} THEN 1.0 ELSE 0.0 END)::FLOAT AS u_seen_1h,
            (CASE WHEN s1.u_last_t IS NOT NULL AND s1.u_last_t > {t_cutoff_us - 6*HOUR_US} THEN 1.0 ELSE 0.0 END)::FLOAT AS u_seen_6h,
            (CASE WHEN s1.u_last_fav_t IS NOT NULL AND s1.u_last_fav_t > {t_cutoff_us - 6*HOUR_US} THEN 1.0 ELSE 0.0 END)::FLOAT AS u_fav_6h,
            (CASE WHEN s1.u_last_fav_t IS NOT NULL AND s1.u_last_fav_t > {t_cutoff_us - DAY_US} THEN 1.0 ELSE 0.0 END)::FLOAT AS u_fav_24h,

            COALESCE(s2.anchor_co_cnt, 0.0)::FLOAT AS anchor_co_cnt, COALESCE(s2.anchor_sim_cos, 0.0)::FLOAT AS anchor_sim_cos,
            COALESCE(s2.anchor_sim_sess, 0.0)::FLOAT AS anchor_sim_sess, COALESCE(s2.anchor_sim_v2m, 0.0)::FLOAT AS anchor_sim_v2m,
            COALESCE(s2.anchor_sim_cond, 0.0)::FLOAT AS anchor_sim_cond, COALESCE(s2.anchor_sim_recent, 0.0)::FLOAT AS anchor_sim_recent,
            COALESCE(s3.u2i_max_sim, 0.0)::FLOAT AS u2i_max_sim, COALESCE(s3.u2i_hits, 0.0)::FLOAT AS u2i_hits,
            COALESCE(s3.u2i_fav_msg_score, 0.0)::FLOAT AS u2i_fav_msg_score, COALESCE(s3.u2i_fav_msg_max, 0.0)::FLOAT AS u2i_fav_msg_max,
            COALESCE(s3.u2i_msg_only_score, 0.0)::FLOAT AS u2i_msg_only_score, COALESCE(s3.u2i_msg_only_max, 0.0)::FLOAT AS u2i_msg_only_max,
            COALESCE(s3.u2i_recent_6h_score, 0.0)::FLOAT AS u2i_recent_6h_score,
            ((CASE WHEN s1.cand_item_id IS NOT NULL THEN 1 ELSE 0 END) + (CASE WHEN s2.cand_item_id IS NOT NULL THEN 1 ELSE 0 END)
             + (CASE WHEN s3.cand_item_id IS NOT NULL THEN 1 ELSE 0 END) + (CASE WHEN s5.cand_item_id IS NOT NULL THEN 1 ELSE 0 END)
             + (CASE WHEN s6.cand_item_id IS NOT NULL THEN 1 ELSE 0 END)
             + (CASE WHEN s4l.cand_item_id IS NOT NULL OR s4f.cand_item_id IS NOT NULL OR s4r.cand_item_id IS NOT NULL THEN 1 ELSE 0 END))::FLOAT AS n_sources,
            (CASE WHEN s2.cand_item_id IS NOT NULL AND s3.cand_item_id IS NOT NULL THEN 1.0 ELSE 0.0 END)::FLOAT AS both_anchor_and_u2i,
            (CASE WHEN s5.cand_item_id IS NOT NULL AND (s2.cand_item_id IS NOT NULL OR s3.cand_item_id IS NOT NULL) THEN 1.0 ELSE 0.0 END)::FLOAT AS both_u2u_and_i2i,

            COALESCE(ci.views_1h, 0.0)::FLOAT AS views_1h, COALESCE(ci.views_6h, 0.0)::FLOAT AS views_6h,
            COALESCE(ci.views_24h, 0.0)::FLOAT AS views_24h, COALESCE(ci.views_72h, 0.0)::FLOAT AS views_72h,
            COALESCE(ci.views_7d, 0.0)::FLOAT AS views_7d, COALESCE(ci.views_28d, 0.0)::FLOAT AS views_28d,
            COALESCE(ci.favs_6h, 0.0)::FLOAT AS favs_6h, COALESCE(ci.favs_24h, 0.0)::FLOAT AS favs_24h,
            COALESCE(ci.favs_7d, 0.0)::FLOAT AS favs_7d, COALESCE(ci.favs_28d, 0.0)::FLOAT AS favs_28d,
            COALESCE(ci.msgs_6h, 0.0)::FLOAT AS msgs_6h, COALESCE(ci.msgs_24h, 0.0)::FLOAT AS msgs_24h,
            COALESCE(ci.msgs_7d, 0.0)::FLOAT AS msgs_7d, COALESCE(ci.msgs_28d, 0.0)::FLOAT AS msgs_28d,
            COALESCE(ci.trend_score, 0.0)::FLOAT AS trend_score,
            ((COALESCE(ci.favs_28d,0.0)+1.0)/(COALESCE(ci.views_28d,0.0)+20.0))::FLOAT AS cand_fav_rate_28d,
            ((COALESCE(ci.msgs_28d,0.0)+0.5)/(COALESCE(ci.views_28d,0.0)+20.0))::FLOAT AS cand_msg_rate_28d,
            ((COALESCE(ci.msgs_7d,0.0)+0.5)/(COALESCE(ci.views_7d,0.0)+15.0))::FLOAT AS cand_msg_rate_7d,
            ((COALESCE(ci.msgs_24h,0.0)+0.3)/(COALESCE(ci.views_24h,0.0)+10.0))::FLOAT AS cand_msg_rate_24h,
            ((COALESCE(ci.msgs_28d,0.0)+0.5)/(COALESCE(ci.favs_28d,0.0)+5.0))::FLOAT AS cand_fav_to_msg,
            (COALESCE(ci.msgs_24h,0.0) / (COALESCE(lm.loc_tot_msgs_24h, 0.0) + 1.0))::FLOAT AS cand_loc_msg_share_24h,
            (CASE WHEN ci.first_seen_t IS NOT NULL THEN ({t_cutoff_us}-ci.first_seen_t)/{HOUR_US}.0 ELSE -1.0 END)::FLOAT AS item_age_hours,
            (CASE WHEN ci.last_seen_t IS NOT NULL THEN ({t_cutoff_us}-ci.last_seen_t)/{HOUR_US}.0 ELSE -1.0 END)::FLOAT AS hours_since_item_ev,
            (COALESCE(ci.views_24h,0.0)/(COALESCE(ci.views_7d,0.0)/7.0+1.0))::FLOAT AS vel_24h_7d,
            (COALESCE(ci.views_6h,0.0)/(COALESCE(ci.views_24h,0.0)/4.0+1.0))::FLOAT AS vel_6h_24h,

            (CASE WHEN ci.location_id = r.anchor_location_id THEN 1.0 ELSE 0.0 END)::FLOAT AS same_location,
            COALESCE(uls.u_loc_share, 0.0)::FLOAT AS u_loc_share,
            COALESCE(ai.views_7d, 0.0)::FLOAT AS anchor_views_7d, COALESCE(ai.msgs_7d, 0.0)::FLOAT AS anchor_msgs_7d,
            ((COALESCE(ai.msgs_7d,0.0)+0.5)/(COALESCE(ai.views_7d,0.0)+15.0))::FLOAT AS anchor_msg_rate_7d,
            (CASE WHEN ai.first_seen_t IS NOT NULL THEN ({t_cutoff_us}-ai.first_seen_t)/{HOUR_US}.0 ELSE -1.0 END)::FLOAT AS anchor_age_hours,
            ((COALESCE(ci.views_7d,0.0)+1.0)/(COALESCE(ai.views_7d,0.0)+1.0))::FLOAT AS cand_vs_anchor_views,
            (((COALESCE(ci.msgs_7d,0.0)+0.5)/(COALESCE(ci.views_7d,0.0)+15.0)) - ((COALESCE(ai.msgs_7d,0.0)+0.5)/(COALESCE(ai.views_7d,0.0)+15.0)))::FLOAT AS cand_vs_anchor_cr_diff,
            COALESCE(ugs.u_tot_views_28d, 0.0)::FLOAT AS u_tot_views_28d, COALESCE(ugs.u_tot_favs_28d, 0.0)::FLOAT AS u_tot_favs_28d,
            COALESCE(ugs.u_tot_msgs_28d, 0.0)::FLOAT AS u_tot_msgs_28d, COALESCE(ugs.u_tot_msg_rate, 0.0)::FLOAT AS u_tot_msg_rate,
            COALESCE(ubs.u_bucket_views, 0.0)::FLOAT AS u_bucket_views, COALESCE(ubs.u_bucket_items, 0.0)::FLOAT AS u_bucket_items,
            COALESCE(ubs.u_bucket_favs, 0.0)::FLOAT AS u_bucket_favs,
            (({t_cutoff_us}-r.anchor_view_offset_us)/{HOUR_US}.0)::FLOAT AS anchor_hours_before_cutoff,
            COALESCE(bs.log_bucket_size, 0.0)::FLOAT AS log_bucket_size
        FROM all_pairs p JOIN r ON p.request_id=r.request_id
        LEFT JOIN past_msg pm ON r.user_id=pm.user_id AND p.cand_item_id=pm.item_id
        LEFT JOIN truth_tbl tt ON p.request_id=tt.request_id AND p.cand_item_id=tt.target_item_id
        LEFT JOIN s1 ON p.request_id=s1.request_id AND p.cand_item_id=s1.cand_item_id
        LEFT JOIN s2 ON p.request_id=s2.request_id AND p.cand_item_id=s2.cand_item_id
        LEFT JOIN s3 ON p.request_id=s3.request_id AND p.cand_item_id=s3.cand_item_id
        LEFT JOIN s4_loc s4l ON p.request_id=s4l.request_id AND p.cand_item_id=s4l.cand_item_id
        LEFT JOIN s4_fresh s4f ON p.request_id=s4f.request_id AND p.cand_item_id=s4f.cand_item_id
        LEFT JOIN s4_reg s4r ON p.request_id=s4r.request_id AND p.cand_item_id=s4r.cand_item_id
        LEFT JOIN s5_u2u s5 ON p.request_id=s5.request_id AND p.cand_item_id=s5.cand_item_id
        LEFT JOIN s6_ials s6 ON p.request_id=s6.request_id AND p.cand_item_id=s6.cand_item_id
        LEFT JOIN _item_stats ci ON p.cand_item_id=ci.item_id
        LEFT JOIN _item_stats ai ON r.anchor_item_id=ai.item_id
        LEFT JOIN _loc_msgs_24h lm ON ci.microcat_id=lm.microcat_id AND ci.region_id=lm.region_id AND ci.location_id=lm.location_id
        LEFT JOIN _user_loc_share uls ON p.request_id=uls.request_id AND ci.location_id=uls.location_id
        LEFT JOIN _user_global_stats ugs ON r.user_id=ugs.user_id
        LEFT JOIN u_bkt ubs ON p.request_id=ubs.request_id
        LEFT JOIN _bucket_sizes bs ON r.microcat_id=bs.microcat_id AND r.region_id=bs.region_id
        WHERE p.cand_item_id != r.anchor_item_id AND pm.item_id IS NULL
    ),
    top_k AS (
        SELECT *, ROW_NUMBER() OVER (PARTITION BY request_id ORDER BY stage1_full_score DESC) AS stage1_rank
        FROM merged
    )
    SELECT * FROM top_k WHERE stage1_rank <= {max_cands};
    """)

    if keep_only_pos_queries:
        con.execute("""
        CREATE OR REPLACE TEMP TABLE _feats_out AS
        SELECT f.* FROM _feats_raw f
        SEMI JOIN (SELECT request_id FROM _feats_raw GROUP BY 1 HAVING MAX(y) = 1) pq
          ON f.request_id = pq.request_id;
        """)
        tbl = "_feats_out"
    else:
        tbl = "_feats_raw"

    df = pl.from_arrow(con.sql(f"SELECT * FROM {tbl}").to_arrow_table())
    con.close()

    df = attach_dense_ials_features(df, mc_factors)
    df = add_query_group_features(df)
    df.write_parquet(out_p)
    print(
        f"[features] {tag}: {len(df):,} строк, {df['request_id'].n_unique():,} запросов, "
        f"{int(df['y'].sum()):,} позитивов ({time.time() - t0:.1f} с)",
        flush=True,
    )
    del df, mc_factors, ials_cands_df
    gc.collect()


def run() -> None:
    for tag, t_cut in SPLITS:
        build_split_features(tag, t_cut, keep_only_pos_queries=(tag != "val"), max_cands=200)


if __name__ == "__main__":
    run()
