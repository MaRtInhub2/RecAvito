"""Инференс на полной 28-дневной истории (T=0), генерация и проверка answer.csv."""
import gc
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import xgboost as xgb

from src.config import (
    ANSWER_PATH,
    CAT_PATH,
    DATA_DIR,
    DAY_US,
    HIST_PATH,
    HOUR_US,
    MODELS_DIR,
    REQE_PATH,
    REQ_PATH,
    WORK_DIR,
    ensure_dirs,
    make_con,
    zscore_per_query,
)
from src.features import (
    add_query_group_features,
    attach_dense_ials_features,
    fit_microcat_ials,
)


def precompute_test_tables() -> None:
    """Считает 28-дневные глобальные таблицы и шардированный по микрокатегориям i2i-граф."""
    ensure_dirs()
    t0 = time.time()
    con = make_con()

    test_reqs_p = (WORK_DIR / "test_reqs.parquet").as_posix()
    test_bkt_sizes_p = (WORK_DIR / "test_bucket_sizes.parquet").as_posix()
    test_cat_fb_p = (WORK_DIR / "test_catalog_fallback.parquet").as_posix()
    test_ugs_p = (WORK_DIR / "test_user_global_stats.parquet").as_posix()
    test_past_msg_p = (WORK_DIR / "test_past_msg.parquet").as_posix()
    test_uhist_p = (WORK_DIR / "test_req_users_hist.parquet").as_posix()

    if not Path(test_reqs_p).exists():
        con.execute(f"""
        COPY (
            SELECT r.request_id, r.user_id, r.anchor_item_id, r.anchor_view_offset_us,
                   c.microcat_id, c.region_id, c.location_id AS anchor_location_id
            FROM read_parquet('{REQE_PATH}') r
            JOIN read_parquet('{CAT_PATH}') c ON r.anchor_item_id = c.item_id
        ) TO '{test_reqs_p}' (FORMAT PARQUET);
        """)

    if not Path(test_bkt_sizes_p).exists():
        con.execute(f"""
        COPY (
            SELECT microcat_id, region_id, LN(1.0 + COUNT(*))::FLOAT AS log_bucket_size
            FROM read_parquet('{CAT_PATH}') GROUP BY 1, 2
        ) TO '{test_bkt_sizes_p}' (FORMAT PARQUET);

        COPY (
            SELECT microcat_id, region_id, item_id FROM (
                SELECT microcat_id, region_id, item_id,
                       ROW_NUMBER() OVER (PARTITION BY microcat_id, region_id ORDER BY item_id) AS rn
                FROM read_parquet('{CAT_PATH}')
            ) WHERE rn <= 15
        ) TO '{test_cat_fb_p}' (FORMAT PARQUET);
        """)

    if not Path(test_uhist_p).exists():
        con.execute(f"""
        COPY (
            WITH r_u AS (SELECT DISTINCT user_id FROM read_parquet('{test_reqs_p}'))
            SELECT h.user_id,
                   COUNT(*) FILTER (WHERE h.event_type='view')::FLOAT AS u_tot_views_28d,
                   COUNT(*) FILTER (WHERE h.event_type='favorite')::FLOAT AS u_tot_favs_28d,
                   COUNT(*) FILTER (WHERE h.event_type='first_text_message')::FLOAT AS u_tot_msgs_28d,
                   ((COUNT(*) FILTER (WHERE h.event_type='first_text_message') + 0.5)
                    / (COUNT(*) FILTER (WHERE h.event_type='view') + 20.0))::FLOAT AS u_tot_msg_rate
            FROM read_parquet('{HIST_PATH}') h
            SEMI JOIN r_u ON h.user_id = r_u.user_id
            GROUP BY 1
        ) TO '{test_ugs_p}' (FORMAT PARQUET);

        COPY (
            WITH r_u AS (SELECT DISTINCT user_id FROM read_parquet('{test_reqs_p}'))
            SELECT DISTINCT h.user_id, h.item_id
            FROM read_parquet('{HIST_PATH}') h
            SEMI JOIN r_u ON h.user_id = r_u.user_id
            WHERE h.event_type = 'first_text_message'
        ) TO '{test_past_msg_p}' (FORMAT PARQUET);

        COPY (
            WITH r AS (SELECT * FROM read_parquet('{test_reqs_p}')),
                 r_u AS (SELECT DISTINCT user_id FROM r),
                 cat AS (SELECT item_id, microcat_id, region_id, location_id FROM read_parquet('{CAT_PATH}')),
                 u_ev AS (
                     SELECT h.user_id, h.item_id, h.event_type, h.event_time_offset_us,
                            c.microcat_id, c.region_id, c.location_id
                     FROM read_parquet('{HIST_PATH}') h
                     SEMI JOIN r_u ON h.user_id = r_u.user_id
                     JOIN cat c ON h.item_id = c.item_id
                 ),
                 agg AS (
                     SELECT r.request_id, r.user_id, r.anchor_item_id, r.anchor_view_offset_us,
                            r.microcat_id, r.region_id, r.anchor_location_id,
                            h.item_id AS hist_item_id, h.location_id AS hist_loc_id,
                            MAX(h.event_time_offset_us) AS last_t,
                            COUNT(*) FILTER (WHERE h.event_type='view')::INT AS n_view,
                            MAX(CASE WHEN h.event_type='favorite' THEN 1 ELSE 0 END)::TINYINT AS has_fav,
                            MAX(CASE WHEN h.event_type='first_text_message' THEN 1 ELSE 0 END)::TINYINT AS has_msg,
                            MAX(CASE WHEN h.event_type='favorite' THEN h.event_time_offset_us ELSE NULL END) AS last_fav_t,
                            MAX(CASE WHEN h.event_type='view' THEN h.event_time_offset_us ELSE NULL END) AS last_view_t
                     FROM r JOIN u_ev h
                       ON r.user_id = h.user_id AND r.microcat_id = h.microcat_id AND r.region_id = h.region_id
                     GROUP BY 1, 2, 3, 4, 5, 6, 7, 8, 9
                 )
            SELECT *,
                   ROW_NUMBER() OVER (PARTITION BY request_id ORDER BY last_t DESC)::INT AS rn_h,
                   SUM(n_view) OVER (PARTITION BY request_id)::FLOAT AS u_bucket_views,
                   COUNT(*) OVER (PARTITION BY request_id)::FLOAT AS u_bucket_items,
                   SUM(has_fav) OVER (PARTITION BY request_id)::FLOAT AS u_bucket_favs
            FROM agg
        ) TO '{test_uhist_p}' (FORMAT PARQUET);
        """)

    # Строим 28-дневный i2i-граф по микрокатегориям и крупным регионам, чтобы не выходить за 6 ГБ RAM
    mc_list = [
        r[0] for r in con.execute(f"SELECT DISTINCT microcat_id FROM read_parquet('{test_reqs_p}') ORDER BY 1").fetchall()
    ]
    missing_mcs = [
        mc for mc in mc_list
        if not (WORK_DIR / "test_i2i_mc" / f"mc_{mc}.parquet").exists()
        or (WORK_DIR / "test_i2i_mc" / f"mc_{mc}.parquet").stat().st_size == 0
    ]
    if missing_mcs:
        ui28_p = (WORK_DIR / "test_ui_graph_28d.parquet").as_posix()
        if not Path(ui28_p).exists():
            con.execute(f"""
            COPY (
                WITH cat AS (SELECT item_id, microcat_id, region_id, location_id FROM read_parquet('{CAT_PATH}')),
                agg AS (
                    SELECT h.user_id, c.microcat_id, c.region_id, c.location_id, h.item_id,
                           MAX(h.event_time_offset_us) AS last_t,
                           COUNT(*) FILTER (WHERE h.event_type='view')::INT AS n_view,
                           MAX(CASE WHEN h.event_type='favorite' THEN 1 ELSE 0 END)::TINYINT AS has_fav,
                           MAX(CASE WHEN h.event_type='first_text_message' THEN 1 ELSE 0 END)::TINYINT AS has_msg
                    FROM read_parquet('{HIST_PATH}') h JOIN cat c ON h.item_id = c.item_id
                    GROUP BY 1, 2, 3, 4, 5
                ),
                ranked AS (
                    SELECT *,
                           COUNT(*) OVER (PARTITION BY user_id, microcat_id, region_id) AS u_bucket_cnt,
                           ROW_NUMBER() OVER (PARTITION BY user_id, microcat_id, region_id ORDER BY last_t DESC) AS rn_u
                    FROM agg
                )
                SELECT user_id, microcat_id, region_id, location_id, item_id, last_t, has_fav, has_msg,
                       ((CASE WHEN has_msg=1 THEN 6.0 WHEN has_fav=1 THEN 3.0 ELSE 1.0 END + 0.25 * LN(1.0 + n_view))
                        * EXP(-(-last_t) / (14.0 * {DAY_US})))::FLOAT AS w_ui,
                       (1.0 / LN(2.0 + u_bucket_cnt))::FLOAT AS hub_w,
                       (1.0 / (1.0 + 0.35 * u_bucket_cnt))::FLOAT AS swing_w
                FROM ranked WHERE rn_u <= 60
                ORDER BY microcat_id, region_id, user_id
            ) TO '{ui28_p}' (FORMAT PARQUET);
            """)

        mc_sizes = dict(con.execute(f"SELECT microcat_id, COUNT(*) FROM read_parquet('{ui28_p}') GROUP BY 1").fetchall())
        for idx, mc in enumerate(missing_mcs, 1):
            tm = time.time()
            out_final = WORK_DIR / "test_i2i_mc" / f"mc_{mc}.parquet"
            n_mc_rows = mc_sizes.get(mc, 0)
            n_shards = max(1, (n_mc_rows + 450_000 - 1) // 450_000)

            big_regs = [
                r[0] for r in con.execute(
                    f"SELECT region_id FROM read_parquet('{ui28_p}') "
                    f"WHERE microcat_id = {mc} AND region_id IS NOT NULL GROUP BY 1 HAVING COUNT(*) > 300000"
                ).fetchall()
            ]
            reg_preds = [f"region_id = {reg}" for reg in big_regs]
            rest_filter = f"region_id NOT IN ({','.join(map(str, big_regs))})" if big_regs else "1=1"
            n_rest_shards = max(1, n_shards - len(big_regs))
            for s_i in range(n_rest_shards):
                if n_rest_shards == 1:
                    reg_preds.append(rest_filter)
                else:
                    reg_preds.append(f"({rest_filter}) AND (ABS(HASH(region_id)) % {n_rest_shards}) = {s_i}")

            shard_files = []
            for s_idx, rpred in enumerate(reg_preds):
                sh_p = WORK_DIR / "test_i2i_mc" / f"tmp_{mc}_s{s_idx}.parquet"
                shard_files.append(sh_p)
                con.execute(f"""
                COPY (
                    WITH ui_mc AS (SELECT * FROM read_parquet('{ui28_p}') WHERE microcat_id = {mc} AND ({rpred})),
                    src_items AS (
                        SELECT DISTINCT anchor_item_id AS item_id FROM read_parquet('{test_reqs_p}') WHERE microcat_id = {mc} AND ({rpred})
                        UNION
                        SELECT DISTINCT hist_item_id AS item_id FROM read_parquet('{test_uhist_p}') WHERE microcat_id = {mc} AND ({rpred}) AND rn_h <= 20
                    ),
                    norms AS (
                        SELECT item_id, SUM(w_ui * w_ui)::FLOAT AS norm_all, COUNT(*)::FLOAT AS deg_all,
                               SUM(CASE WHEN last_t > {-3*DAY_US} THEN w_ui * w_ui ELSE 0.0 END)::FLOAT AS norm_3d
                        FROM ui_mc GROUP BY 1
                    ),
                    ui_a AS (SELECT u.* FROM ui_mc u SEMI JOIN src_items s ON u.item_id = s.item_id),
                    pairs AS (
                        SELECT a.item_id AS src_item_id, b.item_id AS dst_item_id, COUNT(*)::INT AS co_cnt,
                               SUM(a.w_ui * b.w_ui * a.hub_w / (1.0 + ABS(a.last_t - b.last_t) / {DAY_US}.0))::FLOAT AS co_broad,
                               SUM(a.w_ui * b.w_ui * a.swing_w / (1.0 + ABS(a.last_t - b.last_t) / {HOUR_US}.0))::FLOAT AS co_sess,
                               SUM(
                                   (CASE WHEN b.has_msg=1 THEN 3.0 WHEN b.has_fav=1 THEN 1.0 ELSE 0.0 END)
                                   * (CASE WHEN b.last_t >= a.last_t - {HOUR_US} THEN 1.0 ELSE 0.35 END)
                                   * a.hub_w / (1.0 + ABS(a.last_t - b.last_t) / {DAY_US}.0)
                               )::FLOAT AS co_v2m,
                               SUM(
                                   CASE WHEN a.last_t > {-3*DAY_US} AND b.last_t > {-3*DAY_US}
                                        THEN a.w_ui * b.w_ui * a.hub_w / (1.0 + ABS(a.last_t - b.last_t) / {DAY_US}.0)
                                        ELSE 0.0 END
                               )::FLOAT AS co_3d,
                               MAX(CASE WHEN a.location_id = b.location_id THEN 1 ELSE 0 END)::TINYINT AS same_loc_ab
                        FROM ui_a a
                        JOIN ui_mc b ON a.user_id = b.user_id AND a.region_id = b.region_id AND a.item_id != b.item_id
                        WHERE ABS(a.last_t - b.last_t) <= {21 * DAY_US}
                        GROUP BY 1, 2
                    ),
                    scored AS (
                        SELECT p.src_item_id, p.dst_item_id, p.co_cnt, p.same_loc_ab,
                               (p.co_broad / (SQRT(na.norm_all * nb.norm_all) + 5.0))::FLOAT AS sim_cos,
                               (p.co_sess  / (SQRT(na.norm_all * nb.norm_all) + 3.0))::FLOAT AS sim_sess,
                               (p.co_v2m   / (SQRT(na.deg_all * (nb.deg_all + 5.0)) + 2.0))::FLOAT AS sim_v2m,
                               (p.co_broad / (na.norm_all + 10.0))::FLOAT AS sim_cond,
                               (p.co_3d    / (SQRT(na.norm_3d * nb.norm_3d) + 3.0))::FLOAT AS sim_recent
                        FROM pairs p JOIN norms na ON p.src_item_id = na.item_id JOIN norms nb ON p.dst_item_id = nb.item_id
                    ),
                    ranked AS (
                        SELECT *,
                               ((sim_cos + 1.5*sim_sess + 1.5*sim_v2m + 0.6*sim_cond + 0.4*sim_recent)
                                * (CASE WHEN same_loc_ab=1 THEN 1.50 ELSE 1.0 END))::FLOAT AS i2i_score,
                               ROW_NUMBER() OVER (
                                   PARTITION BY src_item_id
                                   ORDER BY (sim_cos + 1.5*sim_sess + 1.5*sim_v2m + 0.6*sim_cond + 0.4*sim_recent)
                                            * (CASE WHEN same_loc_ab=1 THEN 1.50 ELSE 1.0 END) DESC
                               ) AS i2i_rank
                        FROM scored
                    )
                    SELECT * FROM ranked WHERE i2i_rank <= 120
                ) TO '{sh_p.as_posix()}' (FORMAT PARQUET);
                """)

            out_tmp = WORK_DIR / "test_i2i_mc" / f"mc_{mc}.parquet.tmp"
            if len(shard_files) == 1:
                shard_files[0].replace(out_final)
            else:
                sh_csv = ", ".join(f"'{p.as_posix()}'" for p in shard_files)
                con.execute(f"COPY (SELECT * FROM read_parquet([{sh_csv}])) TO '{out_tmp.as_posix()}' (FORMAT PARQUET);")
                out_tmp.replace(out_final)
                for p in shard_files:
                    p.unlink(missing_ok=True)
            print(f"  [infer] i2i микрокатегория {idx}/{len(missing_mcs)} (mc={mc}) готова за {time.time() - tm:.1f} с", flush=True)

    con.close()
    print(f"[infer] Глобальные 28-дневные таблицы готовы ({time.time() - t0:.1f} с)", flush=True)


def validate_answer_csv(csv_path: Path = ANSWER_PATH, reqs_parquet: Path = DATA_DIR / "requests.parquet") -> None:
    """Проверяет формат UTF-8, порядок request_id, размер < 5 МБ и отсутствие нарушений ограничений."""
    size_mb = csv_path.stat().st_size / (1024 * 1024)
    assert size_mb < 5.0, f"Превышен лимит 5 МБ: {size_mb:.3f} МБ"

    with open(csv_path, "r", encoding="utf-8") as f:
        header = f.readline().strip()
        assert header == "request_id,item_ids", f"Неверный заголовок: {header}"
        rids, pair_rids, pair_iids = [], [], []
        empty_cnt, lt10_cnt = 0, 0
        for line in f:
            rid, items_str = line.rstrip("\r\n").split(",", 1)
            rids.append(rid)
            items = [int(x) for x in items_str.split()] if items_str else []
            assert len(items) <= 10 and len(items) == len(set(items)), f"Нарушение уникальности/длины в {rid}"
            if not items:
                empty_cnt += 1
            if len(items) < 10:
                lt10_cnt += 1
            for iid in items:
                pair_rids.append(rid)
                pair_iids.append(iid)

    req_df = pl.read_parquet(reqs_parquet)
    assert rids == req_df["request_id"].to_list(), "Не совпадает набор или порядок request_id"

    con = make_con()
    con.register("_sub_pairs", pl.DataFrame({"request_id": pair_rids, "cand_item_id": pair_iids}).to_arrow())
    pm_p = (WORK_DIR / "test_past_msg.parquet").as_posix()
    chk = con.execute(f"""
    WITH r AS (
        SELECT r.request_id, r.user_id, r.anchor_item_id, c.microcat_id, c.region_id
        FROM read_parquet('{reqs_parquet.as_posix()}') r JOIN read_parquet('{CAT_PATH}') c ON r.anchor_item_id = c.item_id
    ),
    cat AS (SELECT item_id, microcat_id, region_id FROM read_parquet('{CAT_PATH}')),
    pm AS (SELECT user_id, item_id FROM read_parquet('{pm_p}'))
    SELECT COUNT(*),
           SUM(CASE WHEN c.item_id IS NULL THEN 1 ELSE 0 END),
           SUM(CASE WHEN c.microcat_id != r.microcat_id OR c.region_id != r.region_id THEN 1 ELSE 0 END),
           SUM(CASE WHEN p.cand_item_id = r.anchor_item_id THEN 1 ELSE 0 END),
           SUM(CASE WHEN pm.item_id IS NOT NULL THEN 1 ELSE 0 END)
    FROM _sub_pairs p JOIN r ON p.request_id = r.request_id
    LEFT JOIN cat c ON p.cand_item_id = c.item_id
    LEFT JOIN pm ON r.user_id = pm.user_id AND p.cand_item_id = pm.item_id
    """).fetchone()
    con.close()

    assert chk[1] == 0 and chk[2] == 0 and chk[3] == 0 and chk[4] == 0, f"Нарушены ограничения: {chk}"
    print(
        f"[validate] {csv_path.name}: {size_mb:.3f} МБ | строк={len(rids):,} | пустых={empty_cnt} | <10={lt10_cnt} | "
        f"рекомендаций={chk[0]:,} | нарушений=0",
        flush=True,
    )


def run() -> None:
    t0 = time.time()
    precompute_test_tables()

    meta = json.loads((MODELS_DIR / "meta.json").read_text(encoding="utf-8"))
    feat_cols = meta["feat_cols"]
    mc_map = {int(k): v for k, v in meta["mc_map"].items()}
    reg_map = {int(k): v for k, v in meta["reg_map"].items()}
    w_lgb, w_xr, w_xb = meta["blend_weights"]

    con = make_con()
    reqs_p = (WORK_DIR / "infer_reqs.parquet").as_posix()
    ui_all_p = (WORK_DIR / "ui_all_test.parquet").as_posix()
    u2u_p = (WORK_DIR / "u2u_test.parquet").as_posix()
    istats_p = (WORK_DIR / "test_item_stats_full.parquet").as_posix()

    con.execute(f"""
    COPY (
        SELECT r.request_id, r.user_id, r.anchor_item_id, r.anchor_view_offset_us,
               c.microcat_id, c.region_id, c.location_id AS anchor_location_id
        FROM read_parquet('{REQ_PATH}') r JOIN read_parquet('{CAT_PATH}') c ON r.anchor_item_id = c.item_id
    ) TO '{reqs_p}' (FORMAT PARQUET);
    """)

    if not Path(ui_all_p).exists():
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
                GROUP BY 1, 2, 3, 4, 5, 6
            )
            SELECT user_id, microcat_id, region_id, active_loc_id, is_active, item_id, last_t, has_msg, has_fav,
                   ((CASE WHEN has_msg=1 THEN 6.0 WHEN has_fav=1 THEN 3.0 ELSE 1.0 END + 0.25*LN(1.0+n_view))
                    * EXP(-(-last_t) / (14.0 * {DAY_US})))::FLOAT AS w_ui
            FROM agg WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL
            ORDER BY microcat_id, region_id, user_id
        ) TO '{ui_all_p}' (FORMAT PARQUET);
        """)

    if not Path(u2u_p).exists():
        mc_list = [r[0] for r in con.execute(f"SELECT DISTINCT microcat_id FROM read_parquet('{reqs_p}') ORDER BY 1").fetchall()]
        sh_files = []
        for mc in mc_list:
            sh_p = WORK_DIR / f"tmp_u2u_test_{mc}.parquet"
            sh_files.append(sh_p)
            con.execute(f"""
            COPY (
                WITH r AS (SELECT request_id, user_id, anchor_item_id, microcat_id, region_id, anchor_location_id FROM read_parquet('{reqs_p}') WHERE microcat_id={mc}),
                ui_all AS (SELECT * FROM read_parquet('{ui_all_p}') WHERE microcat_id={mc}),
                target_u AS (
                    SELECT * FROM (
                        SELECT r.request_id, r.user_id, r.anchor_item_id, r.microcat_id, r.region_id, r.anchor_location_id,
                               u.item_id, u.w_ui, ROW_NUMBER() OVER (PARTITION BY r.request_id ORDER BY u.last_t DESC) AS rn
                        FROM r JOIN ui_all u ON r.user_id=u.user_id AND r.region_id=u.region_id
                    ) WHERE rn <= 30
                ),
                bridge_items AS (SELECT DISTINCT item_id FROM target_u),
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
                    JOIN ui_all v ON t.item_id=v.item_id AND t.region_id=v.region_id AND t.user_id!=v.user_id
                    GROUP BY 1, 2, 3, 4, 5, 6, 7
                ),
                top_nb AS (
                    SELECT * FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY request_id ORDER BY u2u_sim DESC) AS nb_rn FROM neighbors_raw)
                    WHERE nb_rn <= 60
                ),
                pm AS (
                    SELECT user_id, item_id FROM read_parquet('{(WORK_DIR / "test_past_msg.parquet").as_posix()}')
                    WHERE user_id IN (SELECT DISTINCT user_id FROM r)
                ),
                cand_raw AS (
                    SELECT nb.request_id, v.item_id AS cand_item_id,
                           SUM(nb.u2u_sim * v.w_ui * (CASE WHEN v.active_loc_id=nb.anchor_location_id THEN 1.5 ELSE 1.0 END))::FLOAT AS u2u_score,
                           SUM(CASE WHEN v.has_msg=1 THEN nb.u2u_sim ELSE 0.0 END)::FLOAT AS u2u_msg_score,
                           SUM(CASE WHEN v.has_fav=1 THEN nb.u2u_sim ELSE 0.0 END)::FLOAT AS u2u_fav_score,
                           COUNT(*)::FLOAT AS u2u_n_nb, MAX(nb.u2u_sim)::FLOAT AS u2u_max_nb_sim
                    FROM top_nb nb
                    JOIN ui_all v ON nb.nb_user_id=v.user_id AND nb.region_id=v.region_id AND v.is_active=1
                    LEFT JOIN pm ON nb.user_id=pm.user_id AND v.item_id=pm.item_id
                    WHERE v.item_id != nb.anchor_item_id AND pm.item_id IS NULL
                    GROUP BY 1, 2
                )
                SELECT * FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY request_id ORDER BY u2u_score DESC)::SMALLINT AS u2u_rank FROM cand_raw)
                WHERE u2u_rank <= 100
            ) TO '{sh_p.as_posix()}' (FORMAT PARQUET);
            """)
        sh_csv = ", ".join(f"'{p.as_posix()}'" for p in sh_files)
        con.execute(f"COPY (SELECT * FROM read_parquet([{sh_csv}])) TO '{u2u_p}' (FORMAT PARQUET);")
        for p in sh_files:
            p.unlink(missing_ok=True)

    if not Path(istats_p).exists():
        con.execute(f"""
        COPY (
            WITH agg AS (
                SELECT item_id,
                       SUM(CASE WHEN event_type='view' AND event_time_offset_us > {-HOUR_US} THEN 1 ELSE 0 END)::FLOAT AS views_1h,
                       SUM(CASE WHEN event_type='view' AND event_time_offset_us > {-6*HOUR_US} THEN 1 ELSE 0 END)::FLOAT AS views_6h,
                       SUM(CASE WHEN event_type='view' AND event_time_offset_us > {-DAY_US} THEN 1 ELSE 0 END)::FLOAT AS views_24h,
                       SUM(CASE WHEN event_type='view' AND event_time_offset_us > {-3*DAY_US} THEN 1 ELSE 0 END)::FLOAT AS views_72h,
                       SUM(CASE WHEN event_type='view' AND event_time_offset_us > {-7*DAY_US} THEN 1 ELSE 0 END)::FLOAT AS views_7d,
                       SUM(CASE WHEN event_type='view' THEN 1 ELSE 0 END)::FLOAT AS views_28d,
                       SUM(CASE WHEN event_type='favorite' AND event_time_offset_us > {-6*HOUR_US} THEN 1 ELSE 0 END)::FLOAT AS favs_6h,
                       SUM(CASE WHEN event_type='favorite' AND event_time_offset_us > {-DAY_US} THEN 1 ELSE 0 END)::FLOAT AS favs_24h,
                       SUM(CASE WHEN event_type='favorite' AND event_time_offset_us > {-3*DAY_US} THEN 1 ELSE 0 END)::FLOAT AS favs_72h,
                       SUM(CASE WHEN event_type='favorite' AND event_time_offset_us > {-7*DAY_US} THEN 1 ELSE 0 END)::FLOAT AS favs_7d,
                       SUM(CASE WHEN event_type='favorite' THEN 1 ELSE 0 END)::FLOAT AS favs_28d,
                       SUM(CASE WHEN event_type='first_text_message' AND event_time_offset_us > {-6*HOUR_US} THEN 1 ELSE 0 END)::FLOAT AS msgs_6h,
                       SUM(CASE WHEN event_type='first_text_message' AND event_time_offset_us > {-DAY_US} THEN 1 ELSE 0 END)::FLOAT AS msgs_24h,
                       SUM(CASE WHEN event_type='first_text_message' AND event_time_offset_us > {-3*DAY_US} THEN 1 ELSE 0 END)::FLOAT AS msgs_72h,
                       SUM(CASE WHEN event_type='first_text_message' AND event_time_offset_us > {-7*DAY_US} THEN 1 ELSE 0 END)::FLOAT AS msgs_7d,
                       SUM(CASE WHEN event_type='first_text_message' THEN 1 ELSE 0 END)::FLOAT AS msgs_28d,
                       MIN(event_time_offset_us) AS first_seen_t, MAX(event_time_offset_us) AS last_seen_t
                FROM read_parquet('{HIST_PATH}') GROUP BY item_id
            )
            SELECT a.item_id, c.microcat_id, c.region_id, c.location_id,
                   a.views_1h, a.views_6h, a.views_24h, a.views_72h, a.views_7d, a.views_28d,
                   a.favs_6h, a.favs_24h, a.favs_7d, a.favs_28d,
                   a.msgs_6h, a.msgs_24h, a.msgs_7d, a.msgs_28d,
                   a.first_seen_t, a.last_seen_t,
                   ((10.0*a.msgs_6h + 4.0*a.favs_6h + 0.8*a.views_6h)
                    + (6.0*a.msgs_24h + 2.5*a.favs_24h + 0.4*a.views_24h)
                    + 0.35*(6.0*a.msgs_72h + 2.5*a.favs_72h + 0.4*a.views_72h)
                    + 0.12*(6.0*a.msgs_7d  + 2.5*a.favs_7d  + 0.4*a.views_7d))::FLOAT AS trend_score
            FROM agg a JOIN read_parquet('{CAT_PATH}') c ON a.item_id = c.item_id
        ) TO '{istats_p}' (FORMAT PARQUET);
        """)

    reqs_df = pl.read_parquet(reqs_p)
    pm_df = pl.read_parquet(WORK_DIR / "test_past_msg.parquet")
    pm_set = set(zip(pm_df["user_id"].to_list(), pm_df["item_id"].to_list()))
    ials_cands_df, mc_factors = fit_microcat_ials(con, ui_all_p, reqs_df, pm_set, reqs_p)
    con.register("_ials_cands", ials_cands_df.to_arrow())

    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE _loc_msgs_24h AS
    SELECT microcat_id, region_id, location_id, SUM(msgs_24h)::FLOAT AS loc_tot_msgs_24h
    FROM read_parquet('{istats_p}') GROUP BY 1, 2, 3;

    CREATE OR REPLACE TEMP TABLE _top_loc AS
    SELECT microcat_id, region_id, location_id, item_id, rn_loc FROM (
        SELECT microcat_id, region_id, location_id, item_id,
               ROW_NUMBER() OVER (PARTITION BY microcat_id, region_id, location_id ORDER BY trend_score DESC) AS rn_loc
        FROM read_parquet('{istats_p}') WHERE trend_score > 0
    ) WHERE rn_loc <= 45;

    CREATE OR REPLACE TEMP TABLE _top_fresh_loc AS
    SELECT microcat_id, region_id, location_id, item_id, rn_fresh FROM (
        SELECT microcat_id, region_id, location_id, item_id,
               ROW_NUMBER() OVER (PARTITION BY microcat_id, region_id, location_id ORDER BY trend_score DESC) AS rn_fresh
        FROM read_parquet('{istats_p}') WHERE first_seen_t > {-2*DAY_US} AND trend_score > 0
    ) WHERE rn_fresh <= 25;

    CREATE OR REPLACE TEMP TABLE _top_reg AS
    SELECT microcat_id, region_id, item_id, rn_reg FROM (
        SELECT microcat_id, region_id, item_id,
               ROW_NUMBER() OVER (PARTITION BY microcat_id, region_id ORDER BY trend_score DESC) AS rn_reg
        FROM read_parquet('{istats_p}') WHERE trend_score > 0
    ) WHERE rn_reg <= 30;

    CREATE OR REPLACE TEMP TABLE _users_hist AS
    WITH r AS (SELECT * FROM read_parquet('{reqs_p}')),
    cat AS (SELECT item_id, microcat_id, region_id, location_id FROM read_parquet('{CAT_PATH}')),
    u_ev AS (
        SELECT h.user_id, h.item_id, h.event_type, h.event_time_offset_us, c.microcat_id, c.region_id, c.location_id
        FROM read_parquet('{HIST_PATH}') h JOIN cat c ON h.item_id = c.item_id
        WHERE h.user_id IN (SELECT DISTINCT user_id FROM r)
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
        FROM r JOIN u_ev h ON r.user_id=h.user_id AND r.microcat_id=h.microcat_id AND r.region_id=h.region_id
        GROUP BY 1, 2, 3, 4, 5, 6, 7, 8, 9
    )
    SELECT *,
           ROW_NUMBER() OVER (PARTITION BY request_id ORDER BY last_t DESC) AS rn_h,
           SUM(n_view) OVER (PARTITION BY request_id)::FLOAT AS u_bucket_views,
           COUNT(*) OVER (PARTITION BY request_id)::FLOAT AS u_bucket_items,
           SUM(has_fav) OVER (PARTITION BY request_id)::FLOAT AS u_bucket_favs
    FROM agg;
    """)

    m_lgb_bin = lgb.Booster(model_file=str(MODELS_DIR / "lgb_bin.txt"))
    m_xgb_rank = xgb.Booster()
    m_xgb_rank.load_model(str(MODELS_DIR / "xgb_rank.ubj"))
    m_xgb_bin = xgb.Booster()
    m_xgb_bin.load_model(str(MODELS_DIR / "xgb_bin.ubj"))

    test_pm_p = (WORK_DIR / "test_past_msg.parquet").as_posix()
    test_ugs_p = (WORK_DIR / "test_user_global_stats.parquet").as_posix()
    test_bs_p = (WORK_DIR / "test_bucket_sizes.parquet").as_posix()

    preds_map = {}
    for mc in sorted(reqs_df["microcat_id"].unique().to_list()):
        sub_reqs = reqs_df.filter(pl.col("microcat_id") == mc)
        i2i_mc_p = (WORK_DIR / "test_i2i_mc" / f"mc_{mc}.parquet").as_posix()
        con.register("_chunk_reqs", sub_reqs.to_arrow())
        df_c = pl.from_arrow(con.sql(f"""
        WITH r AS (SELECT * FROM _chunk_reqs),
        pm AS (SELECT user_id, item_id FROM read_parquet('{test_pm_p}') WHERE user_id IN (SELECT DISTINCT user_id FROM r)),
        uh AS (SELECT h.* FROM _users_hist h SEMI JOIN r ON h.request_id = r.request_id),
        chunk_srcs AS (SELECT DISTINCT anchor_item_id AS item_id FROM r UNION SELECT DISTINCT hist_item_id AS item_id FROM uh WHERE rn_h <= 20),
        i2i_c AS (SELECT i.* FROM read_parquet('{i2i_mc_p}') i SEMI JOIN chunk_srcs cs ON i.src_item_id = cs.item_id),
        u_loc AS (SELECT request_id, hist_loc_id AS location_id, (COUNT(*)::FLOAT/MAX(u_bucket_items)::FLOAT)::FLOAT AS u_loc_share FROM uh GROUP BY 1,2),
        u_bkt AS (SELECT request_id, MAX(u_bucket_views)::FLOAT AS u_bucket_views, MAX(u_bucket_items)::FLOAT AS u_bucket_items, MAX(u_bucket_favs)::FLOAT AS u_bucket_favs FROM uh GROUP BY 1),
        s1_raw AS (
            SELECT h.request_id, h.hist_item_id AS cand_item_id,
                   h.n_view::FLOAT AS u_view_cnt, h.has_fav::TINYINT AS u_fav,
                   h.u_distinct_hours_viewed, h.u_distinct_days_viewed,
                   h.last_t AS u_last_t, h.last_view_t AS u_last_view_t, h.last_fav_t AS u_last_fav_t,
                   h.rn_h::SMALLINT AS u_recency_rank, (h.n_view::FLOAT/(h.u_bucket_views+1.0))::FLOAT AS u_view_share,
                   ABS(h.anchor_view_offset_us - h.last_t)::FLOAT / {HOUR_US}.0 AS abs_dt_cand_to_anchor_h,
                   ((CASE WHEN h.has_fav=1 THEN 3.5*EXP(-(-h.last_fav_t)/{DAY_US}.0) ELSE 0.0 END)
                    + (CASE WHEN h.last_view_t IS NOT NULL THEN 1.0*EXP(-(-h.last_view_t)/{DAY_US}.0) ELSE 0.0 END)
                    + 0.15*LN(1.0+h.n_view) + 0.35*GREATEST(0.0, h.u_distinct_hours_viewed - 1.0))::FLOAT AS rev_score,
                   ROW_NUMBER() OVER (PARTITION BY h.request_id ORDER BY h.has_fav DESC, h.last_t DESC) AS rev_rank
            FROM uh h WHERE h.hist_item_id != h.anchor_item_id AND h.has_msg = 0
        ),
        s1 AS (SELECT * FROM s1_raw WHERE rev_rank <= 60),
        s2 AS (
            SELECT r.request_id, i.dst_item_id AS cand_item_id,
                   i.co_cnt::FLOAT AS anchor_co_cnt, i.sim_cos::FLOAT AS anchor_sim_cos,
                   i.sim_sess::FLOAT AS anchor_sim_sess, i.sim_v2m::FLOAT AS anchor_sim_v2m,
                   i.sim_cond::FLOAT AS anchor_sim_cond, i.sim_recent::FLOAT AS anchor_sim_recent,
                   i.i2i_score::FLOAT AS anchor_i2i_score, i.i2i_rank::SMALLINT AS anchor_i2i_rank
            FROM r JOIN i2i_c i ON r.anchor_item_id = i.src_item_id WHERE i.i2i_rank <= 110
        ),
        s3_raw AS (
            SELECT h.request_id, i.dst_item_id AS cand_item_id,
                   SUM((CASE WHEN h.has_msg=1 THEN 5.0 WHEN h.has_fav=1 THEN 3.0 ELSE 1.0 END)*EXP(-(-h.last_t)/(2.0*{DAY_US}.0))*i.i2i_score)::FLOAT AS u2i_score,
                   MAX(i.i2i_score)::FLOAT AS u2i_max_sim, COUNT(*)::FLOAT AS u2i_hits,
                   SUM(CASE WHEN h.has_msg=1 OR h.has_fav=1 THEN (CASE WHEN h.has_msg=1 THEN 5.0 ELSE 3.0 END)*i.i2i_score ELSE 0.0 END)::FLOAT AS u2i_fav_msg_score,
                   MAX(CASE WHEN h.has_msg=1 OR h.has_fav=1 THEN i.i2i_score ELSE 0.0 END)::FLOAT AS u2i_fav_msg_max,
                   SUM(CASE WHEN h.has_msg=1 THEN i.i2i_score ELSE 0.0 END)::FLOAT AS u2i_msg_only_score,
                   MAX(CASE WHEN h.has_msg=1 THEN i.i2i_score ELSE 0.0 END)::FLOAT AS u2i_msg_only_max,
                   SUM(CASE WHEN h.last_t > {-6*HOUR_US} THEN i.i2i_score ELSE 0.0 END)::FLOAT AS u2i_recent_6h_score
            FROM uh h JOIN i2i_c i ON h.hist_item_id = i.src_item_id
            WHERE h.rn_h <= 20 AND h.hist_item_id != h.anchor_item_id AND i.i2i_rank <= 60
            GROUP BY 1, 2
        ),
        s3 AS (SELECT *, u2i_rank::SMALLINT AS u2i_rank_s FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY request_id ORDER BY u2i_score DESC) AS u2i_rank FROM s3_raw) WHERE u2i_rank <= 90),
        s4_loc AS (SELECT r.request_id, tl.item_id AS cand_item_id, tl.rn_loc FROM r JOIN _top_loc tl ON r.microcat_id=tl.microcat_id AND r.region_id=tl.region_id AND r.anchor_location_id=tl.location_id),
        s4_fresh AS (SELECT r.request_id, tf.item_id AS cand_item_id, tf.rn_fresh FROM r JOIN _top_fresh_loc tf ON r.microcat_id=tf.microcat_id AND r.region_id=tf.region_id AND r.anchor_location_id=tf.location_id),
        s4_reg AS (SELECT r.request_id, tr.item_id AS cand_item_id, tr.rn_reg FROM r JOIN _top_reg tr ON r.microcat_id=tr.microcat_id AND r.region_id=tr.region_id),
        s5_u2u AS (SELECT u.* FROM read_parquet('{u2u_p}') u SEMI JOIN r ON u.request_id = r.request_id),
        s6_ials AS (SELECT c.* FROM _ials_cands c SEMI JOIN r ON c.request_id = r.request_id),
        all_pairs AS (
            SELECT request_id, cand_item_id FROM s1 UNION SELECT request_id, cand_item_id FROM s2
            UNION SELECT request_id, cand_item_id FROM s3 UNION SELECT request_id, cand_item_id FROM s4_loc
            UNION SELECT request_id, cand_item_id FROM s4_fresh UNION SELECT request_id, cand_item_id FROM s4_reg
            UNION SELECT request_id, cand_item_id FROM s5_u2u UNION SELECT request_id, cand_item_id FROM s6_ials
        ),
        istats AS (SELECT * FROM read_parquet('{istats_p}') WHERE microcat_id = {mc}),
        merged AS (
            SELECT
                p.request_id, r.user_id, r.anchor_item_id, p.cand_item_id, r.microcat_id, r.region_id,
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
                (CASE WHEN s1.u_last_view_t IS NOT NULL THEN (-s1.u_last_view_t)/{HOUR_US}.0 ELSE -1.0 END)::FLOAT AS hours_since_u_view,
                (CASE WHEN s1.u_last_fav_t IS NOT NULL THEN (-s1.u_last_fav_t)/{HOUR_US}.0 ELSE -1.0 END)::FLOAT AS hours_since_u_fav,
                (CASE WHEN s1.u_last_t IS NOT NULL THEN (-s1.u_last_t)/{HOUR_US}.0 ELSE -1.0 END)::FLOAT AS hours_since_u_any,
                (CASE WHEN s1.u_last_t IS NOT NULL AND s1.u_last_t > {-HOUR_US} THEN 1.0 ELSE 0.0 END)::FLOAT AS u_seen_1h,
                (CASE WHEN s1.u_last_t IS NOT NULL AND s1.u_last_t > {-6*HOUR_US} THEN 1.0 ELSE 0.0 END)::FLOAT AS u_seen_6h,
                (CASE WHEN s1.u_last_fav_t IS NOT NULL AND s1.u_last_fav_t > {-6*HOUR_US} THEN 1.0 ELSE 0.0 END)::FLOAT AS u_fav_6h,
                (CASE WHEN s1.u_last_fav_t IS NOT NULL AND s1.u_last_fav_t > {-DAY_US} THEN 1.0 ELSE 0.0 END)::FLOAT AS u_fav_24h,
                COALESCE(s2.anchor_co_cnt, 0.0)::FLOAT AS anchor_co_cnt, COALESCE(s2.anchor_sim_cos, 0.0)::FLOAT AS anchor_sim_cos,
                COALESCE(s2.anchor_sim_sess, 0.0)::FLOAT AS anchor_sim_sess, COALESCE(s2.anchor_sim_v2m, 0.0)::FLOAT AS anchor_sim_v2m,
                COALESCE(s2.anchor_sim_cond, 0.0)::FLOAT AS anchor_sim_cond, COALESCE(s2.anchor_sim_recent, 0.0)::FLOAT AS anchor_sim_recent,
                COALESCE(s3.u2i_max_sim, 0.0)::FLOAT AS u2i_max_sim, COALESCE(s3.u2i_hits, 0.0)::FLOAT AS u2i_hits,
                COALESCE(s3.u2i_fav_msg_score, 0.0)::FLOAT AS u2i_fav_msg_score, COALESCE(s3.u2i_fav_msg_max, 0.0)::FLOAT AS u2i_fav_msg_max,
                COALESCE(s3.u2i_msg_only_score, 0.0)::FLOAT AS u2i_msg_only_score, COALESCE(s3.u2i_msg_only_max, 0.0)::FLOAT AS u2i_msg_only_max,
                COALESCE(s3.u2i_recent_6h_score, 0.0)::FLOAT AS u2i_recent_6h_score,
                ((CASE WHEN s1.cand_item_id IS NOT NULL THEN 1 ELSE 0 END)+(CASE WHEN s2.cand_item_id IS NOT NULL THEN 1 ELSE 0 END)
                 +(CASE WHEN s3.cand_item_id IS NOT NULL THEN 1 ELSE 0 END)+(CASE WHEN s5.cand_item_id IS NOT NULL THEN 1 ELSE 0 END)
                 +(CASE WHEN s6.cand_item_id IS NOT NULL THEN 1 ELSE 0 END)
                 +(CASE WHEN s4l.cand_item_id IS NOT NULL OR s4f.cand_item_id IS NOT NULL OR s4r.cand_item_id IS NOT NULL THEN 1 ELSE 0 END))::FLOAT AS n_sources,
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
                (CASE WHEN ci.first_seen_t IS NOT NULL THEN (-ci.first_seen_t)/{HOUR_US}.0 ELSE -1.0 END)::FLOAT AS item_age_hours,
                (CASE WHEN ci.last_seen_t IS NOT NULL THEN (-ci.last_seen_t)/{HOUR_US}.0 ELSE -1.0 END)::FLOAT AS hours_since_item_ev,
                (COALESCE(ci.views_24h,0.0)/(COALESCE(ci.views_7d,0.0)/7.0+1.0))::FLOAT AS vel_24h_7d,
                (COALESCE(ci.views_6h,0.0)/(COALESCE(ci.views_24h,0.0)/4.0+1.0))::FLOAT AS vel_6h_24h,
                (CASE WHEN ci.location_id = r.anchor_location_id THEN 1.0 ELSE 0.0 END)::FLOAT AS same_location,
                COALESCE(uls.u_loc_share, 0.0)::FLOAT AS u_loc_share,
                COALESCE(ai.views_7d, 0.0)::FLOAT AS anchor_views_7d, COALESCE(ai.msgs_7d, 0.0)::FLOAT AS anchor_msgs_7d,
                ((COALESCE(ai.msgs_7d,0.0)+0.5)/(COALESCE(ai.views_7d,0.0)+15.0))::FLOAT AS anchor_msg_rate_7d,
                (CASE WHEN ai.first_seen_t IS NOT NULL THEN (-ai.first_seen_t)/{HOUR_US}.0 ELSE -1.0 END)::FLOAT AS anchor_age_hours,
                ((COALESCE(ci.views_7d,0.0)+1.0)/(COALESCE(ai.views_7d,0.0)+1.0))::FLOAT AS cand_vs_anchor_views,
                (((COALESCE(ci.msgs_7d,0.0)+0.5)/(COALESCE(ci.views_7d,0.0)+15.0)) - ((COALESCE(ai.msgs_7d,0.0)+0.5)/(COALESCE(ai.views_7d,0.0)+15.0)))::FLOAT AS cand_vs_anchor_cr_diff,
                COALESCE(ugs.u_tot_views_28d, 0.0)::FLOAT AS u_tot_views_28d, COALESCE(ugs.u_tot_favs_28d, 0.0)::FLOAT AS u_tot_favs_28d,
                COALESCE(ugs.u_tot_msgs_28d, 0.0)::FLOAT AS u_tot_msgs_28d, COALESCE(ugs.u_tot_msg_rate, 0.0)::FLOAT AS u_tot_msg_rate,
                COALESCE(ubs.u_bucket_views, 0.0)::FLOAT AS u_bucket_views, COALESCE(ubs.u_bucket_items, 0.0)::FLOAT AS u_bucket_items,
                COALESCE(ubs.u_bucket_favs, 0.0)::FLOAT AS u_bucket_favs,
                ((-r.anchor_view_offset_us)/{HOUR_US}.0)::FLOAT AS anchor_hours_before_cutoff,
                COALESCE(bs.log_bucket_size, 0.0)::FLOAT AS log_bucket_size
            FROM all_pairs p JOIN r ON p.request_id=r.request_id
            LEFT JOIN pm ON r.user_id=pm.user_id AND p.cand_item_id=pm.item_id
            LEFT JOIN s1 ON p.request_id=s1.request_id AND p.cand_item_id=s1.cand_item_id
            LEFT JOIN s2 ON p.request_id=s2.request_id AND p.cand_item_id=s2.cand_item_id
            LEFT JOIN s3 ON p.request_id=s3.request_id AND p.cand_item_id=s3.cand_item_id
            LEFT JOIN s4_loc s4l ON p.request_id=s4l.request_id AND p.cand_item_id=s4l.cand_item_id
            LEFT JOIN s4_fresh s4f ON p.request_id=s4f.request_id AND p.cand_item_id=s4f.cand_item_id
            LEFT JOIN s4_reg s4r ON p.request_id=s4r.request_id AND p.cand_item_id=s4r.cand_item_id
            LEFT JOIN s5_u2u s5 ON p.request_id=s5.request_id AND p.cand_item_id=s5.cand_item_id
            LEFT JOIN s6_ials s6 ON p.request_id=s6.request_id AND p.cand_item_id=s6.cand_item_id
            LEFT JOIN istats ci ON p.cand_item_id=ci.item_id
            LEFT JOIN istats ai ON r.anchor_item_id=ai.item_id
            LEFT JOIN _loc_msgs_24h lm ON ci.microcat_id=lm.microcat_id AND ci.region_id=lm.region_id AND ci.location_id=lm.location_id
            LEFT JOIN u_loc uls ON p.request_id=uls.request_id AND ci.location_id=uls.location_id
            LEFT JOIN read_parquet('{test_ugs_p}') ugs ON r.user_id=ugs.user_id
            LEFT JOIN u_bkt ubs ON p.request_id=ubs.request_id
            LEFT JOIN read_parquet('{test_bs_p}') bs ON r.microcat_id=bs.microcat_id AND r.region_id=bs.region_id
            WHERE p.cand_item_id != r.anchor_item_id AND pm.item_id IS NULL
        )
        SELECT * FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY request_id ORDER BY stage1_full_score DESC) AS stage1_rank
            FROM merged
        ) WHERE stage1_rank <= 200
        """).to_arrow_table())
        con.unregister("_chunk_reqs")

        if len(df_c) > 0:
            df_c = attach_dense_ials_features(df_c, mc_factors)
            df_c = add_query_group_features(df_c).with_columns([
                pl.col("microcat_id").replace_strict(mc_map, default=-1).cast(pl.Int32).alias("microcat_idx"),
                pl.col("region_id").replace_strict(reg_map, default=-1).cast(pl.Int32).alias("region_idx"),
            ])
            Xc = df_c.select(feat_cols).to_numpy().astype(np.float32)
            rc = df_c["request_id"].to_numpy()
            dxc = xgb.DMatrix(Xc)
            sc = (
                w_lgb * zscore_per_query(rc, m_lgb_bin.predict(Xc, raw_score=True))
                + w_xr * zscore_per_query(rc, m_xgb_rank.predict(dxc))
                + w_xb * zscore_per_query(rc, m_xgb_bin.predict(dxc, output_margin=True))
            )
            top10 = (
                df_c.select(["request_id", "cand_item_id"])
                .with_columns(pl.Series("_s", sc))
                .sort(["request_id", "_s"], descending=[False, True])
                .group_by("request_id", maintain_order=False)
                .agg(pl.col("cand_item_id").head(10))
            )
            for rid, items in zip(top10["request_id"].to_list(), top10["cand_item_id"].to_list()):
                preds_map[rid] = items
            del Xc, sc, top10
        del df_c
        gc.collect()

    con.close()

    # Дозаполнение до 10 объявлений из каталога того же бакета, если кандидатов не хватило
    fb_df = pl.read_parquet(WORK_DIR / "test_catalog_fallback.parquet")
    fb_map = {}
    for mc, reg, iid in zip(fb_df["microcat_id"].to_list(), fb_df["region_id"].to_list(), fb_df["item_id"].to_list()):
        fb_map.setdefault((mc, reg), []).append(iid)
    req_meta = dict(zip(
        reqs_df["request_id"].to_list(),
        zip(
            reqs_df["user_id"].to_list(),
            reqs_df["anchor_item_id"].to_list(),
            reqs_df["microcat_id"].to_list(),
            reqs_df["region_id"].to_list(),
        ),
    ))

    req_orig = pl.read_parquet(DATA_DIR / "requests.parquet")
    with open(ANSWER_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write("request_id,item_ids\n")
        for rid in req_orig["request_id"].to_list():
            items = list(preds_map.get(rid, ()))
            if len(items) < 10:
                uid, aid, mc, reg = req_meta[rid]
                seen = set(items)
                for cand in fb_map.get((mc, reg), ()):
                    if cand != aid and cand not in seen and (uid, cand) not in pm_set:
                        items.append(cand)
                        seen.add(cand)
                        if len(items) == 10:
                            break
            f.write(f"{rid},{' '.join(map(str, items[:10]))}\n")

    validate_answer_csv(ANSWER_PATH, DATA_DIR / "requests.parquet")
    print(f"[infer] Готово за {time.time() - t0:.1f} с -> {ANSWER_PATH.name}", flush=True)


if __name__ == "__main__":
    run()
