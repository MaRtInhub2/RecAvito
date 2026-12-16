"""Построение временных сплитов без утечек и базового i2i-графа по каждой отсечке."""
import time
import duckdb

from src.config import CAT_PATH, DAY_US, HIST_PATH, HOUR_US, SPLITS, WORK_DIR, make_con


def build_split(con: duckdb.DuckDBPyConnection, t_cutoff_us: int, tag: str) -> None:
    """Формирует запросы из окна (T-6ч, T] и таргеты (first_text_message) в (T, T+24ч]."""
    req_out = WORK_DIR / f"split_{tag}_reqs.parquet"
    truth_out = WORK_DIR / f"split_{tag}_truth.parquet"
    if req_out.exists() and truth_out.exists():
        print(f"[splits] {tag}: используем кэш", flush=True)
        return

    t0 = time.time()
    # Метаданные берём из catalog.parquet, т.к. в history.parquet категория/регион могут устаревать
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE _tmp_reqs AS
    WITH cat AS (
        SELECT item_id, microcat_id, region_id, location_id
        FROM read_parquet('{CAT_PATH}')
    ),
    v6 AS (
        SELECT
            h.user_id, c.microcat_id, c.region_id, c.location_id AS anchor_location_id,
            h.item_id AS anchor_item_id, h.event_time_offset_us AS anchor_view_offset_us,
            ROW_NUMBER() OVER (
                PARTITION BY h.user_id, c.microcat_id, c.region_id
                ORDER BY h.event_time_offset_us DESC, h.item_id DESC
            ) AS rn
        FROM read_parquet('{HIST_PATH}') h
        JOIN cat c ON h.item_id = c.item_id
        WHERE h.event_type = 'view'
          AND h.event_time_offset_us > {t_cutoff_us - 6 * HOUR_US}
          AND h.event_time_offset_us <= {t_cutoff_us}
    )
    SELECT
        's_{tag}_' || CAST(user_id AS VARCHAR) || '_' || CAST(anchor_item_id AS VARCHAR) AS request_id,
        user_id, anchor_item_id, anchor_view_offset_us, microcat_id, region_id, anchor_location_id
    FROM v6 WHERE rn = 1;

    COPY (
        WITH cat AS (SELECT item_id, microcat_id, region_id FROM read_parquet('{CAT_PATH}')),
        future_msg AS (
            SELECT DISTINCT h.user_id, h.item_id AS target_item_id, c.microcat_id, c.region_id
            FROM read_parquet('{HIST_PATH}') h
            JOIN cat c ON h.item_id = c.item_id
            WHERE h.event_type = 'first_text_message'
              AND h.event_time_offset_us > {t_cutoff_us}
              AND h.event_time_offset_us <= {t_cutoff_us + DAY_US}
        ),
        past_msg AS (
            SELECT DISTINCT user_id, item_id
            FROM read_parquet('{HIST_PATH}')
            WHERE event_type = 'first_text_message'
              AND event_time_offset_us <= {t_cutoff_us}
              AND user_id IN (SELECT DISTINCT user_id FROM future_msg)
        )
        SELECT r.request_id, r.user_id, f.target_item_id
        FROM _tmp_reqs r
        JOIN future_msg f
          ON r.user_id = f.user_id AND r.microcat_id = f.microcat_id AND r.region_id = f.region_id
        LEFT JOIN past_msg pm
          ON r.user_id = pm.user_id AND f.target_item_id = pm.item_id
        WHERE f.target_item_id != r.anchor_item_id AND pm.item_id IS NULL
    ) TO '{truth_out.as_posix()}' (FORMAT PARQUET);

    COPY (
        SELECT r.* FROM _tmp_reqs r
        SEMI JOIN read_parquet('{truth_out.as_posix()}') t ON r.request_id = t.request_id
    ) TO '{req_out.as_posix()}' (FORMAT PARQUET);
    """)
    print(f"[splits] {tag}: готово за {time.time() - t0:.1f} с", flush=True)


def build_split_i2i(con: duckdb.DuckDBPyConnection, t_cutoff_us: int, tag: str) -> None:
    """Строит граф похожести объявлений внутри (microcat_id, region_id) строго по истории <= T."""
    out_i2i = WORK_DIR / f"i2i_{tag}.parquet"
    if out_i2i.exists():
        print(f"[i2i] {tag}: используем кэш", flush=True)
        return

    t0 = time.time()
    reqs_p = (WORK_DIR / f"split_{tag}_reqs.parquet").as_posix()
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE _ui_graph AS
    WITH cat AS (SELECT item_id, microcat_id, region_id, location_id FROM read_parquet('{CAT_PATH}')),
    agg AS (
        SELECT
            h.user_id, c.microcat_id, c.region_id, c.location_id, h.item_id,
            MAX(h.event_time_offset_us) AS last_t,
            COUNT(*) FILTER (WHERE h.event_type = 'view') AS n_view,
            MAX(CASE WHEN h.event_type = 'favorite' THEN 1 ELSE 0 END) AS has_fav,
            MAX(CASE WHEN h.event_type = 'first_text_message' THEN 1 ELSE 0 END) AS has_msg
        FROM read_parquet('{HIST_PATH}') h
        JOIN cat c ON h.item_id = c.item_id
        WHERE h.event_time_offset_us <= {t_cutoff_us}
        GROUP BY 1, 2, 3, 4, 5
    ),
    ranked AS (
        SELECT *,
               COUNT(*) OVER (PARTITION BY user_id, microcat_id, region_id) AS u_bucket_cnt,
               ROW_NUMBER() OVER (PARTITION BY user_id, microcat_id, region_id ORDER BY last_t DESC) AS rn_u
        FROM agg
    )
    SELECT
        user_id, microcat_id, region_id, location_id, item_id,
        last_t, n_view, has_fav, has_msg, u_bucket_cnt,
        ((CASE WHEN has_msg = 1 THEN 6.0 WHEN has_fav = 1 THEN 3.0 ELSE 1.0 END
          + 0.25 * LN(1.0 + n_view))
         * EXP(-({t_cutoff_us} - last_t) / (14.0 * {DAY_US})))::FLOAT AS w_ui,
        -- Штраф за слишком активных пользователей (чтобы не размывали связи между товарами)
        (1.0 / LN(2.0 + u_bucket_cnt))::FLOAT AS hub_w,
        (1.0 / (1.0 + 0.35 * u_bucket_cnt))::FLOAT AS swing_w
    FROM ranked WHERE rn_u <= 60;

    CREATE OR REPLACE TEMP TABLE _source_items AS
    WITH r AS (SELECT request_id, user_id, anchor_item_id, microcat_id, region_id FROM read_parquet('{reqs_p}')),
    cat AS (SELECT item_id, microcat_id, region_id FROM read_parquet('{CAT_PATH}')),
    u_ev AS (
        SELECT h.user_id, h.item_id, h.event_time_offset_us, c.microcat_id, c.region_id
        FROM read_parquet('{HIST_PATH}') h
        JOIN cat c ON h.item_id = c.item_id
        WHERE h.event_time_offset_us <= {t_cutoff_us}
          AND h.user_id IN (SELECT DISTINCT user_id FROM r)
    ),
    uh AS (
        SELECT r.request_id, h.item_id AS hist_item_id, MAX(h.event_time_offset_us) AS last_t
        FROM r JOIN u_ev h ON r.user_id = h.user_id AND r.microcat_id = h.microcat_id AND r.region_id = h.region_id
        GROUP BY 1, 2
    ),
    uh_rn AS (
        SELECT hist_item_id, ROW_NUMBER() OVER (PARTITION BY request_id ORDER BY last_t DESC) AS rn_h FROM uh
    )
    SELECT DISTINCT anchor_item_id AS item_id FROM r
    UNION
    SELECT DISTINCT hist_item_id AS item_id FROM uh_rn WHERE rn_h <= 20;

    CREATE OR REPLACE TEMP TABLE _item_norms AS
    SELECT
        item_id,
        SUM(w_ui * w_ui)::FLOAT AS norm_all,
        COUNT(*)::FLOAT AS deg_all,
        SUM(CASE WHEN last_t > {t_cutoff_us - 3 * DAY_US} THEN w_ui * w_ui ELSE 0.0 END)::FLOAT AS norm_3d
    FROM _ui_graph GROUP BY item_id;

    COPY (
        WITH ui_a AS (SELECT u.* FROM _ui_graph u SEMI JOIN _source_items s ON u.item_id = s.item_id),
        pairs AS (
            SELECT
                a.item_id AS src_item_id, b.item_id AS dst_item_id,
                COUNT(*)::INT AS co_cnt,
                SUM(a.w_ui * b.w_ui * a.hub_w / (1.0 + ABS(a.last_t - b.last_t) / {DAY_US}.0))::FLOAT AS co_broad,
                SUM(a.w_ui * b.w_ui * a.swing_w / (1.0 + ABS(a.last_t - b.last_t) / {HOUR_US}.0))::FLOAT AS co_sess,
                -- Направленный сигнал: после просмотра a юзер чаще пишет или добавляет b в избранное
                SUM(
                    (CASE WHEN b.has_msg = 1 THEN 3.0 WHEN b.has_fav = 1 THEN 1.0 ELSE 0.0 END)
                    * (CASE WHEN b.last_t >= a.last_t - {HOUR_US} THEN 1.0 ELSE 0.35 END)
                    * a.hub_w / (1.0 + ABS(a.last_t - b.last_t) / {DAY_US}.0)
                )::FLOAT AS co_v2m,
                SUM(
                    CASE WHEN a.last_t > {t_cutoff_us - 3 * DAY_US} AND b.last_t > {t_cutoff_us - 3 * DAY_US}
                         THEN a.w_ui * b.w_ui * a.hub_w / (1.0 + ABS(a.last_t - b.last_t) / {DAY_US}.0)
                         ELSE 0.0 END
                )::FLOAT AS co_3d,
                MAX(CASE WHEN a.location_id = b.location_id THEN 1 ELSE 0 END)::TINYINT AS same_loc_ab
            FROM ui_a a
            JOIN _ui_graph b
              ON a.user_id = b.user_id AND a.microcat_id = b.microcat_id
             AND a.region_id = b.region_id AND a.item_id != b.item_id
            WHERE ABS(a.last_t - b.last_t) <= {21 * DAY_US}
            GROUP BY 1, 2
        ),
        scored AS (
            SELECT
                p.src_item_id, p.dst_item_id, p.co_cnt, p.same_loc_ab,
                (p.co_broad / (SQRT(na.norm_all * nb.norm_all) + 5.0))::FLOAT AS sim_cos,
                (p.co_sess  / (SQRT(na.norm_all * nb.norm_all) + 3.0))::FLOAT AS sim_sess,
                (p.co_v2m   / (SQRT(na.deg_all * (nb.deg_all + 5.0)) + 2.0))::FLOAT AS sim_v2m,
                (p.co_broad / (na.norm_all + 10.0))::FLOAT AS sim_cond,
                (p.co_3d    / (SQRT(na.norm_3d * nb.norm_3d) + 3.0))::FLOAT AS sim_recent
            FROM pairs p
            JOIN _item_norms na ON p.src_item_id = na.item_id
            JOIN _item_norms nb ON p.dst_item_id = nb.item_id
        ),
        ranked AS (
            SELECT *,
                   ((sim_cos + 1.5 * sim_sess + 1.5 * sim_v2m + 0.6 * sim_cond + 0.4 * sim_recent)
                    * (CASE WHEN same_loc_ab = 1 THEN 1.50 ELSE 1.0 END))::FLOAT AS i2i_score,
                   ROW_NUMBER() OVER (
                       PARTITION BY src_item_id
                       ORDER BY (sim_cos + 1.5 * sim_sess + 1.5 * sim_v2m + 0.6 * sim_cond + 0.4 * sim_recent)
                                * (CASE WHEN same_loc_ab = 1 THEN 1.50 ELSE 1.0 END) DESC
                   ) AS i2i_rank
            FROM scored
        )
        SELECT * FROM ranked WHERE i2i_rank <= 120
    ) TO '{out_i2i.as_posix()}' (FORMAT PARQUET);
    """)
    print(f"[i2i] {tag}: готово за {time.time() - t0:.1f} с", flush=True)


def run() -> None:
    con = make_con()
    for tag, t_cut in SPLITS:
        build_split(con, t_cut, tag)
        build_split_i2i(con, t_cut, tag)
    con.close()


if __name__ == "__main__":
    run()
