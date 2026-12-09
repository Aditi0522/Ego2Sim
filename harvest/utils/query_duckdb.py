"""Query the Parquet outputs with DuckDB (no database file needed)."""
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "harvest" / "output"
META = ROOT / "data_audit" / "egodex" / "selection" / "metadata.parquet"

con = duckdb.connect()
con.execute(f"CREATE VIEW metadata AS SELECT * FROM read_parquet('{META}')")
con.execute(f"CREATE VIEW decisions AS SELECT * FROM read_parquet('{OUT}/hard_filter_decisions.parquet')")
con.execute(f"CREATE VIEW scores AS SELECT * FROM read_parquet('{OUT}/selection_scores.parquet')")
con.execute(f"CREATE VIEW registry AS SELECT * FROM read_parquet('{OUT}/column_registry.parquet')")

queries = {
    "Selected clips per task": """
        SELECT task, count(*) AS n, round(avg(final_score), 3) AS mean_score
        FROM scores WHERE selection_status = 'selected'
        GROUP BY task ORDER BY n DESC""",
    "Top 10 clips": """
        SELECT s.clip_id, s.task, s.final_score, d.flags
        FROM scores s JOIN decisions d USING (clip_id)
        WHERE s.selection_status = 'selected'
        ORDER BY s.final_score DESC LIMIT 10""",
    "Rejections that depend on a model prediction": """
        SELECT clip_id, reject_reasons FROM decisions
        WHERE decision = 'reject' AND reject_depends_on_model""",
    "Columns by provenance status": """
        SELECT status, count(*) AS n FROM registry GROUP BY status ORDER BY n DESC""",
    "Model-derived columns (check before using as labels)": """
        SELECT "table", "column", producer FROM registry
        WHERE status = 'model_prediction'""",
}

con.execute(f"CREATE VIEW final AS SELECT * FROM read_parquet('{OUT}/metadata_final.parquet')")

# Spec example: right hand visible > 80%, blur below threshold, stable camera.
# Per-hand visibility column names depend on your MediaPipe table, so find them.
cols = [r[0] for r in con.execute("DESCRIBE final").fetchall()]
right_cols = [c for c in cols if c.startswith("mp_") and "right" in c.lower()
              and "visible" in c.lower()]
right = right_cols[0] if right_cols else "mp_hand_visible_fraction"
print(f"Using '{right}' for right-hand visibility "
      f"(candidates: {right_cols or 'none; falling back to any-hand'})")

queries["Spec example: right hand >80% visible, not blurry, stable camera"] = f"""
    SELECT clip_id, task, {right} AS right_visible, cv_blur_median,
           cv_motion_valid_fraction, final_score
    FROM final
    WHERE decision = 'keep'
      AND {right} > 0.80
      AND cv_blur_frac_below < 0.10          -- <10% frames under blur threshold
      AND cv_motion_valid_fraction >= 0.80   -- proxy for stable camera
    ORDER BY final_score DESC"""

for title, sql in queries.items():
    print(f"\n=== {title} ===")
    print(con.execute(sql).df().to_string(index=False))
