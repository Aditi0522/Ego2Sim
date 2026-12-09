"""query the Parquet outputs with DuckDB (no database file needed)."""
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

for title, sql in queries.items():
    print(f"\n=== {title} ===")
    print(con.execute(sql).df().to_string(index=False))
