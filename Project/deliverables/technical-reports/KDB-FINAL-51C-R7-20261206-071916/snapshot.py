import os
import sys
import json
import hashlib
from pathlib import Path

from kdbagent import lake

report = Path(os.environ["REPORT"])

ctx = lake.open_context(
    Path(os.environ["CONFIG"]),
    Path(os.environ["DEMO"])
)

try:
    assert ctx.team == "team-roy"

    snapshot = {}

    for table in (
        "papers", "models", "datasets",
        "trained_on", "results",
        "computations", "contested",
        "analyses"
    ):
        rows = ctx.lake.con.execute(
            "SELECT * FROM main." + table
        ).fetchall()

        records = sorted(
            hashlib.sha256(
                json.dumps(
                    row, default=str
                ).encode()
            ).hexdigest()
            for row in rows
        )

        snapshot[table] = {
            "count": len(rows),
            "hashes": records
        }

    snapshot["analysis_iris"] = sorted(
        row[0]
        for row in ctx.lake.con.execute(
            "SELECT iri FROM main.analyses"
        ).fetchall()
    )

    snapshot["action_ids"] = sorted(
        row[0]
        for row in ctx.lake.con.execute(
            "SELECT action_id FROM kdb.action_log"
        ).fetchall()
    )

    (report / sys.argv[1]).write_text(
        json.dumps(snapshot, indent=2)
    )

    print("Database snapshot: PASS")

finally:
    ctx.lake.close()
