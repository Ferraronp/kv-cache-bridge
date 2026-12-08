"""Check only NVTX ranges enclosing the CUDA conversion routes."""
import json
import sqlite3

D2D = 8
ROUTE_PREFIX = "kv_experiment_convert/"


def audit(sqlite, rows):
    request = {f"{ROUTE_PREFIX}{row['id']}/{row['transfer']['route']}": row["transfer"]["d2d_bytes"]
               for row in rows if "transfer" in row}
    with sqlite3.connect(sqlite) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_MEMCPY"} <= tables:
            return {"status": "unverified", "reason": "Missing CUDA memcpy or NVTX tables"}
        fields = {r[1] for r in db.execute("PRAGMA table_info(NVTX_EVENTS)")}
        if "text" not in fields:
            return {"status": "unverified", "reason": "Missing NVTX range labels"}
        query = ("SELECT n.start,n.end,COALESCE(NULLIF(n.text,''),s.value) FROM NVTX_EVENTS n "
                 "LEFT JOIN StringIds s ON n.textId=s.id WHERE n.end>n.start"
                 if "StringIds" in tables and "textId" in fields
                 else "SELECT start,end,text FROM NVTX_EVENTS WHERE end>start")
        seen = {}
        diagnostic_bytes = {}
        metadata_bytes = {}
        for lo, hi, name in db.execute(query):
            if not name or (not name.startswith(ROUTE_PREFIX)
                            and name not in ("kv_experiment_diagnostic", "kv_experiment_metadata")):
                continue
            transfers = dict(db.execute("SELECT copyKind,sum(bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                                        "WHERE start<? AND end>? GROUP BY copyKind", (hi, lo)))
            if name in ("kv_experiment_diagnostic", "kv_experiment_metadata"):
                destination = diagnostic_bytes if name == "kv_experiment_diagnostic" else metadata_bytes
                for kind, size in transfers.items():
                    destination[kind] = destination.get(kind, 0) + size
                continue
            expected = request.get(name)
            ok = not (set(transfers) - {D2D}) and (expected is None or transfers.get(D2D, 0) == expected)
            seen.setdefault(name, []).append({"status": "passed" if ok else "failed",
                                              "expected_d2d_bytes": expected, "bytes_by_cupti_kind": transfers})
    missing = sorted(request.keys() - seen.keys())
    # An all-kernel trace with no memcpy table needs a separate verification.
    status = ("failed" if any(x["status"] == "failed" for ranges in seen.values() for x in ranges)
              else "unverified" if missing or not seen else "passed")
    return {"status": status, "scope": "NVTX transfer ranges, single device, no independent DRAM counters",
            "missing_measured_ranges": missing, "diagnostic_bytes_by_cupti_kind": diagnostic_bytes,
            "metadata_bytes_by_cupti_kind": metadata_bytes, "ranges": seen}


def read_measurements(path):
    rows = []
    if path.is_file():
        with path.open() as file:
            for line in file:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    break  # Last write can be interrupted if the process was killed.
    return rows
