"""Match observed CUDA transfer kinds and quant kernels against recorded handoffs."""
import sqlite3

D2D = 8  # CUPTI_ACTIVITY_MEMCPY_KIND_DTOD


def audit(path, report, captures):
    trt = {f"kv_trt_export/{row['id']}": row["snapshot"]["export"]["bytes"] for row in captures}
    placements = [
        (row["placement_payload_bytes"] if row["placement_copy_count"] else 0,
         row["placement_quant_kernels"])
        for fmt in report["formats"].values() for row in fmt["runs"]
    ]
    results = {}
    with sqlite3.connect(path) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        needed = {"NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_MEMCPY"}
        if not needed <= tables:
            return dict(status="unverified", missing_tables=sorted(needed - tables))
        columns = {r[1] for r in db.execute("PRAGMA table_info(NVTX_EVENTS)")}
        if {"text", "textId"} <= columns and "StringIds" in tables:
            sql = """SELECT n.start, n.end, COALESCE(NULLIF(n.text, ''), s.value)
                FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id WHERE n.end > n.start ORDER BY n.start"""
        elif "text" in columns:
            sql = "SELECT start,end,text FROM NVTX_EVENTS WHERE end > start ORDER BY start"
        else:
            return dict(status="unverified", reason="Cannot resolve NVTX names")
        events = {}
        for start, stop, name in db.execute(sql):
            if name in trt or name == "kv_llama_place":
                events.setdefault(name, []).append((start, stop))
        kernel = next((name for name in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL")
                       if name in tables), None)
        kernel_name = None
        if kernel:
            fields = {r[1] for r in db.execute(f"PRAGMA table_info({kernel})")}
            kernel_name = next((x for x in ("demangledName", "shortName", "mangledName") if x in fields), None)

        def evaluate(name, starts, expectation):
            if len(starts) != len(expectation):
                results[name] = dict(status="unverified", recorded=len(starts), expected=len(expectation))
                return
            rows = []
            for (lo, hi), (size, expected_kernels) in zip(starts, expectation, strict=True):
                transfers = dict(db.execute("""SELECT copyKind, sum(bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY
                    WHERE start < ? AND end > ? GROUP BY copyKind""", (hi, lo)))
                found_kernels = 0
                can_read_kernels = bool(kernel and kernel_name and "StringIds" in tables)
                if expected_kernels and can_read_kernels:
                    found_kernels = db.execute(f"""SELECT count(*) FROM {kernel} k JOIN StringIds s
                        ON k.{kernel_name}=s.id WHERE k.start < ? AND k.end > ?
                        AND s.value LIKE '%kv_quantize_f16%'""", (hi, lo)).fetchone()[0]
                has_host_copy = any(kind != D2D for kind in transfers)
                observed = transfers.get(D2D, 0)
                status = "passed"
                if has_host_copy or observed != size or (can_read_kernels and found_kernels != expected_kernels):
                    status = "failed"
                elif expected_kernels and not can_read_kernels:
                    status = "unverified"
                rows.append(dict(status=status, copy_kind_bytes=transfers, expected_d2d_bytes=size,
                                 expected_quant_kernels=expected_kernels, observed_quant_kernels=found_kernels))
            results[name] = dict(status=aggregate(rows), ranges=rows)

        for name, size in trt.items():
            evaluate(name, events.get(name, []), [(size, 0)])
        evaluate("kv_llama_place", events.get("kv_llama_place", []), placements)
    status = aggregate(list(results.values()))
    return dict(status=status, scopes=results, pipeline_status=report.get("status"))


def aggregate(rows):
    statuses = {row["status"] for row in rows}
    return "failed" if "failed" in statuses else "passed" if statuses == {"passed"} else "unverified"
