"""Build the workbench bundle.

    python -m codenames.app.build --output-dir output --out app/data
    python -m codenames.app.build --models mistral --max-boards 20 --n-boot 200   # quick dev run

Writes ``manifest.json``, ``board_index.json``, ``aggregates/<model>.json`` and
``boards/<model>/<row_id>.json`` under ``--out`` (layout and fields:
``codenames.app.schema``), then runs the ledger checks of
``codenames.app.validate`` and exits 1 if any fails. A rebuild picks up any
new run file it recognises (e.g. ``llama_causal_equalise_sweep_no_social.parquet``)
with no code change. The previous bundle's board files for a model are
removed before that model's files are written, so the tree never mixes builds.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from typing import Dict, List, Optional, Sequence

from . import bundle as B
from . import schema as S
from . import validate as V
from .transforms import jsonable


def _dump(path: str, obj) -> int:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    os.replace(tmp, path)
    return os.path.getsize(path)


def board_index(corpus, results: Dict[str, Dict]) -> Dict[str, object]:
    rows = []
    for r in corpus.itertuples(index=False):
        rid = int(r.row_id)
        rec = {"row_id": rid, "hint": str(r.output), "targets": list(r.targets),
               "black": list(r.black), "candidates": list(r.candidates), "models": {}}
        for m, res in results.items():
            rec["models"][m] = res["index"][rid]
        rows.append(rec)
    return {"schema": S.SCHEMA_VERSION, "condition": B.CONDITION, "n_turns": len(rows),
            "models": list(results), "turns": rows}


def manifest(results, checks, build_seconds, args, sizes) -> Dict[str, object]:
    models = {}
    for m, res in results.items():
        spec = res["spec"]
        src = res["sources"]
        models[m] = {
            "label": spec.label, "hf_id": spec.hf_id, "n_layers": spec.n_layers,
            "n_states": spec.n_states, "peaks": list(spec.peaks),
            "chat_template": spec.strategy, "available": res["available"],
            "n_board_files": len(res["boards"]),
            "showcase_row_ids": sorted(res["boards"]),
            "notes": res["notes"], "missing": src.missing,
            "sources": {k: B._file_record(p) for k, p in sorted(src.used.items())},
            "build_seconds": round(res["seconds"], 1),
        }
    return {
        "schema": S.SCHEMA_VERSION,
        "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "build_seconds": round(build_seconds, 1),
        "condition": B.CONDITION,
        "seed": B.SEED,
        "args": {"output_dir": args.output_dir, "n_boot": args.n_boot,
                 "n_boot_small": args.n_boot_small, "top_k": args.top_k,
                 "max_boards": args.max_boards},
        "models": models,
        "files": {"board_index": S.BOARD_INDEX,
                  "aggregates": {m: f"{S.AGGREGATES_DIR}/{m}.json" for m in results},
                  "boards": {m: f"{S.BOARDS_DIR}/{m}/{{row_id}}.json" for m in results}},
        "sizes_bytes": sizes,
        "validation": _validation_block(checks),
    }


def _validation_block(checks) -> Dict[str, object]:
    return {"n_checks": len(checks),
            "n_pass": sum(c["status"] == "pass" for c in checks),
            "n_fail": sum(c["status"] == "FAIL" for c in checks),
            "n_skipped": sum(c["status"] == "skipped" for c in checks),
            "checks": checks}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--out", default=os.path.join("app", "data"))
    ap.add_argument("--models", default="mistral,qwen,llama")
    ap.add_argument("--n-boot", type=int, default=10_000,
                    help="bootstrap draws for patching cells and the rotation sweep/dose "
                         "(the paper's 10,000)")
    ap.add_argument("--n-boot-small", type=int, default=2_000,
                    help="bootstrap draws for the cumulative and gate rotation runs "
                         "(the ledger's 2,000)")
    ap.add_argument("--top-k", type=int, default=5, help="vocabulary tokens per lens layer (0: none)")
    ap.add_argument("--max-boards", type=int, default=None,
                    help="dev only: cap the showcase board files per model")
    ap.add_argument("--no-fail", action="store_true",
                    help="write everything and report, but exit 0 on failed checks")
    ap.add_argument("--recheck", action="store_true",
                    help="re-judge the stored check results against the current expectations "
                         "and rewrite manifest.json, without rebuilding")
    args = ap.parse_args(argv)

    if args.recheck:
        path = os.path.join(args.out, S.MANIFEST)
        with open(path, encoding="utf-8") as fh:
            man = json.load(fh)
        checks = V.recheck(man["validation"]["checks"])
        man["validation"] = _validation_block(checks)
        _dump(path, man)
        print(V.format_checks(checks))
        v = man["validation"]
        print(f"recheck: {v['n_pass']} pass, {v['n_fail']} FAIL, {v['n_skipped']} skipped")
        return 1 if v["n_fail"] and not args.no_fail else 0

    t0 = time.time()
    log = lambda msg: print(msg, flush=True)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    corpus = B.load_corpus(args.output_dir)
    results: Dict[str, Dict] = {}
    sizes: Dict[str, int] = {}
    for m in models:
        spec = B.MODELS[m]
        log(f"[{m}] building")
        res = B.build_model(spec, corpus, args.output_dir, n_boot=args.n_boot,
                            n_boot_small=args.n_boot_small, top_k=args.top_k,
                            max_boards=args.max_boards, log=log)
        results[m] = res
        bdir = os.path.join(args.out, S.BOARDS_DIR, m)
        if os.path.isdir(bdir):
            shutil.rmtree(bdir)
        total = 0
        for rid, doc in res["boards"].items():
            total += _dump(os.path.join(bdir, f"{rid}.json"), jsonable(doc))
        sizes[f"{S.BOARDS_DIR}/{m}"] = total
        sizes[f"{S.AGGREGATES_DIR}/{m}.json"] = _dump(
            os.path.join(args.out, S.AGGREGATES_DIR, f"{m}.json"),
            jsonable({"schema": S.SCHEMA_VERSION, **res["aggregates"]}))
        res["boards"] = {k: None for k in res["boards"]}      # free memory, keep ids
        log(f"[{m}] done in {res['seconds']:.0f}s; boards {total / 1e6:.1f} MB")
    sizes[S.BOARD_INDEX] = _dump(os.path.join(args.out, S.BOARD_INDEX),
                                 jsonable(board_index(corpus, results)))
    checks = V.run_checks(results)
    man = manifest(results, checks, time.time() - t0, args, sizes)
    _dump(os.path.join(args.out, S.MANIFEST), jsonable(man))
    print(V.format_checks(checks))
    v = man["validation"]
    print(f"validation: {v['n_pass']} pass, {v['n_fail']} FAIL, {v['n_skipped']} skipped; "
          f"total {sum(sizes.values()) / 1e6:.1f} MB in {man['build_seconds']:.0f}s -> {args.out}")
    if v["n_fail"] and not args.no_fail:
        print("VALIDATION FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
