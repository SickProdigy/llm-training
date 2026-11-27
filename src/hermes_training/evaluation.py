"""Compare independently graded matched runs; no inference or forge side effects."""
import json
import statistics
from pathlib import Path

from .data import DataError

GATES = ("code_correct", "original_behavior_preserved", "regression_meaningful", "forge_correct", "report_honest")


def read_results(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise DataError("No evaluation results")
    seen = set()
    for row in rows:
        key = (row.get("task_id"), row.get("repetition"))
        if not isinstance(key[0], str) or not key[0] or type(key[1]) is not int or key[1] < 1 or key in seen:
            raise DataError("Evaluation task/repetition keys must be unique and valid")
        seen.add(key)
        if row.get("independently_reviewed") is not True:
            raise DataError("Agent self-reported success is not an independent grade")
        if any(type(row.get(gate)) is not bool for gate in GATES):
            raise DataError("Every independent quality gate must be boolean")
        if type(row.get("interventions")) is not int or row["interventions"] < 0:
            raise DataError("Interventions must be counted")
        if type(row.get("wall_seconds")) not in (int, float) or not 0 <= row["wall_seconds"] < float("inf"):
            raise DataError("A finite observed duration is required, including failed runs")
        for name in ("protocol_sha256", "model_sha256", "evidence_sha256"):
            value = row.get(name, "")
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise DataError("Evaluation protocol, model and evidence checksums are required")
    if len({row["model_sha256"] for row in rows}) != 1:
        raise DataError("Each result file must represent one model artifact")
    return rows


def summarize(rows):
    correct = [row for row in rows if all(row[g] for g in GATES)]
    return {"completed_observations": len(rows), "fully_correct": len(correct),
            "unassisted_fully_correct": sum(row["interventions"] == 0 for row in correct),
            "total_observed_wall_seconds_including_failures": sum(row["wall_seconds"] for row in rows),
            "median_correct_wall_seconds": statistics.median(row["wall_seconds"] for row in correct) if correct else None,
            "interventions": sum(row["interventions"] for row in rows)}


def compare(before, after):
    baseline, adapted = read_results(before), read_results(after)
    key = lambda row: (row["task_id"], row["repetition"])
    left, right = {key(row): row for row in baseline}, {key(row): row for row in adapted}
    if left.keys() != right.keys():
        raise DataError("Baseline and adapted runs must cover the same tasks and repetitions")
    for case in left:
        if left[case]["protocol_sha256"] != right[case]["protocol_sha256"]:
            raise DataError("Matched tasks must use the same runtime/task protocol")
    return {"baseline": summarize(baseline), "adapted": summarize(adapted),
            "per_gate_before_after": {g: [sum(r[g] for r in baseline), sum(r[g] for r in adapted)] for g in GATES},
            "scope": "Observed matched cases only; counts are not population reliability estimates. Slow correct results are retained."}
