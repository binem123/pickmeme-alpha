import json
import sys
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import bf16_semantics_trace as semantics  # noqa: E402
import bf16_validation as bf16  # noqa: E402
import optimizer_parity as parity  # noqa: E402

OUT = REPO / "artifacts" / "bf16_validation_final"


def trim(track: dict) -> dict:
    rows = track["tracks"] if "tracks" in track else track
    return {"steps": len(rows) if isinstance(rows, list) else track.get("steps"),
            "worst": track.get("worst"), "tolerance": track.get("tolerance"),
            "passed": track.get("passed"),
            "first_step_exceeding_per_step_tolerance": track.get(
                "first_step_exceeding_per_step_tolerance"),
            "per_step": [{key: row[key] for key in
                            ("step", "parameter_max_abs", "parameter_rel_l2",
                             "parameter_rms_rel", "first_moment_max_abs",
                             "first_moment_max_rel", "second_moment_max_abs",
                             "second_moment_max_rel", "loss_abs", "loss_rel", "finite")}
                         for row in rows] if isinstance(rows, list) else []}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    fp32_run = parity.run(layers=3, steps=4, moment_dtype="fp32")
    fp32 = parity.verdict(fp32_run["tracks"], parity.TOL["parameter"],
                            parity.TOL["moment"], parity.TOL["loss"])
    (OUT / "fp32_parity.json").write_text(
        json.dumps({"verdict": fp32, "per_step": fp32_run["tracks"]}, indent=2,
                    ensure_ascii=False, default=str), encoding="utf-8")

    trace = semantics.trace()
    (OUT / "bf16_one_step_trace.json").write_text(
        json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")

    drift = {str(steps): trim(bf16.drift(steps)) for steps in bf16.STEPS}
    (OUT / "bf16_drift.json").write_text(
        json.dumps({"tolerance_spec": "artifacts/bf16_validation/bf16_tolerance_spec.json",
                      "runs": drift}, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")

    resume_cases = {"8_4": bf16.resume(8, 4),
                    "32_16": bf16.resume(32, 16),
                    "8_4_one_block": bf16.resume(8, 4, layers=1),
                    "8_4_partial": bf16.resume(8, 4, layers=2)}
    resume_trimmed = {name: {"steps": case["steps"], "resume_at": case["resume_at"],
                                "layers": case["layers"],
                                "step_count_equal": case["step_count_equal"],
                                "parameters_bit_equal": case["parameters_bit_equal"],
                                "difference_vs_continuous": case["difference_vs_continuous"],
                                "passed": case["passed"]}
                        for name, case in resume_cases.items()}
    (OUT / "bf16_resume_ab.json").write_text(
        json.dumps(resume_trimmed, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    checks = {"fp32_parity": bool(fp32["pass"]),
              "bf16_one_step_trace": trace["first_differing_stage"] is None,
              "drift_1": drift["1"]["passed"], "drift_4": drift["4"]["passed"],
              "drift_8": drift["8"]["passed"], "drift_32": drift["32"]["passed"],
              "drift_64": drift["64"]["passed"],
              "resume_8_4": resume_trimmed["8_4"]["passed"],
              "resume_32_16": resume_trimmed["32_16"]["passed"],
              "resume_one_block": resume_trimmed["8_4_one_block"]["passed"],
              "resume_partial": resume_trimmed["8_4_partial"]["passed"]}
    decision = "PASS" if all(checks.values()) else "BLOCKED"
    lines = ["# BF16 validation rerun", "", f"Decision: BF16 VALIDATION: {decision}", "",
             "| Test | Result |", "|---|---|"]
    for name, value in checks.items():
        lines.append(f"| {name} | {'PASS' if value else 'FAIL'} |")
    lines += ["", "## Drift (per N, from the locked tolerance spec)", "",
              "| N | Param max abs | Param rel L2 | Param RMS rel | First moment rel | "
              "Second moment rel | Loss rel | Pass |", "|---|---|---|---|---|---|---|---|"]
    for steps in map(str, bf16.STEPS):
        row = drift[steps]["worst"]
        lines.append(f"| {steps} | {row.get('parameter_max_abs')} | {row['parameter_rel_l2']} | "
                     f"{row['parameter_rms_rel']} | {row['first_moment_max_rel']} | "
                     f"{row['second_moment_max_rel']} | {row['loss_rel']} | "
                     f"{drift[steps]['passed']} |")
    lines += ["", "## Resume A/B and FP32", ""]
    for name, case in resume_trimmed.items():
        lines.append(f"- {name}: pass {case['passed']}, step counter equal "
                     f"{case['step_count_equal']}, params bit exact "
                     f"{case['parameters_bit_equal']}")
    lines.append(f"- fp32 parity: {checks['fp32_parity']}")
    lines += ["", "No tolerance was widened, no optimizer or BF16 code was changed in this "
              "rerun, and no training was started."]
    (OUT / "final_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"decision": decision, "checks": checks,
                      "fp32": fp32["worst"], "trace_first_difference": trace[
                          "first_differing_stage"],
                      "drift": {steps: {"pass": drift[steps]["passed"],
                                          "param_rel_l2": drift[steps]["worst"]["parameter_rel_l2"],
                                          "moment_rel": max(drift[steps]["worst"][
                                              "first_moment_max_rel"],
                                              drift[steps]["worst"]["second_moment_max_rel"]),
                                          "loss_rel": drift[steps]["worst"]["loss_rel"],
                                          "tolerance": drift[steps]["tolerance"]}
                                for steps in map(str, bf16.STEPS)},
                      "resume": {name: {"pass": case["passed"],
                                          "param_rel_l2": case["difference_vs_continuous"][
                                              "parameter_rel_l2"],
                                          "loss_rel": case["difference_vs_continuous"]["loss_rel"]}
                                for name, case in resume_trimmed.items()}}, indent=2))
    return 0 if decision == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
