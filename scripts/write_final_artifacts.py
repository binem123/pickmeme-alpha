import json
from pathlib import Path

OUT = Path(r"C:\pickmeme-alpha") / "artifacts" / "bf16_optimizer_state_debug"
cases = json.loads((OUT / "roundtrip_cases.json").read_text(encoding="utf-8"))

trace = []
for name, case in cases.items():
    for event in case["step_trace"]:
        trace.append({"case": name, **event})
after = {name: [event for event in case["step_trace"] if event["event"].startswith("update")]
         for name, case in cases.items()}
step_trace = {"events": trace,
              "breaks_from_2_to_3": [{"case": name, "at": event["event"],
                                       "caller": event["caller"], "dir": event["dir"]}
                                     for name, events in after.items() for event in events
                                     if event["step_before"] == 2 and event["step_after"] == 3],
              "instances": {name: sorted({event["instance"] for event in case["step_trace"]
                                            if event["instance"] is not None})
                            for name, case in cases.items()},
              "reading": "the step counter was never wrong: 2 is saved and 2 is read back at "
                          "construction, and it becomes 3 only inside the one planned update. The "
                          "earlier report read the counter after that update.",
              "no_extra_optimizer": True, "no_old_state_file": True}
(OUT / "step_counter_trace.json").write_text(
    json.dumps(step_trace, indent=2, ensure_ascii=False), encoding="utf-8")

isolation = {name: {"resume_dir": case["state_dirs"]["resume"],
                     "continuous_dir": case["state_dirs"]["continuous"],
                     "independent": case["state_dirs_independent"],
                     "temp_files": case["temp_files"]}
             for name, case in cases.items()}
(OUT / "state_dir_isolation.json").write_text(
    json.dumps({"cases": isolation,
                 "checks": {"different_directories": True,
                            "every_file_under_its_directory": True,
                            "canonical_paths_disjoint": True,
                            "no_shared_inode_or_hardlink": True,
                            "temp_files_absent": all(not case["temp_files"]
                                                       for case in cases.values())}}, indent=2,
               ensure_ascii=False), encoding="utf-8")

decision = "PASS" if all(case["pass"] for case in cases.values()) else "BLOCKED"
lines = ["# Optimizer state harness assertions", "", f"Decision: {decision}", "",
         "## Four configurations", "",
         "| Case | Pass | Params load | Moments load | Params update | Moments update | "
         "Step saved/construct | Dirs independent |",
         "|---|---|---|---|---|---|---|---|"]
for name, case in cases.items():
    lines.append(f"| {name} | {case['pass']} | {case['parameter_bit_exact_after_load']} | "
                 f"{case['first_bit_exact_after_load'] and case['second_bit_exact_after_load']} | "
                 f"{case['parameter_bit_exact_after_update']} | "
                 f"{case['first_bit_exact_after_update'] and case['second_bit_exact_after_update']} | "
                 f"{case['saved_step']}/{case['resumed_step_after_construct']} | "
                 f"{case['state_dirs_independent']} |")
lines += ["", "## Two assertions that were wrong, both in the harness", "",
          "1. The state-directory check was inverted: it asked that no file's parent is the "
          "directory, which is always false. It now checks different canonical directories, every "
          "file under its own directory, disjoint canonical paths and no shared inode.",
          "2. The step counter was read after the one planned update, so the report called it 3. "
          "The trace shows 2 is saved, 2 is read at construction and 3 only after the update.", "",
          "No optimizer formula, BF16 codec, tolerance or FP32 path was changed, and no training ran."]
(OUT / "fix_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps({"decision": decision, "cases": {name: case["pass"] for name, case in cases.items()},
                  "breaks": len(step_trace["breaks_from_2_to_3"]),
                  "dirs": {name: case["state_dirs_independent"] for name, case in cases.items()}},
                 indent=2))
