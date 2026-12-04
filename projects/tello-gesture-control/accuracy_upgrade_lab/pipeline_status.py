"""정확도·성능 개선 파이프라인의 현재 준비 상태를 통합 판정한다."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .audit_dataset import audit


ROOT = Path(__file__).resolve().parent
REQUIRED_FILES = (
    "config.json", "collect_dataset.py", "prepare_dataset.py",
    "train_custom_gesture_model.ipynb", "benchmark_model.py",
    "evaluate_predictions.py", "tune_thresholds.py", "runtime_config.json",
    "hybrid_core.py", "hybrid_signal_test.py", "hybrid_rc_adapter.py",
    "profile_inference.py", "audit_dataset.py", "record_motion_calibration.py",
    "tune_motion_parameters.py", "adaptive_runtime.py", "evaluate_command_timeline.py",
    "training_experiments.json", "benchmark_candidates.py", "select_model_candidate.py",
    "import_hagrid_subset.py",
)
HARDWARE_FIELDS = (
    "tello_sdk_connection", "battery_query", "rc_mapping_without_takeoff",
    "low_altitude_start_hover_land", "hand_loss_hover", "hand_loss_auto_land",
    "watchdog_land", "emergency_keys", "all_11_gestures_low_altitude",
)


def load_json(path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def run_tests(project_root):
    command = [
        sys.executable, "-m", "unittest",
        "accuracy_upgrade_lab.test_hybrid_core",
        "accuracy_upgrade_lab.test_tune_thresholds",
        "accuracy_upgrade_lab.test_audit_dataset",
        "accuracy_upgrade_lab.test_hybrid_rc_adapter",
        "accuracy_upgrade_lab.test_tune_motion_parameters",
        "accuracy_upgrade_lab.test_adaptive_runtime",
        "accuracy_upgrade_lab.test_evaluate_command_timeline",
        "accuracy_upgrade_lab.test_prepare_dataset",
        "accuracy_upgrade_lab.test_select_model_candidate",
        "accuracy_upgrade_lab.test_import_hagrid_subset",
    ]
    completed = subprocess.run(command, cwd=str(project_root), text=True, capture_output=True, check=False)
    output = (completed.stdout + "\n" + completed.stderr).strip()
    return completed.returncode == 0, output[-4000:]


def build_status(root=ROOT, execute_tests=True):
    root = Path(root)
    project_root = root.parent
    missing_files = [name for name in REQUIRED_FILES if not (root / name).exists()]
    tests_passed, test_output = run_tests(project_root) if execute_tests else (None, "not executed")
    dataset = audit(root)
    custom_model = root / "exported_model" / "gesture_recognizer.task"
    runtime = load_json(root / "runtime_config.json", {})
    evaluation = load_json(root / "evaluation_report.json", {})
    timeline_evaluation = load_json(root / "command_timeline_report.json", {})
    performance = load_json(root / "performance_baseline.json", {})
    hardware = load_json(root / "hardware_validation.json", {})

    thresholds_ready = bool(runtime.get("tuning", {}).get("safety_gate_passed", False))
    motion_calibration_ready = bool(runtime.get("motion_calibration", {}).get("gates_passed", False))
    evaluation_ready = bool(evaluation.get("approved_for_simulation_integration", False))
    timeline_ready = bool(timeline_evaluation.get("approved_for_simulation_integration", False))
    performance_ready = bool(
        performance.get("source", {}).get("contains_hand", False)
        and performance.get("recommended_start_profile")
    )
    hardware_ready = all(hardware.get(field) is True for field in HARDWARE_FIELDS)
    stages = {
        "tooling_ready": not missing_files and tests_passed is True,
        "dataset_ready": dataset["ready_for_training"],
        "custom_model_exported": custom_model.exists(),
        "thresholds_tuned_and_safe": thresholds_ready,
        "personal_motion_calibration_ready": motion_calibration_ready,
        "offline_test_evaluation_passed": evaluation_ready,
        "end_to_end_timeline_evaluation_passed": timeline_ready,
        "real_hand_performance_profiled": performance_ready,
    }
    simulation_ready = all(stages.values())
    stages["simulation_integration_ready"] = simulation_ready
    stages["hardware_validation_complete"] = hardware_ready
    stages["real_flight_integration_ready"] = simulation_ready and hardware_ready
    next_actions = []
    if not stages["dataset_ready"]:
        next_actions.append("collect and audit independent gesture sessions")
    if stages["dataset_ready"] and not stages["custom_model_exported"]:
        next_actions.append("train and export custom gesture_recognizer.task")
    if stages["custom_model_exported"] and not thresholds_ready:
        next_actions.append("benchmark validation split and tune class thresholds")
    if not motion_calibration_ready:
        next_actions.append("record and apply personal depth/horizontal calibration")
    if stages["custom_model_exported"] and not evaluation_ready:
        next_actions.append("evaluate untouched test split")
    if not timeline_ready:
        next_actions.append("record and evaluate a labeled end-to-end command timeline")
    if stages["custom_model_exported"] and not performance_ready:
        next_actions.append("profile inference with representative real-hand images")
    if simulation_ready and not hardware_ready:
        next_actions.append("perform staged hardware validation")
    return {
        "stages": stages,
        "missing_required_files": missing_files,
        "unit_tests": {"passed": tests_passed, "tail": test_output},
        "dataset": {"ready": dataset["ready_for_training"], "gates": dataset["gates"]},
        "custom_model": str(custom_model),
        "runtime_safety_gate": thresholds_ready,
        "motion_calibration_gate": motion_calibration_ready,
        "offline_evaluation_gate": evaluation_ready,
        "command_timeline_gate": timeline_ready,
        "performance_real_hand_gate": performance_ready,
        "hardware": {field: hardware.get(field, False) for field in HARDWARE_FIELDS},
        "next_actions": next_actions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "pipeline_status.json")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    status = build_status(args.root, execute_tests=not args.skip_tests)
    args.output.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(status["stages"], ensure_ascii=False, indent=2))
    print("Next actions:")
    for action in status["next_actions"]:
        print("-", action)
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
