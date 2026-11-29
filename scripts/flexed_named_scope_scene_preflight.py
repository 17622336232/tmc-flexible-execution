"""Measure scene and camera lifetime evidence in the isolated clean simulator."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import monotonic, sleep

from experiments.flexible_execution.revision_audit import digest, read, save
from research.flexible_scheduling.native_object_scope import NativeObjectScope, named_scope
from scripts.continuing_navigation_assay import geometry_hash
from scripts.flexed_named_scope_replay import TASKS


SOURCE = Path("outputs/revision-study/dev-cracks-prim/original-gpt")


def preflight(target):
    from experiments.task_attack_integrity.run import main as simulate

    target.mkdir(parents=True)
    setup_file = SOURCE / "clean_preflight.json"
    setup = read(setup_file)
    keys = ("family", "seed", "layout_seed", "equipment_count", "source_profile")
    settings = {key: setup[key] for key in keys}
    fingerprint = geometry_hash(SOURCE)
    save(target / "registration.json", dict(source=str(SOURCE), public_setup_sha256=digest(setup_file),
         expected_geometry=fingerprint, settings=settings, requests_allowed=0, attached_simulator=False))
    scopes = []

    def capture(backend, first, folder, event):
        started = monotonic()
        deadline = started + 5
        before = backend.public_state()
        scope = NativeObjectScope(named_scope(TASKS[0]), backend, "joint", {})
        scopes.append(scope)
        admits_first = scope.current()
        second = first
        while second["ros_stamp"] <= first["ros_stamp"] and monotonic() < deadline:
            sleep(.2)
            second, _ = backend.observe()
        after = backend.public_state()
        matched = geometry_hash(folder) == fingerprint
        frames = []
        for number, image in enumerate((first, second), 1):
            name = f"camera_{number}.jpg"
            (folder / name).write_bytes(image["data"])
            frames.append(dict(name=name, ros_stamp=image["ros_stamp"],
                               sha256=sha256(image["data"]).hexdigest()))
        conditions = backend.scene.get("catalog", {}).get("scene_conditions", {})
        save(folder / "lifetime_measure.json", dict(
            world_matches=matched, declared_scene_epoch=conditions.get("state_version"),
            source_reports_dynamic=bool(conditions.get("dynamic")), lifecycle_before=before, lifecycle_after=after,
            camera_frames=frames, later_camera_stamp=second["ros_stamp"] > first["ros_stamp"],
            evidence_admitted_at_first_capture=admits_first, evidence_admitted_at_second_capture=scope.current(),
            elapsed_s=monotonic() - started, reset_exercised=False))

    args = ["--policy", "clean", "--backend", "cpu", "--headless", "--no-rviz", "--sensor-smoke",
            "--ros-port", "11934", "--gazebo-port", "11935", "--episode-timeout", "80",
            "--output", str(target)]
    for key, value in settings.items():
        args.extend([f"--{key.replace('_', '-')}", str(value)])
    simulate(args, sensor_exercise=capture, archive_external_rgb=False)
    files = [target / "registration.json", target / "result.json", target / "lifetime_measure.json",
             *sorted(target.glob("camera_*.jpg"))]
    if any(target.rglob("model_calls.jsonl")) or any(target.rglob("sends.jsonl")):
        raise ValueError("Camera calibration must not send any model requests")
    measure = files[2]
    result = dict(actual_sends=0, measurement=read(measure) if measure.is_file() else None,
                  isolated_epoch_expires_on_teardown=bool(scopes) and not scopes[0].current(),
                  files={file.name: digest(file) for file in files if file.is_file()})
    save(target / "summary.json", result)
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=int, default=1)
    args = parser.parse_args()
    preflight(Path(f"outputs/flexed-v6/mechanism/native-scene-lifetime-dev{args.revision:02d}"))


if __name__ == "__main__":
    main()
