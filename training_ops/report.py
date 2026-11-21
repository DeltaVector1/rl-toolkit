"""Render measurements without turning absent evidence into success."""

import json


def exit_code(value):
    if value.get("state") in ("fault", "stalled", "stopped", "conflict"):
        return 1
    if value.get("state") in ("unknown", "starting", "unavailable"):
        return 3
    if "roles" in value:
        codes = []
        for role, item in value["roles"].items():
            if not item.get("available"):
                codes.append(3)
            if role == "trainer":
                codes += [exit_code(item.get(key, {"state": "unknown"}))
                          for key in ("training", "rollouts")]
        return 1 if 1 in codes else 3 if 3 in codes else 0
    if "checks" in value:
        codes = [exit_code(item) for item in value["checks"].values()]
        return 1 if 1 in codes else 3 if 3 in codes else 0
    if "published" in value or "services" in value:
        return 3
    return 0 if value.get("state") in ("good", "logged", "advancing", "started", "copied") else 3


def shown(value, unit=""):
    if value is None:
        return "unknown"
    if isinstance(value, float):
        return f"{value:.1f}{unit}"
    return f"{value}{unit}"


def status_text(value):
    lines = [f"Run {value['run']}; inventory age {shown(value.get('inventory_age_seconds'), ' s')}"]
    for role, item in value["roles"].items():
        if role == "trainer":
            lines.append(f"{role} on {item['host']}: {'available' if item.get('available') else 'unavailable'}")
        else:
            directory = "unknown" if item.get("error") else "present" if item.get("available") else "absent"
            lines.append(f"{role} on {item['host']}: directory {directory}; "
                         "service availability not checked; use debug inference")
        if item.get("error"):
            lines.append(f"  {item['error']}")
        if role != "trainer":
            continue
        training = item.get("training", {})
        lines.append(f"  Training: {training.get('state', 'unknown')}; latest step {shown(training.get('latest_step'))}; "
                     f"updates in 600 s {shown(training.get('steps_last_600_seconds'))}; "
                     f"median gap over at most 10 intervals {shown(training.get('median_gap_seconds'), ' s')}; "
                     f"latest update age {shown(training.get('latest_update_age_seconds'), ' s')}")
        rollout = item.get("rollouts", {})
        lines.append(f"  Rollouts logged: {rollout.get('state', 'unknown')}; "
                     f"episodes {shown(rollout.get('episodes'))}; failed {shown(rollout.get('failed_episodes'))}; "
                     f"groups {shown(rollout.get('distinct_groups'))}; "
                     f"unknown step {shown(rollout.get('unknown_step'))}; conflicts {shown(rollout.get('conflicting_step'))}; "
                     f"stream age {shown(rollout.get('stream', {}).get('age_seconds'), ' s')}")
        for label, evidence in (("metrics", training.get("metrics", {})),
                                ("stream", rollout.get("stream", {})),
                                ("annotations", rollout.get("annotations", {}))):
            lines.append(f"  {label}: {evidence.get('path', 'unknown')}; "
                         f"age {shown(evidence.get('age_seconds'), ' s')}; "
                         f"older bytes omitted {shown(evidence.get('truncated'))}; "
                         f"invalid records {shown(evidence.get('invalid'))}")
        for item in (training, rollout):
            if item.get("error"):
                lines.append(f"  {item['error']}")
    lines.append("NOT-PROVEN: optimizer consumption of logged rollouts; serving adapter versions; learning quality.")
    return "\n".join(lines)


def tick(value, previous=None):
    current = {}
    for role, item in value["roles"].items():
        current[f"{role}.available"] = item.get("available", False)
        if role == "trainer":
            for key in ("state", "latest_step"):
                current["training." + key] = item.get("training", {}).get(key)
            for key in ("state", "episodes"):
                current["rollouts." + key] = item.get("rollouts", {}).get(key)
    changes = [f"{key}={shown(item)}" for key, item in current.items()
               if previous is None or previous.get(key) != item]
    return " ".join(changes) or "no change", current


def render(value, as_json=False):
    if not as_json and "roles" in value:
        return status_text(value)
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
