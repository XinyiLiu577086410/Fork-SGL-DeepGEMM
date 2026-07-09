#!/usr/bin/env python3
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch


RECORD_WORDS = 12

EVENT_NAMES = {
    1: "l1_ready_wait_begin",
    2: "l1_ready_wait_end",
    3: "l2_mask_wait_begin",
    4: "l2_mask_wait_end",
    5: "a_load_tma_issue",
    6: "full_barrier_wait_begin",
    7: "full_barrier_wait_end",
    8: "l1_store_issue",
    9: "l1_store_prev_wait_begin",
    10: "l1_store_prev_wait_end",
    11: "l1_store_final_wait_begin",
    12: "l1_store_final_wait_end",
    13: "l2_mask_publish",
    14: "b_load_tma_issue",
    15: "dispatch_setup_begin",
    16: "dispatch_setup_end",
    17: "dispatch_pull_begin",
    18: "dispatch_pull_end",
    19: "dispatch_cleanup_begin",
    20: "dispatch_cleanup_end",
    21: "a_loader_block_begin",
    22: "a_loader_block_end",
    23: "a_loader_empty_wait_begin",
    24: "a_loader_empty_wait_end",
    25: "b_loader_block_begin",
    26: "b_loader_block_end",
    27: "b_loader_empty_wait_begin",
    28: "b_loader_empty_wait_end",
    29: "math_block_begin",
    30: "math_block_end",
    31: "math_mma_begin",
    32: "math_mma_end",
    33: "math_accum_begin",
    34: "math_accum_end",
    35: "l1_epilogue_begin",
    36: "l1_epilogue_end",
    37: "l2_epilogue_begin",
    38: "l2_epilogue_end",
    39: "combine_begin",
    40: "combine_end",
    41: "math_setup_begin",
    42: "math_setup_end",
    43: "math_k_iter_begin",
    44: "math_k_iter_end",
    45: "math_pre_mma_begin",
    46: "math_pre_mma_end",
    47: "math_mma_issue_begin",
    48: "math_mma_issue_end",
    49: "math_sfa_load_begin",
    50: "math_sfa_load_end",
    51: "math_mma_wait_begin",
    52: "math_mma_wait_end",
    53: "math_post_mma_begin",
    54: "math_post_mma_end",
    55: "math_loop_advance_begin",
    56: "math_loop_advance_end",
}

SUPPRESSED_EVENT_IDS = {
    29, 30,                # math_block wrapper
    33, 34,                # math_accum, now merged into math_mma
    41, 42, 45, 46,
    47, 48, 49, 50, 51, 52,
    53, 54, 55, 56,        # fine-grained math gap events
}

ROLE_NAMES = {
    1: "a_loader",
    2: "b_loader",
    3: "math",
    4: "epilogue",
    5: "dispatch",
    6: "combine",
}

PHASE_NAMES = {
    0: "none",
    1: "linear1",
    2: "linear2",
}

BEGIN_TO_BASE = {
    "l1_ready_wait_begin": "l1_ready_wait",
    "l2_mask_wait_begin": "l2_mask_wait",
    "full_barrier_wait_begin": "full_barrier_wait",
    "l1_store_prev_wait_begin": "l1_store_prev_wait",
    "l1_store_final_wait_begin": "l1_store_final_wait",
    "dispatch_setup_begin": "dispatch_setup",
    "dispatch_pull_begin": "dispatch_pull",
    "dispatch_cleanup_begin": "dispatch_cleanup",
    "a_loader_block_begin": "a_loader_block",
    "a_loader_empty_wait_begin": "a_loader_empty_wait",
    "b_loader_block_begin": "b_loader_block",
    "b_loader_empty_wait_begin": "b_loader_empty_wait",
    "math_block_begin": "math_block",
    "math_mma_begin": "math_mma",
    "math_accum_begin": "math_accum",
    "l1_epilogue_begin": "l1_epilogue",
    "l2_epilogue_begin": "l2_epilogue",
    "combine_begin": "combine",
    "math_setup_begin": "math_setup",
    "math_k_iter_begin": "math_k_iter",
    "math_pre_mma_begin": "math_pre_mma",
    "math_mma_issue_begin": "math_mma_issue",
    "math_sfa_load_begin": "math_sfa_load",
    "math_mma_wait_begin": "math_mma_wait",
    "math_post_mma_begin": "math_post_mma",
    "math_loop_advance_begin": "math_loop_advance",
}

END_TO_BASE = {
    "l1_ready_wait_end": "l1_ready_wait",
    "l2_mask_wait_end": "l2_mask_wait",
    "full_barrier_wait_end": "full_barrier_wait",
    "l1_store_prev_wait_end": "l1_store_prev_wait",
    "l1_store_final_wait_end": "l1_store_final_wait",
    "dispatch_setup_end": "dispatch_setup",
    "dispatch_pull_end": "dispatch_pull",
    "dispatch_cleanup_end": "dispatch_cleanup",
    "a_loader_block_end": "a_loader_block",
    "a_loader_empty_wait_end": "a_loader_empty_wait",
    "b_loader_block_end": "b_loader_block",
    "b_loader_empty_wait_end": "b_loader_empty_wait",
    "math_block_end": "math_block",
    "math_mma_end": "math_mma",
    "math_accum_end": "math_accum",
    "l1_epilogue_end": "l1_epilogue",
    "l2_epilogue_end": "l2_epilogue",
    "combine_end": "combine",
    "math_setup_end": "math_setup",
    "math_k_iter_end": "math_k_iter",
    "math_pre_mma_end": "math_pre_mma",
    "math_mma_issue_end": "math_mma_issue",
    "math_sfa_load_end": "math_sfa_load",
    "math_mma_wait_end": "math_mma_wait",
    "math_post_mma_end": "math_post_mma",
    "math_loop_advance_end": "math_loop_advance",
}


def percentile(values, pct):
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def load_records(path: Path):
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        for key in ("timeline_buffer", "timeline", "buffer"):
            if key in obj:
                obj = obj[key]
                break
    if not torch.is_tensor(obj):
        raise TypeError(f"{path} does not contain a tensor or a dict with a timeline tensor")

    tensor = obj.detach().cpu().contiguous().view(-1, RECORD_WORDS)
    if tensor.size(0) < 2:
        raise ValueError("timeline tensor must have at least two rows")

    count = int(tensor[0, 0].item())
    sample_stride = int(tensor[0, 1].item()) if tensor.size(1) > 1 else 1
    if sample_stride <= 0:
        sample_stride = 1
    capacity = tensor.size(0) - 1
    num_records = min(count, capacity)
    truncated = count > capacity

    records = []
    for slot, row in enumerate(tensor[1:1 + num_records].tolist()):
        event_id = int(row[1])
        if event_id in SUPPRESSED_EVENT_IDS:
            continue
        records.append({
            "slot": slot,
            "timestamp": int(row[0]),
            "event_id": event_id,
            "event": EVENT_NAMES.get(event_id, f"unknown_{event_id}"),
            "sm": int(row[2]),
            "warp": int(row[3]),
            "role": ROLE_NAMES.get(int(row[4]), str(int(row[4]))),
            "role_id": int(row[4]),
            "phase": PHASE_NAMES.get(int(row[5]), str(int(row[5]))),
            "phase_id": int(row[5]),
            "expert": int(row[6]),
            "pool_block": int(row[7]),
            "m_block": int(row[8]),
            "n_block": int(row[9]),
            "k_block": int(row[10]),
            "payload": int(row[11]),
        })
    records.sort(key=lambda rec: (rec["timestamp"], rec["slot"]))
    return records, count, capacity, truncated, sample_stride


def record_key(base, rec):
    return (
        base,
        rec["sm"],
        rec["warp"],
        rec["role_id"],
        rec["phase_id"],
        rec["expert"],
        rec["pool_block"],
        rec["m_block"],
        rec["n_block"],
        rec["k_block"],
        rec["payload"],
    )


def summarize(records, ticks_per_us):
    stacks = defaultdict(list)
    durations = defaultdict(list)
    unmatched_ends = 0
    for rec in records:
        event = rec["event"]
        if event in BEGIN_TO_BASE:
            base = BEGIN_TO_BASE[event]
            stacks[record_key(base, rec)].append(rec["timestamp"])
        elif event in END_TO_BASE:
            base = END_TO_BASE[event]
            key = record_key(base, rec)
            if stacks[key]:
                begin = stacks[key].pop()
                durations[base].append((rec["timestamp"] - begin) / ticks_per_us)
            else:
                unmatched_ends += 1

    unmatched_begins = sum(len(values) for values in stacks.values())
    summary = {}
    for name, values in sorted(durations.items()):
        summary[name] = {
            "count": len(values),
            "avg_us": mean(values),
            "p50_us": percentile(values, 50),
            "p90_us": percentile(values, 90),
            "p99_us": percentile(values, 99),
            "max_us": max(values),
        }
    return summary, unmatched_begins, unmatched_ends


def write_csv(path: Path, records, ticks_per_us):
    if not records:
        path.write_text("")
        return
    base_ts = records[0]["timestamp"]
    fields = [
        "slot", "timestamp", "delta_us", "event_id", "event",
        "sm", "warp", "role", "phase", "expert", "pool_block",
        "m_block", "n_block", "k_block", "payload",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rec in records:
            row = dict(rec)
            row["delta_us"] = (rec["timestamp"] - base_ts) / ticks_per_us
            writer.writerow({field: row[field] for field in fields})


def lane_label(rec):
    role = rec["role"]
    if role == "dispatch":
        return "Dispatch"
    if role == "a_loader":
        return "A-loader"
    if role == "b_loader":
        return "B-loader"
    if role == "math":
        wg = rec["payload"] >> 16
        return f"Math WG{wg}"
    if role == "epilogue":
        return "Epilogue"
    if role == "combine":
        return "Combine"
    return role


def lane_label_sort_key(label):
    if label.startswith("Dispatch"):
        return (0, label)
    if label.startswith("A-loader"):
        return (1, label)
    if label.startswith("B-loader"):
        return (2, label)
    if label.startswith("Math"):
        return (3, label)
    if label.startswith("Epilogue"):
        return (4, label)
    if label.startswith("Combine"):
        return (5, label)
    return (6, label)


def build_trace_lane_names(records):
    lane_roles = defaultdict(set)
    for rec in records:
        lane_roles[(rec["sm"], rec["warp"])].add(lane_label(rec))

    lane_names = {}
    for (sm, warp), labels in lane_roles.items():
        role_prefix = " / ".join(sorted(labels, key=lane_label_sort_key))
        lane_names[(sm, warp)] = f"{role_prefix} Warp"
    return lane_names


def add_trace_metadata(trace, records, lane_names):
    sms = sorted({rec["sm"] for rec in records})

    for sm in sms:
        trace.append({
            "ph": "M",
            "name": "process_name",
            "pid": sm,
            "args": {"name": "SM"},
        })
        trace.append({
            "ph": "M",
            "name": "process_sort_index",
            "pid": sm,
            "args": {"sort_index": sm},
        })

    for (sm, warp), thread_id in sorted(lane_names.items()):
        trace.append({
            "ph": "M",
            "name": "thread_name",
            "pid": sm,
            "tid": warp,
            "args": {"name": thread_id},
        })
        trace.append({
            "ph": "M",
            "name": "thread_sort_index",
            "pid": sm,
            "tid": warp,
            "args": {"sort_index": warp},
        })


def write_chrome_trace(path: Path, records, ticks_per_us):
    if not records:
        path.write_text("[]")
        return
    base_ts = records[0]["timestamp"]
    trace = []
    lane_names = build_trace_lane_names(records)
    add_trace_metadata(trace, records, lane_names)
    for rec in records:
        event = rec["event"]
        if event in BEGIN_TO_BASE:
            name = BEGIN_TO_BASE[event]
            phase = "B"
        elif event in END_TO_BASE:
            name = END_TO_BASE[event]
            phase = "E"
        else:
            name = event
            phase = "i"

        item = {
            "name": name,
            "cat": f"{rec['role']}.{rec['phase']}",
            "ph": phase,
            "ts": (rec["timestamp"] - base_ts) / ticks_per_us,
            "pid": rec["sm"],
            "tid": rec["warp"],
            "args": {
                "slot": rec["slot"],
                "sm": rec["sm"],
                "warp": rec["warp"],
                "expert": rec["expert"],
                "pool_block": rec["pool_block"],
                "m_block": rec["m_block"],
                "n_block": rec["n_block"],
                "k_block": rec["k_block"],
                "payload": rec["payload"],
            },
        }
        if phase == "i":
            item["s"] = "t"
        trace.append(item)
    path.write_text(json.dumps(trace))


def main():
    parser = argparse.ArgumentParser(description="Decode an SM90 MegaMoE HBM timeline buffer saved with torch.save().")
    parser.add_argument("input", type=Path, help="Path to a torch-saved timeline buffer")
    parser.add_argument("--csv", type=Path, help="Optional CSV output path")
    parser.add_argument("--chrome-json", type=Path, help="Optional Chrome/Perfetto trace JSON output path")
    parser.add_argument("--summary-json", type=Path, help="Optional summary JSON output path")
    parser.add_argument("--ticks-per-us", type=float, default=1000.0,
                        help="Timestamp ticks per microsecond. Hopper globaltimer is normally 1000.")
    args = parser.parse_args()

    records, raw_count, capacity, truncated, sample_stride = load_records(args.input)
    summary, unmatched_begins, unmatched_ends = summarize(records, args.ticks_per_us)

    if args.csv:
        write_csv(args.csv, records, args.ticks_per_us)
    if args.chrome_json:
        write_chrome_trace(args.chrome_json, records, args.ticks_per_us)
    if args.summary_json:
        args.summary_json.write_text(json.dumps({
            "raw_count": raw_count,
            "capacity": capacity,
            "sample_stride": sample_stride,
            "decoded_count": len(records),
            "truncated": truncated,
            "unmatched_begins": unmatched_begins,
            "unmatched_ends": unmatched_ends,
            "summary": summary,
        }, indent=2))

    print(
        f"decoded {len(records)} events "
        f"(raw_count={raw_count}, capacity={capacity}, "
        f"sample_stride={sample_stride}, truncated={truncated})")
    if unmatched_begins or unmatched_ends:
        print(f"unmatched begin/end: begins={unmatched_begins}, ends={unmatched_ends}")
    for name, stats in summary.items():
        print(
            f"{name:28s} count={stats['count']:8d} "
            f"avg={stats['avg_us']:9.3f} us "
            f"p50={stats['p50_us']:9.3f} us "
            f"p90={stats['p90_us']:9.3f} us "
            f"p99={stats['p99_us']:9.3f} us "
            f"max={stats['max_us']:9.3f} us"
        )


if __name__ == "__main__":
    main()
