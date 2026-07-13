#!/usr/bin/env python3
"""Decode SM90 MegaMoE kt timeline buffers.

The input is the CUDA int64 tensor returned by
``deep_gemm.make_sm90_mega_moe_timeline_buffer`` after a kernel launch and
copied/saved with ``torch.save``.  The decoder understands kt's fixed 64-bit
record ABI and the SM90 MegaMoE aux packing used by the kernel-side
instrumentation.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch


MAGIC = 0x4B544D4547410001
VERSION = 1
HEADER_WORDS = 16

KIND_NAMES = {
    0: "begin",
    1: "end",
    2: "mark",
}

EVENT_NAMES = {
    0x0101: "compute_kernel",
    0x0102: "compute_tile",
    0x0103: "math_mma",
    0x0104: "math_mma_issue",
    0x0105: "math_mma_wait",
    0x0106: "math_accum",
    0x0201: "tma_issue",
    0x0202: "tma_load",
    0x0203: "tma_store",
    0x0204: "global_load",
    0x0205: "global_store",
    0x0206: "shared_load",
    0x0207: "shared_store",
    0x0301: "sync_wait",
    0x0302: "full_barrier_wait",
    0x0303: "empty_barrier_wait",
    0x0304: "sync_arrive",
    0x0305: "sync_barrier",
    0x0306: "sync_order",
    0x0401: "pipeline_stage",
    0x0402: "math_k_iter",
    0x0403: "pipeline_tile_loop",
    0x0501: "dispatch_phase",
    0x0502: "dispatch_pull",
    0x0503: "dispatch_cleanup",
    0x0601: "router_phase",
    0x0701: "expert_compute",
    0x0801: "epilogue",
    0x0802: "epilogue_store",
    0x0803: "combine",
}

PHASE_NAMES = {
    0: "none",
    1: "l1",
    2: "l2",
}

TAG_NAMES = {
    0: "none",
    1: "dispatch_setup",
    2: "dispatch_pull",
    3: "dispatch_cleanup",
    4: "loader_block",
    5: "l1_ready_wait",
    6: "l2_mask_wait",
    7: "a_tma_issue",
    8: "b_tma_issue",
    9: "full_barrier_wait",
    10: "empty_barrier_wait",
    11: "l1_store_issue",
    12: "l2_mask_publish",
    13: "l1_epilogue",
    14: "l2_epilogue",
    15: "combine",
}


@dataclass(frozen=True)
class Header:
    num_ctas: int
    groups_per_cta: int
    num_tracks: int
    records_per_track: int
    sample_stride: int
    smem_records_per_track: int
    records_offset: int
    counts_offset: int
    overflows_offset: int
    target_cta: int
    target_group: int
    total_words: int


@dataclass(frozen=True)
class DecodedRecord:
    track: int
    cta: int
    group: int
    index: int
    timestamp: int
    event_id: int
    kind: int
    aux: int
    phase: int
    tag: int
    k_block: int
    expert_idx: Optional[int]
    m_block: Optional[int]
    n_block: Optional[int]
    name: str


def _load_tensor(path: Path, tensor_key: Optional[str]) -> torch.Tensor:
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, torch.Tensor):
        tensor = obj
    elif isinstance(obj, dict):
        if tensor_key is not None:
            tensor = obj[tensor_key]
        else:
            for key in ("timeline_buffer", "timeline", "buffer", "trace"):
                value = obj.get(key)
                if isinstance(value, torch.Tensor):
                    tensor = value
                    break
            else:
                tensors = [value for value in obj.values() if isinstance(value, torch.Tensor)]
                if len(tensors) != 1:
                    raise ValueError("input dict must contain exactly one tensor or use --tensor-key")
                tensor = tensors[0]
    else:
        raise TypeError(f"unsupported input object: {type(obj)!r}")

    return tensor.detach().cpu().contiguous().view(torch.int64)


def _u64(value: int) -> int:
    return int(value) & 0xFFFFFFFFFFFFFFFF


def _u32_from_packed_words(words: List[int], item_index: int) -> int:
    word = _u64(words[item_index // 2])
    if item_index & 1:
        return (word >> 32) & 0xFFFFFFFF
    return word & 0xFFFFFFFF


def parse_header(words: List[int]) -> Header:
    if len(words) < HEADER_WORDS:
        raise ValueError("timeline buffer is shorter than the fixed header")
    if _u64(words[0]) != MAGIC:
        raise ValueError(f"bad magic: 0x{_u64(words[0]):016x}")
    if int(words[1]) != VERSION:
        raise ValueError(f"unsupported version: {int(words[1])}")

    header = Header(
        num_ctas=int(words[2]),
        groups_per_cta=int(words[3]),
        num_tracks=int(words[4]),
        records_per_track=int(words[5]),
        sample_stride=int(words[6]),
        smem_records_per_track=int(words[7]),
        records_offset=int(words[8]),
        counts_offset=int(words[9]),
        overflows_offset=int(words[10]),
        target_cta=int(words[11]),
        target_group=int(words[12]),
        total_words=int(words[13]),
    )
    if header.num_ctas <= 0 or header.groups_per_cta <= 0:
        raise ValueError("invalid track geometry")
    if header.num_tracks != header.num_ctas * header.groups_per_cta:
        raise ValueError("num_tracks does not match num_ctas * groups_per_cta")
    if header.records_per_track <= 0:
        raise ValueError("records_per_track must be positive")
    if header.total_words != len(words):
        raise ValueError(f"header total_words={header.total_words} but tensor has {len(words)} words")
    return header


def unpack_record(word: int) -> Tuple[int, int, int, int]:
    word = _u64(word)
    timestamp = word & 0xFFFFFFFF
    event_id = (word >> 32) & 0xFFFF
    kind = (word >> 48) & 0x3
    aux = (word >> 50) & 0x3FFF
    return timestamp, event_id, kind, aux


def role_name(group: int) -> str:
    if group == 0:
        return "Dispatch"
    if group == 8:
        return "Math WG1"
    if group == 1:
        return "Dispatch Warp 1"
    if group == 2:
        return "A-loader Warp 2"
    if group == 3:
        return "B-loader Warp 3"
    if 4 <= group <= 7:
        return f"Math WG0 / Epilogue / Combine Warp {group}"
    if 8 <= group <= 11:
        return f"Math WG1 / Epilogue / Combine Warp {group}"
    return f"Warp {group}"


def display_name(event_id: int, phase: int, tag: int, group: int,
                 expert_idx: Optional[int] = None) -> str:
    if event_id == 0x0701 and expert_idx is not None:
        phase_name = PHASE_NAMES.get(phase, f"phase_{phase}").upper()
        return f"Expert {expert_idx:02d} {phase_name}"

    tag_name = TAG_NAMES.get(tag, f"tag_{tag}")
    event_name = EVENT_NAMES.get(event_id, f"event_0x{event_id:04x}")
    if tag == 0:
        name = event_name
    elif tag == 4 and group == 2:
        name = "a_loader_block"
    elif tag == 4 and group == 3:
        name = "b_loader_block"
    else:
        name = tag_name

    phase_name = PHASE_NAMES.get(phase, f"phase_{phase}")
    if phase_name in ("l1", "l2") and not name.startswith(f"{phase_name}_"):
        return f"{phase_name}_{name}"
    return name


def decode_records(words: List[int], header: Header) -> Tuple[List[DecodedRecord], List[int]]:
    records: List[DecodedRecord] = []
    overflows: List[int] = []
    for track in range(header.num_tracks):
        count = _u32_from_packed_words(words[header.counts_offset:], track)
        overflow = _u32_from_packed_words(words[header.overflows_offset:], track)
        if overflow:
            overflows.append(track)
        count = min(count, header.records_per_track)
        cta = track // header.groups_per_cta
        group = track % header.groups_per_cta
        base = header.records_offset + track * header.records_per_track
        for index in range(count):
            timestamp, event_id, kind, aux = unpack_record(words[base + index])
            expert_idx: Optional[int] = None
            m_block: Optional[int] = None
            n_block: Optional[int] = None
            if event_id == 0x0701:
                phase = 2 if ((aux >> 13) & 0x1) else 1
                tag = 0
                k_block = 0
                expert_idx = (aux >> 8) & 0x1F
                m_block = (aux >> 4) & 0xF
                n_block = aux & 0xF
            else:
                phase = (aux >> 12) & 0x3
                tag = (aux >> 8) & 0xF
                k_block = aux & 0xFF
            records.append(DecodedRecord(
                track=track,
                cta=cta,
                group=group,
                index=index,
                timestamp=timestamp,
                event_id=event_id,
                kind=kind,
                aux=aux,
                phase=phase,
                tag=tag,
                k_block=k_block,
                expert_idx=expert_idx,
                m_block=m_block,
                n_block=n_block,
                name=display_name(event_id, phase, tag, group, expert_idx),
            ))
    if records:
        base_timestamp = min(record.timestamp for record in records)
        records.sort(key=lambda record: delta_ticks(record.timestamp, base_timestamp))
    return records, overflows


def delta_ticks(timestamp: int, base_timestamp: int) -> int:
    return (timestamp - base_timestamp) & 0xFFFFFFFF


def write_csv(path: Path, records: Iterable[DecodedRecord], base_timestamp: int, ticks_per_us: float) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "track", "cta", "group", "role", "index", "ts_us", "timestamp",
            "event_id", "event_name", "kind", "phase", "tag", "k_block", "aux",
            "expert_idx", "m_block", "n_block",
        ])
        for record in records:
            writer.writerow([
                record.track,
                record.cta,
                record.group,
                role_name(record.group),
                record.index,
                f"{delta_ticks(record.timestamp, base_timestamp) / ticks_per_us:.6f}",
                record.timestamp,
                f"0x{record.event_id:04x}",
                record.name,
                KIND_NAMES.get(record.kind, f"kind_{record.kind}"),
                PHASE_NAMES.get(record.phase, f"phase_{record.phase}"),
                TAG_NAMES.get(record.tag, f"tag_{record.tag}"),
                record.k_block,
                record.aux,
                "" if record.expert_idx is None else record.expert_idx,
                "" if record.m_block is None else record.m_block,
                "" if record.n_block is None else record.n_block,
            ])


def summarize(records: Iterable[DecodedRecord], base_timestamp: int, ticks_per_us: float) -> Dict[str, Any]:
    stacks: Dict[Tuple[int, int, int], List[DecodedRecord]] = {}
    durations: Dict[str, List[float]] = {}
    unmatched_ends: List[Dict[str, Any]] = []
    unmatched_begins: List[Dict[str, Any]] = []

    for record in records:
        key = (record.track, record.event_id, record.aux)
        if record.kind == 0:
            stacks.setdefault(key, []).append(record)
        elif record.kind == 1:
            stack = stacks.get(key)
            if not stack:
                unmatched_ends.append({"track": record.track, "name": record.name, "index": record.index})
                continue
            begin = stack.pop()
            duration = delta_ticks(record.timestamp, begin.timestamp) / ticks_per_us
            stat_key = f"{record.name}|{role_name(record.group)}"
            durations.setdefault(stat_key, []).append(duration)

    for (track, _event_id, _aux), stack in stacks.items():
        for record in stack:
            unmatched_begins.append({"track": track, "name": record.name, "index": record.index})

    event_stats: Dict[str, Any] = {}
    for key, values in sorted(durations.items()):
        values_sorted = sorted(values)
        event_stats[key] = {
            "count": len(values),
            "avg_us": statistics.fmean(values),
            "min_us": values_sorted[0],
            "p50_us": values_sorted[len(values_sorted) // 2],
            "p90_us": values_sorted[min(len(values_sorted) - 1, int(0.9 * (len(values_sorted) - 1)))],
            "max_us": values_sorted[-1],
        }

    return {
        "events": event_stats,
        "unmatched_begins": unmatched_begins,
        "unmatched_ends": unmatched_ends,
    }


def write_summary_json(path: Path, records: Iterable[DecodedRecord], base_timestamp: int, ticks_per_us: float,
                       header: Header, overflows: List[int]) -> None:
    data = summarize(records, base_timestamp, ticks_per_us)
    data["header"] = header.__dict__
    data["overflow_tracks"] = overflows
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def write_chrome_trace(path: Path, records: Iterable[DecodedRecord], base_timestamp: int,
                       ticks_per_us: float) -> None:
    trace: List[Dict[str, Any]] = []
    seen_processes = set()
    seen_threads = set()

    for record in records:
        if record.cta not in seen_processes:
            seen_processes.add(record.cta)
            trace.append({
                "name": "process_name",
                "ph": "M",
                "pid": record.cta,
                "tid": 0,
                "args": {"name": f"SM{record.cta}"},
            })
        thread_key = (record.cta, record.group)
        if thread_key not in seen_threads:
            seen_threads.add(thread_key)
            trace.append({
                "name": "thread_name",
                "ph": "M",
                "pid": record.cta,
                "tid": record.group,
                "args": {"name": role_name(record.group)},
            })

        kind = KIND_NAMES.get(record.kind, "unknown")
        if kind == "begin":
            ph = "B"
        elif kind == "end":
            ph = "E"
        else:
            ph = "i"
        item: Dict[str, Any] = {
            "name": record.name,
            "ph": ph,
            "pid": record.cta,
            "tid": record.group,
            "ts": delta_ticks(record.timestamp, base_timestamp) / ticks_per_us,
            "args": {
                "track": record.track,
                "event_id": f"0x{record.event_id:04x}",
                "phase": PHASE_NAMES.get(record.phase, f"phase_{record.phase}"),
                "tag": TAG_NAMES.get(record.tag, f"tag_{record.tag}"),
                "k_block": record.k_block,
                "aux": record.aux,
            },
        }
        if record.expert_idx is not None:
            item["args"].update({
                "expert_idx": record.expert_idx,
                "m_block": record.m_block,
                "n_block": record.n_block,
            })
        if ph == "i":
            item["s"] = "t"
        trace.append(item)

    path.write_text(json.dumps({"traceEvents": trace}, separators=(",", ":")), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="torch-saved timeline tensor or dict")
    parser.add_argument("--tensor-key", default=None, help="dict key containing the timeline tensor")
    parser.add_argument("--ticks-per-us", type=float, default=1000.0,
                        help="globaltimer ticks per microsecond; default assumes ns timer")
    parser.add_argument("--csv", type=Path, default=None, help="optional decoded record CSV")
    parser.add_argument("--chrome-json", type=Path, default=None, help="optional Chrome/Perfetto trace JSON")
    parser.add_argument("--summary-json", type=Path, default=None, help="optional range-duration summary JSON")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tensor = _load_tensor(args.input, args.tensor_key)
    words = [int(value) for value in tensor.tolist()]
    header = parse_header(words)
    records, overflows = decode_records(words, header)
    if not records:
        print("No records found")
        return

    base_timestamp = min(record.timestamp for record in records)
    if args.csv is not None:
        write_csv(args.csv, records, base_timestamp, args.ticks_per_us)
    if args.chrome_json is not None:
        write_chrome_trace(args.chrome_json, records, base_timestamp, args.ticks_per_us)
    if args.summary_json is not None:
        write_summary_json(args.summary_json, records, base_timestamp, args.ticks_per_us, header, overflows)

    total = len(records)
    print(f"Decoded {total} records from {header.num_tracks} tracks")
    print(f"sample_stride={header.sample_stride}, smem_records_per_track={header.smem_records_per_track}")
    if overflows:
        print(f"WARNING: {len(overflows)} overflow tracks: {overflows[:16]}")


if __name__ == "__main__":
    main()
