"""Zero-rankjam standalone Python/PyTorch CPU Gloo reproducer generator.

Preserves:
  - Explicit process groups via ``dist.new_group(...)``
  - Tensor dtypes, output buffer shapes (for asymmetric ``all_to_all_single``), and ReduceOps
  - Coalesced ``dist.batch_isend_irecv([dist.P2POp(...)])``
  - Async collectives (``async_op=True``) + ``handles`` lifecycle
  - Backend tag semantics (NCCL tag-blind collapses tags to ``0`` so Gloo reproduces NCCL swaps!)
  - Unique deterministic semantic sentinel values + runtime assertions that expose silent swaps!
"""

from __future__ import annotations

import hashlib

from rankjam.models import (
    BackendKind,
    OpKind,
    ProtocolProgram,
    SemanticTag,
    VerificationReport,
    normalize_reduce_op,
)

_TORCH_DTYPE_MAP: dict[str, str] = {
    "float16": "torch.float16",
    "bfloat16": "torch.bfloat16",
    "float32": "torch.float32",
    "float64": "torch.float64",
    "int8": "torch.int8",
    "uint8": "torch.uint8",
    "int16": "torch.int16",
    "int32": "torch.int32",
    "int64": "torch.int64",
    "bool": "torch.bool",
    # float8 emulated in float32 on CPU Gloo
    "float8_e4m3fn": "torch.float32",
    "float8_e5m2": "torch.float32",
}

_REDUCE_OP_MAP: dict[str, str] = {
    "sum": "dist.ReduceOp.SUM",
    "avg": "dist.ReduceOp.AVG",
    "product": "dist.ReduceOp.PRODUCT",
    "min": "dist.ReduceOp.MIN",
    "max": "dist.ReduceOp.MAX",
    "band": "dist.ReduceOp.BAND",
    "bor": "dist.ReduceOp.BOR",
    "bxor": "dist.ReduceOp.BXOR",
    "premul_sum": "dist.ReduceOp.PREMUL_SUM",
}


def _safe_comment(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ")


def _semantic_sentinel(sem: SemanticTag | None, fallback_idx: int) -> float:
    """Map a SemanticTag deterministically to a unique small float exactly representable in BF16/FP32."""
    if sem is None:
        return float((fallback_idx % 64) + 1)
    h = hashlib.blake2b(sem.label().encode("utf-8"), digest_size=2).digest()
    val = int.from_bytes(h, "big") % 120 + 1
    return float(val) if sem.role != "gradient" else float(-val)


def _group_expr(comm_id: str) -> str:
    return "None" if comm_id == "default" else f"groups[{comm_id!r}]"


def generate_standalone_reproducer(program: ProtocolProgram, report: VerificationReport) -> str:
    """Emit a syntactically valid, self-contained zero-rankjam PyTorch CPU Gloo reproducer."""
    use_tags = program.backend == BackendKind.GLOO
    lines: list[str] = [
        "#!/usr/bin/env python3",
        f"# Standalone zero-rankjam reproducer for: {_safe_comment(program.name)}",
        f"# Verdict: {report.verdict.value} | Backend model: {report.backend_model_id}",
        f"# Violations: {len(report.violations)}",
    ]
    for v in report.violations[:5]:
        lines.append(f"#   - [{v.kind.value}] {_safe_comment(v.summary)}")
    lines.extend(
        [
            "from __future__ import annotations",
            "",
            "import os",
            "import socket",
            "import sys",
            "import torch",
            "import torch.distributed as dist",
            "import torch.multiprocessing as mp",
            "",
            f"WORLD_SIZE = {program.world_size}",
            "",
            "def _find_free_port() -> int:",
            "    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:",
            "        s.bind(('127.0.0.1', 0))",
            "        return int(s.getsockname()[1])",
            "",
            "def _worker(rank: int, port: int) -> None:",
            "    os.environ.setdefault('GLOO_SOCKET_IFNAME', 'lo0' if sys.platform == 'darwin' else 'lo')",
            "    dist.init_process_group('gloo', init_method=f'tcp://127.0.0.1:{port}', rank=rank, world_size=WORLD_SIZE)",
            "    groups: dict[str, dist.ProcessGroup] = {}",
        ]
    )

    for gname in sorted(program.process_groups):
        members = program.process_groups[gname]
        lines.append(f"    groups[{gname!r}] = dist.new_group(ranks={members!r})")

    lines.extend(
        [
            "    handles: dict[str, object] = {}",
            "    recv_checks: list[tuple[str, torch.Tensor, float]] = []",
            "    swap_errors: list[str] = []",
        ]
    )

    by_rank = program.rank_events_map()
    for r in range(program.world_size):
        prefix = "if" if r == 0 else "elif"
        lines.append(f"    {prefix} rank == {r}:")
        evs = by_rank[r]
        if not evs:
            lines.append("        pass")
            continue
        emitted_stmt = False
        for idx, ev in enumerate(evs):
            # Cap standalone reproducer tensor sizes so CPU Gloo runs in milliseconds
            shape_lit = repr([min(d, 8) for d in ev.shape])
            dt = _TORCH_DTYPE_MAP.get(ev.dtype, "torch.float32")
            g_arg = _group_expr(ev.comm_id)
            tag_val = ev.tag if use_tags else 0
            sent_val = _semantic_sentinel(ev.semantic, idx)
            emitted_stmt = True

            if ev.op == OpKind.SEND and ev.peer is not None:
                lines.append(
                    f"        dist.send(torch.full({shape_lit}, {sent_val}, dtype={dt}), dst={ev.peer}, group={g_arg}, tag={tag_val})"
                )
            elif ev.op == OpKind.RECV:
                src_arg = f"src={ev.peer}, " if ev.peer is not None else ""
                lines.append(
                    f"        buf_{idx} = torch.empty({shape_lit}, dtype={dt}); "
                    f"dist.recv(buf_{idx}, {src_arg}group={g_arg}, tag={tag_val})"
                )
                if ev.semantic is not None:
                    lines.append(
                        f"        recv_checks.append(({ev.semantic.label()!r}, buf_{idx}, {sent_val}))"
                    )
            elif ev.op == OpKind.ISEND and ev.peer is not None:
                hid = repr(ev.handle_id or f"__anon_{r}_{idx}")
                lines.append(
                    f"        handles[{hid}] = dist.isend(torch.full({shape_lit}, {sent_val}, dtype={dt}), dst={ev.peer}, group={g_arg}, tag={tag_val})"
                )
            elif ev.op == OpKind.IRECV:
                hid = repr(ev.handle_id or f"__anon_{r}_{idx}")
                src_arg = f"src={ev.peer}, " if ev.peer is not None else ""
                lines.append(
                    f"        buf_{idx} = torch.empty({shape_lit}, dtype={dt}); "
                    f"handles[{hid}] = dist.irecv(buf_{idx}, {src_arg}group={g_arg}, tag={tag_val})"
                )
                if ev.semantic is not None:
                    lines.append(
                        f"        recv_checks.append(({ev.semantic.label()!r}, buf_{idx}, {sent_val}))"
                    )
            elif ev.op == OpKind.BATCH_ISEND_IRECV:
                p2p_items: list[str] = []
                for s_idx, sub in enumerate(ev.batch_ops):
                    sub_shape = repr([min(d, 8) for d in sub.shape])
                    sub_dt = _TORCH_DTYPE_MAP.get(sub.dtype, "torch.float32")
                    sub_g = _group_expr(sub.comm_id if sub.comm_id is not None else ev.comm_id)
                    sub_tag = sub.tag if use_tags else 0
                    sub_val = _semantic_sentinel(sub.semantic, idx * 10 + s_idx)
                    if sub.op == OpKind.ISEND and sub.peer is not None:
                        p2p_items.append(
                            f"dist.P2POp(dist.isend, torch.full({sub_shape}, {sub_val}, dtype={sub_dt}), {sub.peer}, group={sub_g}, tag={sub_tag})"
                        )
                    else:
                        buf_nm = f"bbuf_{idx}_{s_idx}"
                        lines.append(f"        {buf_nm} = torch.empty({sub_shape}, dtype={sub_dt})")
                        peer_lit = sub.peer if sub.peer is not None else 0
                        p2p_items.append(
                            f"dist.P2POp(dist.irecv, {buf_nm}, {peer_lit}, group={sub_g}, tag={sub_tag})"
                        )
                        if sub.semantic is not None:
                            lines.append(
                                f"        recv_checks.append(({sub.semantic.label()!r}, {buf_nm}, {sub_val}))"
                            )
                batch_expr = f"dist.batch_isend_irecv([{', '.join(p2p_items)}])"
                if ev.async_op or ev.handle_id is not None:
                    hid = repr(ev.handle_id or f"__anon_batch_{r}_{idx}")
                    lines.append(f"        handles[{hid}] = {batch_expr}")
                else:
                    lines.append(f"        for _w in {batch_expr}: _w.wait()")
            elif ev.op == OpKind.WAIT:
                for hid in dict.fromkeys(ev.wait_handles):
                    lines.append(
                        f"        _h = handles.get({hid!r}); "
                        "([_x.wait() for _x in _h] if isinstance(_h, list) else (_h.wait() if _h is not None else None))"
                    )
            elif ev.op == OpKind.BARRIER:
                if ev.async_op:
                    hid = repr(ev.handle_id or f"__anon_coll_{r}_{idx}")
                    lines.append(
                        f"        handles[{hid}] = dist.barrier(group={g_arg}, async_op=True)"
                    )
                else:
                    lines.append(f"        dist.barrier(group={g_arg})")
            elif ev.op == OpKind.ALL_REDUCE:
                rop = _REDUCE_OP_MAP.get(normalize_reduce_op(ev.reduce_op), "dist.ReduceOp.SUM")
                if ev.async_op:
                    hid = repr(ev.handle_id or f"__anon_coll_{r}_{idx}")
                    lines.append(
                        f"        handles[{hid}] = dist.all_reduce(torch.ones({shape_lit}, dtype={dt}), op={rop}, group={g_arg}, async_op=True)"
                    )
                else:
                    lines.append(
                        f"        dist.all_reduce(torch.ones({shape_lit}, dtype={dt}), op={rop}, group={g_arg})"
                    )
            elif ev.op == OpKind.ALL_GATHER:
                g_size = (
                    len(program.group_members(ev.comm_id))
                    if program.has_group(ev.comm_id)
                    else program.world_size
                )
                lines.append(
                    f"        _ag_{idx} = [torch.empty({shape_lit}, dtype={dt}) for _ in range({g_size})]; "
                    f"dist.all_gather(_ag_{idx}, torch.ones({shape_lit}, dtype={dt}), group={g_arg})"
                )
            elif ev.op == OpKind.REDUCE_SCATTER:
                g_size = (
                    len(program.group_members(ev.comm_id))
                    if program.has_group(ev.comm_id)
                    else program.world_size
                )
                rop = _REDUCE_OP_MAP.get(normalize_reduce_op(ev.reduce_op), "dist.ReduceOp.SUM")
                lines.append(
                    f"        _rs_in_{idx} = [torch.ones({shape_lit}, dtype={dt}) for _ in range({g_size})]; "
                    f"dist.reduce_scatter(torch.empty({shape_lit}, dtype={dt}), _rs_in_{idx}, op={rop}, group={g_arg})"
                )
            elif ev.op == OpKind.BROADCAST:
                root = ev.root if ev.root is not None else 0
                lines.append(
                    f"        dist.broadcast(torch.ones({shape_lit}, dtype={dt}), src={root}, group={g_arg})"
                )
            elif ev.op == OpKind.REDUCE:
                root = ev.root if ev.root is not None else 0
                rop = _REDUCE_OP_MAP.get(normalize_reduce_op(ev.reduce_op), "dist.ReduceOp.SUM")
                lines.append(
                    f"        dist.reduce(torch.ones({shape_lit}, dtype={dt}), dst={root}, op={rop}, group={g_arg})"
                )
            elif ev.op == OpKind.ALL_TO_ALL_SINGLE:
                # Preserve exact split counts for Dim 0, cap trailing dims for fast CPU repro
                in_sh = [ev.shape[0], *(min(d, 8) for d in ev.shape[1:])] if ev.shape else [1]
                out_sh_src = (
                    ev.output_shape
                    if ev.output_shape is not None
                    else ((sum(ev.output_splits), *ev.shape[1:]) if ev.output_splits else ev.shape)
                )
                out_sh = (
                    [out_sh_src[0], *(min(d, 8) for d in out_sh_src[1:])] if out_sh_src else [1]
                )
                lines.append(
                    f"        _out_{idx} = torch.empty({out_sh!r}, dtype={dt}); "
                    f"dist.all_to_all_single(_out_{idx}, torch.ones({in_sh!r}, dtype={dt}), "
                    f"output_split_sizes={ev.output_splits!r}, input_split_sizes={ev.input_splits!r}, group={g_arg})"
                )
            else:
                lines.append("        pass")
        if not emitted_stmt:
            lines.append("        pass")

    lines.extend(
        [
            "    for lbl, buf, expected in recv_checks:",
            "        got = float(buf.float().flatten()[0].item())",
            "        if abs(got - expected) > 1e-3:",
            "            swap_errors.append(f'rank {rank} {lbl}: expected {expected}, got {got}')",
            "    dist.destroy_process_group()",
            "    if swap_errors:",
            "        print('SILENT_SWAP_CONFIRMED:', '; '.join(swap_errors))",
            "        sys.exit(1)",
            "",
            "if __name__ == '__main__':",
            "    port = _find_free_port()",
            "    mp.spawn(_worker, args=(port,), nprocs=WORLD_SIZE, join=True)",
            "",
        ]
    )
    return "\n".join(lines)
