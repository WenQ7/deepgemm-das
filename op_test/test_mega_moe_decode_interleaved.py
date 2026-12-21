"""Graph replay regression for V4.1 and Step5 decode with fixed expert placement.

Run one shape, capacity and route per process group, for example

    MEGAMOE_W8A8_DECODE_OPT_ENABLE=1 MEGAMOE_W8A8_DECODE_INTERLEAVE=1 \
    MEGAMOE_W8A8_DECODE_COMPACT_CARRIER=1 DG_MAX_TOKENS=4096 \
    DG_TOKEN_COUNTS=0,1,16,31,32,33,96,256 DG_HOT_MULT=2 \
    python3 test_mega_moe_decode_interleaved.py 6 --experts-per-rank 67

For Step5 use topk 8, 44 local experts and uncompressed FP8 weights:
    MEGAMOE_W8A8_DECODE_OPT_ENABLE=1 MEGAMOE_W8A8_DECODE_INTERLEAVE=1 \
    DG_TOKEN_COUNTS=0,1,16,31,32,33,64,128 DG_MAX_TOKENS=128 \
    python3 test_mega_moe_decode_interleaved.py 8

Unset COMPACT_CARRIER to test full-byte packing. The ordinary pair32 result
is the bitwise oracle. Add --grouped to exercise exact per-fragment tables.
Use test_mega_moe_fp8.py for the framework reference and timing.
"""

import argparse
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _grouped_weights(w):
    # K16 groups cover both grids, all their six-bit-compatible scales,
    # positive and negative zero, and ambiguous (all zero) fragments.
    tables = []
    for grid in ((97, 105, 110, 113, 118, 121, 126), (102, 110, 114, 118, 122, 126, 130)):
        for shift in range(0, 40, 8):
            row = [0] + [x - shift for x in grid if x - shift < 128]
            assert all(x & 0x47 in (0, 0x41, 0x42, 0x46) for x in row)
            tables.append((row + [0] * 8)[:8])
    tables.append([0] * 8)
    lut = torch.tensor(tables, device=w.device, dtype=torch.uint8)
    for expert in w:
        n, k = expert.shape
        groups = torch.randint(len(tables), (n, k // 16, 1), device=w.device)
        codes = torch.randint(16, (n, k // 16, 16), device=w.device, dtype=torch.uint8)
        expert.view(n, -1, 16).copy_(lut[groups, (codes & 7).long()] | ((codes & 8) << 4))


def _packed_weights(experts, rank, compact, grouped, hidden, intermediate):
    from deepgemm.group_gemm_weight_pack import pack_fp8_weight_pair32
    from deepgemm.mega import compact_fp8_decode_weights, transform_weights_for_mega_moe
    from deepgemm.mega.mega_moe import _decode_payload

    device = torch.cuda.current_device()
    # Use all 64 representable byte patterns, including negative zero.
    codes = [i for i in range(256) if i & 0x47 in (0, 0x41, 0x42, 0x46)]
    lut = torch.tensor(codes, device=device, dtype=torch.uint8)
    tensors, scales = [], []
    for n, k in ((2 * intermediate, hidden), (hidden, intermediate)):
        w = torch.empty((experts, n, k), device=device, dtype=torch.uint8)
        if hidden == 4096:
            # Exercise ordinary FP8 bytes outside the compression tables.
            for expert in w:
                expert.copy_(torch.randn((n, k), device=device).to(torch.float8_e4m3fn).view(torch.uint8))
        elif grouped:
            _grouped_weights(w)
        else:
            for expert in w:
                expert.copy_(lut[torch.randint(len(codes), (n, k), device=device)])
        tensors.append(w.view(torch.float8_e4m3fn))
        # Deliberately exercise a contiguous, non-vector-aligned scale view.
        sf = torch.rand(experts * n + 1, device=device)[1:].view(experts, n)
        scales.append((sf.mul_(0.0002)).add_(0.0001))

    plain = tuple(pack_fp8_weight_pair32(w.clone()) for w in tensors)
    carrier = transform_weights_for_mega_moe(*tensors)
    payload = tuple(_decode_payload(w) for w in carrier)
    tag = (8, 1) if grouped else (4, 2)
    assert all(w.shape[-4:] == (*tag, 16, 12 if compact else 16) for w in payload)
    # The model loader retains an alias of the storage via Parameter.data.
    aliases = []
    for w, src, expected, original in zip(carrier, tensors, payload, plain):
        p = torch.nn.Parameter(torch.empty(0, device=device, dtype=w.dtype), requires_grad=False)
        p.data = w.view(src.shape)
        # The framework rebuilds the original pair32 shape from a Parameter.
        alias = p.data.view_as(original)
        resolved = _decode_payload(alias)
        assert resolved.shape == expected.shape and resolved.data_ptr() == expected.data_ptr()
        try:
            _decode_payload(alias[1:])
        except ValueError:
            pass
        else:
            raise AssertionError("a partial packed storage alias was accepted")
        aliases.append(alias)

    if hidden == 4096:
        # Full-byte payloads must survive explicit compaction attempts.
        assert all(a is b for a, b in zip(compact_fp8_decode_weights(*aliases), aliases))
        return [tuple(zip(weights, scales)) for weights in (plain, aliases)]

    direct = compact_fp8_decode_weights(*plain)
    assert all(w.shape[-4:] == (*tag, 16, 12) for w in direct)
    recoded = compact_fp8_decode_weights(*aliases)
    for a, b in zip(direct, recoded):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))

    # Failure in either layer must preserve both complete inputs.
    for w in plain:
        byte = w.view(torch.uint8).view(-1)[-1:]
        saved = byte.clone()
        byte.fill_(1)
        fallback = compact_fp8_decode_weights(*plain)
        assert all(a is b for a, b in zip(fallback, plain))
        byte.copy_(saved)

    if grouped:
        from deepgemm.mega import _C

        # Non-table FP8 bytes, including NaNs, must survive the ordinary
        # eight-bit fallback exactly. Do not send NaNs into the GEMM.
        for i in (0, 1):
            raw = tensors[i].view(torch.uint8).view(-1)[-256:]
            saved = raw.clone()
            raw.copy_(torch.arange(256, device=device).byte())
            before = raw.clone()
            failed = transform_weights_for_mega_moe(*tensors)
            assert torch.equal(raw, before)
            for j, w in enumerate(failed):
                w = _decode_payload(w)
                assert w.shape[-4:] == (4, 2, 16, 16)
                src = pack_fp8_weight_pair32(tensors[j].clone()) if i == j else plain[j]
                expected = _C._pack_interleaved_decode(src, False)
                assert torch.equal(w.view(torch.uint8), expected.view(torch.uint8))
            raw.copy_(saved)

    # Mix ordinary, full-byte and compact buffers within a process group.
    mixed = (plain, aliases, direct)[rank % 3]
    layouts = [plain, aliases, direct, mixed]
    if compact:
        # Let the real load-time encoder reject a single byte in L1 or L2
        # on odd ranks. Both matrices must then retain all eight bits there.
        if rank % 2:
            bad = (rank // 2) % 2
            marker = tensors[bad].view(torch.uint8)[0, 0, :1]
            saved = marker.clone()
            marker.fill_(0x3D)
            reference = list(plain)
            reference[bad] = pack_fp8_weight_pair32(tensors[bad].clone())
            raw = transform_weights_for_mega_moe(*tensors)
            fallback = tuple(w.view_as(v) for w, v in zip(raw, plain))
            assert all(_decode_payload(w).shape[-4:] == (4, 2, 16, 16) for w in fallback)
            assert all(a is b for a, b in zip(compact_fp8_decode_weights(*fallback), fallback))
            marker.copy_(saved)
        else:
            reference, fallback = plain, aliases
        layouts.extend((reference, fallback))
    if grouped:
        # A valid local table may contain bytes outside the legacy palette.
        # The public six-bit API must reject the pair without modifying it.
        bad = rank % 2
        tensors[bad].view(torch.uint8)[-1, -1, -16:] = 57
        reference = list(plain)
        reference[bad] = pack_fp8_weight_pair32(tensors[bad].clone())
        raw = transform_weights_for_mega_moe(*tensors)
        assert _decode_payload(raw[bad]).shape[3:] == (1, 8, 16, 16)
        assert _decode_payload(raw[1 - bad]).shape[3:] == (8, 1, 16, 16)
        assert all(a is b for a, b in zip(compact_fp8_decode_weights(*raw), raw))
        layouts.extend((reference, raw))
    return [tuple(zip(weights, scales)) for weights in layouts]


def _routes(rank, counts, topk, experts):
    world = len(counts)
    device = torch.cuda.current_device()
    hot = int(os.getenv("DG_HOT_MULT", "0"))
    assert hot in (0, 2)
    offset = sum(counts[:rank]) * topk
    slot = torch.arange(offset, offset + counts[rank] * topk, device=device)
    if hot:
        dest = torch.where(slot % (world // 2) == 0, 0, 1 + slot % (world - 1))
        rows = torch.bincount(dest, minlength=world)
        dist.all_reduce(rows)
        if rank == 0 and sum(counts):
            print(f"[HOT_RECV_VERIFY] rows_per_rank={rows.tolist()} "
                  f"MULT={rows[0].item() * world / rows.sum().item():.4f}x", flush=True)
    else:
        dest = slot % world
    # Use the final experts to exercise a partial slab and the last fold
    # slot, including replay when a hot expert exceeds its row reservation.
    ids = (dest * experts + (experts - topk) + slot % topk).view(-1, topk)
    weights = torch.randn(ids.shape, device=device).softmax(dim=-1)
    return ids, weights


def _worker(rank, topk, counts, capacity, experts, grouped):
    import deepgemm.mega as mega

    torch.cuda.set_device(rank)
    torch.manual_seed(int(os.getenv("DG_SEED", "20261208")) + rank)
    dist.init_process_group("nccl", rank=rank, world_size=len(counts))
    hidden, intermediate = (4096, 1536) if topk == 8 else (5120, 2304)
    buf = mega.get_symm_buffer_for_mega_moe(
        dist.group.WORLD, experts * len(counts), capacity, topk, hidden, intermediate)
    assert buf.decode
    layouts = _packed_weights(experts, rank, os.getenv("MEGAMOE_W8A8_DECODE_COMPACT_CARRIER") == "1", grouped, hidden, intermediate)
    x = torch.randn((counts[rank], hidden), device=rank, dtype=torch.bfloat16)
    ids, weights = _routes(rank, counts, topk, experts)
    outputs = [torch.empty_like(x) for _ in layouts]

    def run():
        for (l1, l2), y in zip(layouts, outputs):
            mega.mega_moe_preprocess(x, ids, weights, buf, x.size(0))
            mega.fp8_mega_moe(y, l1, l2, buf, activation_clamp=7.0 if topk == 8 else 10.0, fast_math=True)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()

    initial = ids.clone()
    for step in range(12):
        ids.copy_(initial)
        if step % 3 == 1:
            ids[:, 1:] = -1  # Keep the nonzero scores and stale combine data.
        elif step % 3 == 2:
            ids.fill_(-1)
        for y in outputs:
            y.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(outputs[0]).all()
        if step % 3 == 2:
            assert not outputs[0].count_nonzero()
        for label, out in zip(("alias", "compact", "mixed"), outputs[1:4]):
            assert torch.equal(out.view(torch.uint8), outputs[0].view(torch.uint8)), (rank, label, step)
        for i in range(4, len(outputs), 2):
            assert torch.isfinite(outputs[i]).all()
            assert torch.equal(outputs[i].view(torch.uint8), outputs[i + 1].view(torch.uint8)), (
                rank, "rank-local fallback", i, step)
    dist.barrier()
    buf.destroy()
    dist.destroy_process_group()
    print(f"[interleaved] rank={rank} tokens={counts[rank]} PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topk", type=int, choices=(3, 6, 8))
    parser.add_argument("--experts-per-rank", type=int, help="defaults to the EPLB topology")
    parser.add_argument("--grouped", action="store_true", help="generate weights with exact local FP8 tables")
    args = parser.parse_args()
    experts = args.experts_per_rank
    if experts is None:
        experts = {3: 20, 6: 52, 8: 44}[args.topk]
    if args.topk == 8 and (experts != 44 or args.grouped or
                           os.getenv("MEGAMOE_W8A8_DECODE_COMPACT_CARRIER") == "1"):
        parser.error("Step5 interleaving requires 44 local experts and full-byte FP8 weights")
    if not args.topk <= experts <= 256:
        parser.error("this routing fixture needs topk to 256 experts per rank")
    if args.grouped and os.getenv("MEGAMOE_W8A8_DECODE_GROUPED") == "0":
        parser.error("--grouped requires the grouped encoder")
    counts = tuple(map(int, os.getenv("DG_TOKEN_COUNTS", "0,1,8,16,24,30,31,32").split(",")))
    capacity = int(os.getenv("DG_MAX_TOKENS", str(max(1, max(counts)))))
    assert len(counts) in (4, 8) and min(counts) >= 0 and capacity >= max(1, max(counts))
    assert os.getenv("MEGAMOE_W8A8_DECODE_INTERLEAVE") == "1"
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    mp.spawn(_worker, args=(args.topk, counts, capacity, experts, args.grouped), nprocs=len(counts), join=True)
