"""Copy packed request-window KV rows without materializing byte index grids."""

import torch
import triton
import triton.language as tl


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    # Conservative bounding byte interval for validated 2-D buffers with stride(1) == 1.
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a_start = a.data_ptr()
    b_start = b.data_ptr()
    a_end = a_start + ((a.size(0) - 1) * a.stride(0) + a.size(1)) * a.element_size()
    b_end = b_start + ((b.size(0) - 1) * b.stride(0) + b.size(1)) * b.element_size()
    return a_start < b_end and b_start < a_end


def _validate_buffers(src: torch.Tensor, dst: torch.Tensor, page_size: int) -> None:
    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")
    if src.ndim != 2 or dst.ndim != 2:
        raise ValueError(
            f"src and dst must be 2D byte buffers, got {src.ndim}D and {dst.ndim}D"
        )
    if src.stride(1) != 1 or dst.stride(1) != 1:
        raise ValueError("src and dst must be contiguous along dim 1")


@triton.jit
def _row_offset(loc, col, PAGE, DATA, DATA_STRIDE, SCALE_BASE, SCALE_STRIDE):
    # Byte `col` of token `loc`'s data-then-scales, from its page start; padding is untouched.
    slot = loc % PAGE
    return tl.where(
        col < DATA,
        slot * DATA_STRIDE + col,
        SCALE_BASE + slot * SCALE_STRIDE + col - DATA,
    )


@triton.jit
def _copy_packed_rows(
    src,
    dst,
    src_loc,
    dst_loc,
    src_stride,
    dst_stride,
    src_loc_stride,
    dst_loc_stride,
    PAGE: tl.constexpr,
    DATA: tl.constexpr,
    SCALE: tl.constexpr,
    DATA_STRIDE: tl.constexpr,
    SCALE_BASE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    SRC_FLAT: tl.constexpr,
    DST_FLAT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    source = tl.load(src_loc + row * src_loc_stride).to(tl.int64)
    target = tl.load(dst_loc + row * dst_loc_stride).to(tl.int64)
    if (source >= 0) & (target >= 0):
        col = tl.arange(0, BLOCK)
        if SRC_FLAT:
            src_offset = row * src_stride + col
        else:
            src_offset = source // PAGE * src_stride + _row_offset(
                source, col, PAGE, DATA, DATA_STRIDE, SCALE_BASE, SCALE_STRIDE
            )
        if DST_FLAT:
            dst_offset = row * dst_stride + col
        else:
            dst_offset = target // PAGE * dst_stride + _row_offset(
                target, col, PAGE, DATA, DATA_STRIDE, SCALE_BASE, SCALE_STRIDE
            )
        value = tl.load(src + src_offset, mask=col < DATA + SCALE, other=0)
        tl.store(dst + dst_offset, value, mask=col < DATA + SCALE)


def copy_packed_rows(src, dst, src_loc, dst_loc, *, page_size, layout):
    """Copy packed token rows; valid dst_loc destinations must be unique."""
    _validate_buffers(src, dst, page_size)
    if src_loc.ndim != 1 or dst_loc.ndim != 1 or src_loc.numel() != dst_loc.numel():
        raise ValueError(
            f"src_loc and dst_loc must be 1D with equal length, "
            f"got shapes {tuple(src_loc.shape)} and {tuple(dst_loc.shape)}"
        )
    n = src_loc.numel()
    if n == 0:
        return
    tail = (
        src_loc.stride(0),
        dst_loc.stride(0),
        page_size,
        layout.data_bytes,
        layout.scale_bytes,
        *layout.row_addressing(page_size),
        triton.next_power_of_2(layout.bytes_per_token),
    )
    if _tensors_overlap(src, dst):
        # Stage through a scratch buffer so overlapping copies cannot race across CTAs.
        scratch = torch.empty(
            (n, layout.bytes_per_token), dtype=src.dtype, device=src.device
        )
        _copy_packed_rows[(n,)](
            src,
            scratch,
            src_loc,
            dst_loc,
            src.stride(0),
            scratch.stride(0),
            *tail,
            False,
            True,
            num_warps=4,
        )
        _copy_packed_rows[(n,)](
            scratch,
            dst,
            src_loc,
            dst_loc,
            scratch.stride(0),
            dst.stride(0),
            *tail,
            True,
            False,
            num_warps=4,
        )
        return
    _copy_packed_rows[(n,)](
        src,
        dst,
        src_loc,
        dst_loc,
        src.stride(0),
        dst.stride(0),
        *tail,
        False,
        False,
        num_warps=4,
    )


@triton.jit
def _commit_packed_rows(
    src,
    dst,
    tags,
    src_loc,
    req,
    pos,
    keep,
    src_stride,
    dst_stride,
    tags_stride,
    src_loc_stride,
    req_stride,
    pos_stride,
    keep_stride,
    PAGE: tl.constexpr,
    CAPACITY: tl.constexpr,
    DATA: tl.constexpr,
    SCALE: tl.constexpr,
    DATA_STRIDE: tl.constexpr,
    SCALE_BASE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    # Discarded rows neither read KV nor write the shared sink row.
    if tl.load(keep + row * keep_stride) != 0:
        source = tl.load(src_loc + row * src_loc_stride).to(tl.int64)
        req_id = tl.load(req + row * req_stride).to(tl.int64)
        position = tl.load(pos + row * pos_stride).to(tl.int64)
        if (source >= 0) & (req_id >= 0) & (position >= 0):
            target = req_id * CAPACITY + position % CAPACITY
            col = tl.arange(0, BLOCK)
            source_offset = _row_offset(
                source, col, PAGE, DATA, DATA_STRIDE, SCALE_BASE, SCALE_STRIDE
            )
            target_offset = _row_offset(
                target, col, PAGE, DATA, DATA_STRIDE, SCALE_BASE, SCALE_STRIDE
            )
            value = tl.load(
                src + source // PAGE * src_stride + source_offset,
                mask=col < DATA + SCALE,
                other=0,
            )
            tl.store(
                dst + target // PAGE * dst_stride + target_offset,
                value,
                mask=col < DATA + SCALE,
            )
            tl.store(tags + target * tags_stride, position)


def commit_packed_rows(src, dst, tags, window, *, page_size, capacity, layout):
    """Commit retained rows into disjoint dst/tags; retained ring targets must be unique."""
    _validate_buffers(src, dst, page_size)
    if capacity <= 0:
        raise ValueError(f"capacity must be positive, got {capacity}")
    if tags.ndim != 1:
        raise ValueError(f"tags must be 1D, got {tags.ndim}D")
    write_loc = window.write_loc
    req = window.req
    pos = window.pos
    commit_mask = window.commit_mask
    n = write_loc.numel()
    if any(t.ndim != 1 or t.numel() != n for t in (write_loc, req, pos, commit_mask)):
        raise ValueError("window metadata tensors must be 1D with equal length")
    if n == 0:
        return
    _commit_packed_rows[(n,)](
        src,
        dst,
        tags,
        write_loc,
        req,
        pos,
        commit_mask,
        src.stride(0),
        dst.stride(0),
        tags.stride(0),
        write_loc.stride(0),
        req.stride(0),
        pos.stride(0),
        commit_mask.stride(0),
        page_size,
        capacity,
        layout.data_bytes,
        layout.scale_bytes,
        *layout.row_addressing(page_size),
        triton.next_power_of_2(layout.bytes_per_token),
        num_warps=4,
    )
