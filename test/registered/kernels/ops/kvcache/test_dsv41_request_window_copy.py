"""Request-window copies preserve data, scales, padding and graph addresses."""

import os
import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.kvcache.dsv4_request_window_copy import (
    commit_packed_rows,
    copy_packed_rows,
)
from sglang.srt.mem_cache.dsv41_request_window import (
    RequestWindowSpec,
    copy_packed_tokens,
    window_layout,
)
from sglang.srt.mem_cache.kv.memory.request_window import RequestWindowMemory
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


def reference(src, dst, source, target, page, layout):
    # Independent scalar row slicing also checks every untouched padding byte.
    result = dst.clone()
    for s, d in zip(source.tolist(), target.tolist()):
        if s < 0 or d < 0:
            continue
        if layout.is_interleaved:
            rows = ((layout.bytes_per_token, 0),)
        else:
            rows = (
                (layout.data_bytes, 0),
                (layout.scale_bytes, page * layout.data_bytes),
            )
        for width, base in rows:
            result[
                d // page, base + d % page * width : base + (d % page + 1) * width
            ] = src[s // page, base + s % page * width : base + (s % page + 1) * width]
    return result


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestRequestWindowCopy(CustomTestCase):
    def test_layouts_pages_and_strides(self):
        for layout in KVLayout:
            for page in (16, 64, 256):
                for count in (0, 1, 17, 129):
                    with self.subTest(layout=layout, page=page, count=count):
                        width = layout.page_bytes(page)
                        src = torch.randint(
                            0, 256, (12, width + 64), dtype=torch.uint8
                        )[:, :width]
                        dst = torch.full((12, width + 128), 193, dtype=torch.uint8)[
                            :, :width
                        ]
                        source = (torch.arange(count) * 7 + page - 1) % (12 * page)
                        target = torch.randperm(12 * page)[:count]
                        expected = reference(src, dst, source, target, page, layout)
                        sg = torch.empty(
                            (12, width + 64), dtype=torch.uint8, device="cuda"
                        )[:, :width]
                        dg = torch.empty(
                            (12, width + 128), dtype=torch.uint8, device="cuda"
                        )[:, :width]
                        sg.copy_(src)
                        dg.copy_(dst)
                        # Non-contiguous location arrays, mixed integer widths.
                        sl = torch.zeros(count * 2, dtype=torch.int32, device="cuda")[
                            ::2
                        ]
                        dl = torch.zeros(count * 2, dtype=torch.int64, device="cuda")[
                            ::2
                        ]
                        sl.copy_(source)
                        dl.copy_(target)
                        copy_packed_tokens(
                            sg, dg, sl, dl, page_size=page, layout=layout
                        )
                        torch.testing.assert_close(dg.cpu(), expected, rtol=0, atol=0)

    def test_graph_replay_refreshes_locations(self):
        page, layout = 64, KVLayout.V41
        src = torch.randint(
            0, 256, (8, layout.page_bytes(page)), dtype=torch.uint8, device="cuda"
        )
        dst = torch.full_like(src, 193)
        source = torch.arange(128, dtype=torch.int64, device="cuda")
        target = source.clone()
        copy_packed_tokens(src, dst, source, target, page_size=page, layout=layout)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            copy_packed_tokens(src, dst, source, target, page_size=page, layout=layout)
        for offset in (63, 127, 256):
            source.copy_(torch.arange(128, device="cuda") + offset)
            target.copy_(torch.arange(128, device="cuda") + 128)
            dst.fill_(193)
            expected = reference(
                src.cpu(), dst.cpu(), source.cpu(), target.cpu(), page, layout
            )
            graph.replay()
            torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)

    def test_aliased_overlapping_copy(self):
        """Overlapping in-place copies and aliased slice views stay race-free."""
        page, num_pages, n = 64, 128, 4096
        patterns = (
            (
                "forward_shift",
                torch.arange(0, n, dtype=torch.int32, device="cuda"),
                torch.arange(1, n + 1, dtype=torch.int32, device="cuda"),
            ),
            (
                "backward_shift",
                torch.arange(1, n + 1, dtype=torch.int32, device="cuda"),
                torch.arange(0, n, dtype=torch.int32, device="cuda"),
            ),
            (
                "reverse_perm",
                torch.arange(0, n, dtype=torch.int32, device="cuda"),
                torch.arange(n - 1, -1, -1, dtype=torch.int32, device="cuda"),
            ),
        )
        for layout in (KVLayout.V41, KVLayout.V41_NEW):
            width = layout.page_bytes(page)
            for name, src_loc, dst_loc in patterns:
                with self.subTest(layout=layout, pattern=name):
                    torch.manual_seed(0)
                    buf = torch.randint(
                        0, 256, (num_pages, width), dtype=torch.uint8, device="cuda"
                    )
                    snap = buf.cpu()
                    expected = reference(
                        snap, snap, src_loc.cpu(), dst_loc.cpu(), page, layout
                    )
                    copy_packed_rows(
                        buf, buf, src_loc, dst_loc, page_size=page, layout=layout
                    )
                    torch.testing.assert_close(buf.cpu(), expected, rtol=0, atol=0)

        # Overlapping and disjoint slices of the same backing storage.
        layout = KVLayout.V41
        width = layout.page_bytes(page)
        pool = torch.randint(0, 256, (16, width), dtype=torch.uint8, device="cuda")
        sl = torch.arange(0, 4 * page, dtype=torch.int32, device="cuda")
        for src_v, dst_v in ((pool[:8], pool[1:9]), (pool[:4], pool[12:16])):
            expected = reference(
                src_v.cpu(), dst_v.cpu(), sl.cpu(), sl.cpu(), page, layout
            )
            copy_packed_rows(src_v, dst_v, sl, sl, page_size=page, layout=layout)
            torch.testing.assert_close(dst_v.cpu(), expected, rtol=0, atol=0)

    @unittest.skipIf(
        os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING") == "1",
        "CUDA forbids uncached cudaMalloc during stream capture",
    )
    def test_aliased_copy_graph_replay(self):
        """Aliased copies capture and replay safely inside a CUDA graph."""
        page, num_pages, n, layout = 64, 128, 4096, KVLayout.V41
        buf = torch.randint(
            0,
            256,
            (num_pages, layout.page_bytes(page)),
            dtype=torch.uint8,
            device="cuda",
        )
        src_loc = torch.arange(0, n, dtype=torch.int32, device="cuda")
        dst_loc = torch.arange(1, n + 1, dtype=torch.int32, device="cuda")
        copy_packed_rows(buf, buf, src_loc, dst_loc, page_size=page, layout=layout)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            copy_packed_rows(buf, buf, src_loc, dst_loc, page_size=page, layout=layout)
        for src_off, dst_off in ((0, 1), (3, 10), (17, 82)):
            buf.random_(0, 256)
            src_loc.copy_(
                torch.arange(src_off, src_off + n, dtype=torch.int32, device="cuda")
            )
            dst_loc.copy_(
                torch.arange(dst_off, dst_off + n, dtype=torch.int32, device="cuda")
            )
            snap = buf.cpu()
            expected = reference(snap, snap, src_loc.cpu(), dst_loc.cpu(), page, layout)
            graph.replay()
            torch.testing.assert_close(buf.cpu(), expected, rtol=0, atol=0)

    def test_negative_sentinels_skipped_without_oob(self):
        """Negative slot/request/position sentinels skip reads and writes safely."""
        page, capacity, layout = 64, 128, KVLayout.V41
        width = layout.page_bytes(page)

        src_backing = torch.full((5, width), 77, dtype=torch.uint8, device="cuda")
        src_backing[1:].random_(0, 256)
        dst_backing = torch.full((5, width), 193, dtype=torch.uint8, device="cuda")
        src, dst = src_backing[1:], dst_backing[1:]
        src_loc = torch.tensor([-1, 3, -5, 10], dtype=torch.int32, device="cuda")
        dst_loc = torch.tensor([0, -1, -2, 7], dtype=torch.int32, device="cuda")
        expected = reference(
            src.cpu(), dst.cpu(), src_loc.cpu(), dst_loc.cpu(), page, layout
        )
        copy_packed_rows(src, dst, src_loc, dst_loc, page_size=page, layout=layout)
        torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
        self.assertTrue(torch.all(dst_backing[0] == 193).item())

        # Aliased two-pass path must also skip sentinels without overwriting valid rows.
        aliased_backing = torch.full((5, width), 193, dtype=torch.uint8, device="cuda")
        aliased_backing[1:].random_(0, 256)
        aliased = aliased_backing[1:]
        snap = aliased.cpu()
        expected_aliased = reference(
            snap, snap, src_loc.cpu(), dst_loc.cpu(), page, layout
        )
        copy_packed_rows(
            aliased, aliased, src_loc, dst_loc, page_size=page, layout=layout
        )
        torch.testing.assert_close(aliased.cpu(), expected_aliased, rtol=0, atol=0)
        self.assertTrue(torch.all(aliased_backing[0] == 193).item())

        # Commit negative sentinels (write_loc, req, pos) on guarded views;
        # pos=64 keeps an unguarded req=-1 target (-1 * 128 + 64 = -64) inside dst_backing[0].
        tags_backing = torch.full((384,), -1, dtype=torch.int64, device="cuda")
        tags = tags_backing[128:]
        dst_backing.fill_(193)
        win = SimpleNamespace(
            write_loc=torch.tensor([-1, 2, 3, 4, 5], dtype=torch.int32, device="cuda"),
            req=torch.tensor([0, -1, 0, 1, 0], dtype=torch.int64, device="cuda"),
            pos=torch.tensor([5, 64, -1, 9, 10], dtype=torch.int64, device="cuda"),
            commit_mask=torch.tensor(
                [True, True, True, True, False], dtype=torch.bool, device="cuda"
            ),
        )
        expected_commit = reference(
            src.cpu(),
            dst.cpu(),
            torch.tensor([4]),
            torch.tensor([1 * capacity + 9]),
            page,
            layout,
        )
        expected_tags = torch.full((256,), -1, dtype=torch.int64)
        expected_tags[1 * capacity + 9] = 9
        commit_packed_rows(
            src, dst, tags, win, page_size=page, capacity=capacity, layout=layout
        )
        torch.testing.assert_close(dst.cpu(), expected_commit, rtol=0, atol=0)
        torch.testing.assert_close(tags.cpu(), expected_tags, rtol=0, atol=0)
        self.assertTrue(torch.all(dst_backing[0] == 193).item())
        self.assertTrue(torch.all(tags_backing[:128] == -1).item())

    def test_commit_strided_metadata_and_tags(self):
        """commit_packed_rows honors distinct non-unit strides on tags and window metadata."""
        page, capacity, layout = 64, 128, KVLayout.V41
        width = layout.page_bytes(page)
        src = torch.randint(1, 255, (4, width + 64), dtype=torch.uint8, device="cuda")[
            :, :width
        ]
        dst = torch.full((4, width + 128), 193, dtype=torch.uint8, device="cuda")[
            :, :width
        ]
        tags_backing = torch.full((512,), -1, dtype=torch.int64, device="cuda")
        tags = tags_backing[::2]
        # Distinct strides (2, 3, 4, 5) and page-1 write_loc=66 ensure dropping or swapping
        # any stride argument changes the retained rows.
        win = SimpleNamespace(
            write_loc=torch.tensor(
                [1, 99, 66, 99, 3, 99], dtype=torch.int32, device="cuda"
            )[::2],
            req=torch.tensor(
                [0, 0, 0, 1, 0, 0, 0, 0, 0], dtype=torch.int64, device="cuda"
            )[::3],
            pos=torch.tensor(
                [5, 77, 77, 77, 135, 77, 77, 77, 9, 77, 77, 77],
                dtype=torch.int64,
                device="cuda",
            )[::4],
            commit_mask=torch.tensor(
                [
                    True,
                    False,
                    False,
                    False,
                    False,
                    True,
                    False,
                    False,
                    False,
                    False,
                    False,
                    True,
                    True,
                    True,
                    True,
                ],
                dtype=torch.bool,
                device="cuda",
            )[::5],
        )
        expected = reference(
            src.cpu(),
            dst.cpu(),
            torch.tensor([1, 66]),
            torch.tensor([0 * capacity + 5, 1 * capacity + (135 % capacity)]),
            page,
            layout,
        )
        expected_tags = torch.full((256,), -1, dtype=torch.int64)
        expected_tags[0 * capacity + 5] = 5
        expected_tags[1 * capacity + (135 % capacity)] = 135

        commit_packed_rows(
            src, dst, tags, win, page_size=page, capacity=capacity, layout=layout
        )
        torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(tags.cpu(), expected_tags, rtol=0, atol=0)
        self.assertTrue(torch.all(tags_backing[1::2] == -1).item())

    def test_empty_batches_and_invalid_args(self):
        """Empty batches no-op safely and invalid geometry/stride arguments raise ValueError."""
        page, capacity, layout = 64, 128, KVLayout.V41
        width = layout.page_bytes(page)
        src = torch.randint(0, 256, (2, width), dtype=torch.uint8, device="cuda")
        dst = torch.full_like(src, 193)
        tags = torch.full((256,), -1, dtype=torch.int64, device="cuda")
        empty_i32 = torch.empty(0, dtype=torch.int32, device="cuda")
        empty_i64 = torch.empty(0, dtype=torch.int64, device="cuda")
        empty_bool = torch.empty(0, dtype=torch.bool, device="cuda")
        empty_win = SimpleNamespace(
            write_loc=empty_i32, req=empty_i64, pos=empty_i64, commit_mask=empty_bool
        )

        copy_packed_rows(src, dst, empty_i32, empty_i32, page_size=page, layout=layout)
        copy_packed_rows(dst, dst, empty_i32, empty_i32, page_size=page, layout=layout)
        commit_packed_rows(
            src, dst, tags, empty_win, page_size=page, capacity=capacity, layout=layout
        )
        self.assertTrue(torch.all(dst == 193).item())
        self.assertTrue(torch.all(tags == -1).item())

        with self.assertRaises(ValueError):
            copy_packed_rows(
                src,
                dst,
                torch.zeros(2, dtype=torch.int32, device="cuda"),
                torch.zeros(3, dtype=torch.int32, device="cuda"),
                page_size=page,
                layout=layout,
            )
        with self.assertRaises(ValueError):
            copy_packed_rows(src, dst, empty_i32, empty_i32, page_size=0, layout=layout)
        with self.assertRaises(ValueError):
            commit_packed_rows(
                src, dst, tags, empty_win, page_size=page, capacity=0, layout=layout
            )
        with self.assertRaises(ValueError):
            copy_packed_rows(
                src[:, ::2], dst, empty_i32, empty_i32, page_size=page, layout=layout
            )
        bad_win = SimpleNamespace(
            write_loc=torch.zeros(2, dtype=torch.int32, device="cuda"),
            req=torch.zeros(3, dtype=torch.int64, device="cuda"),
            pos=torch.zeros(2, dtype=torch.int64, device="cuda"),
            commit_mask=torch.ones(2, dtype=torch.bool, device="cuda"),
        )
        with self.assertRaises(ValueError):
            commit_packed_rows(
                src,
                dst,
                tags,
                bad_win,
                page_size=page,
                capacity=capacity,
                layout=layout,
            )

    def test_commit_retained_rows(self):
        for fmt in KVLayout:
            for lens in ([1, 17, 257], [16384], [300, 37, 600]):
                with self.subTest(layout=fmt, lengths=lens):
                    self._check_commit(fmt, lens, graph=False)

    def test_commit_graph_refreshes_metadata(self):
        for fmt in KVLayout:
            self._check_commit(fmt, [300, 37, 600], graph=True)

    def _check_commit(self, fmt, lens, graph):
        page, capacity = 64, 256

        spec = RequestWindowSpec.create(
            num_slots=8,
            layers=2,
            page_size=page,
            capacity=capacity,
            workspace_rows=sum(lens) + len(lens) * 128,
            kv_layout=fmt,
        )
        memory = RequestWindowMemory(spec, dtype=torch.uint8, device="cuda")
        window = memory.view

        def metadata(lengths, shift):
            req = torch.cat(
                [
                    torch.full((n,), i + 1, dtype=torch.int64, device="cuda")
                    for i, n in enumerate(lengths)
                ]
            )
            pos = torch.cat(
                [torch.arange(n, device="cuda") + 191 + shift for n in lengths]
            )
            return window_layout(
                req,
                pos,
                zero_row=window.zero_row,
                capacity=capacity,
                num_groups=len(lengths),
            )

        active = metadata(lens, 0)
        window.activate(active)
        src = window.workspace.kv_buffer[0]
        src.random_(0, 256)
        # History preparation is already complete: test the real commit method.
        window.prepared = (1, False)
        window.commit(1)
        captured = None
        if graph:
            captured = torch.cuda.CUDAGraph()
            window.prepared = (1, True)
            with torch.cuda.graph(captured):
                window.commit(1)
        for iteration in range(3):
            lengths = [17, 320, 600] if graph and iteration % 2 else lens
            active.copy_(metadata(lengths, iteration * 137))
            src.random_(0, 256)
            window.state.kv_buffer[1].fill_(193)
            window.tags.fill_(-1)
            keep = active.commit_mask.cpu()
            source = active.write_loc.cpu()[keep]
            positions = active.pos.cpu()[keep]
            target = active.req.cpu()[keep] * capacity + positions % capacity
            expected = reference(
                src.cpu(), window.state.kv_buffer[1].cpu(), source, target, page, fmt
            )
            expected_tags = window.tags[1].cpu().clone()
            expected_tags[target] = positions
            if captured is None:
                window.prepared = (1, False)
                window.commit(1)
            else:
                captured.replay()
            torch.testing.assert_close(
                window.state.kv_buffer[1].cpu(), expected, rtol=0, atol=0
            )
            torch.testing.assert_close(
                window.tags[1].cpu(), expected_tags, rtol=0, atol=0
            )
            self.assertTrue(torch.all(window.tags[0] == -1).item())


if __name__ == "__main__":
    unittest.main()
