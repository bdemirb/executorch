# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from executorch.backends.cortex_m.test.tester import CortexMQuantize, CortexMTester
from executorch.exir.dialects._ops import ops as exir_ops


class BinaryOp(torch.nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, x, y):
        return self.op(x, y)


class ContiguousOutput(BinaryOp):
    def forward(self, x, y):
        return self.op(x, y).contiguous()


def _assert_quantized_op(tester, op):
    name = "add" if op is torch.sub else op.__name__
    target = getattr(exir_ops.edge.cortex_m, f"quantized_{name}").default
    graph = tester.get_artifact().exported_program().graph
    (kernel,) = (node for node in graph.nodes if node.target == target)
    return kernel


def _check_implementation(model, inputs, op, target):
    tester = CortexMTester(model, inputs, target)
    tester.quantize().export().to_edge().run_passes()
    _assert_quantized_op(tester, op)
    tester.to_executorch().serialize()
    tester.run_method_and_compare_outputs(inputs=inputs, qtol=1, atol=1e-3)


def _check_layout_copy(model, inputs, op, target, *, expect_copy=True):
    tester = CortexMTester(model, inputs, target)
    tester.quantize().export()
    expected = tester.get_artifact().module()(*inputs)
    tester.to_edge().run_passes()
    kernel = _assert_quantized_op(tester, op)
    program = tester.get_artifact().exported_program()
    nodes = list(program.graph.nodes)
    assert (
        any(
            n.target == exir_ops.edge.dim_order_ops._to_dim_order_copy.default
            for n in kernel.all_input_nodes
        )
        == expect_copy
    )
    scale = next(
        n.args[1]
        for n in nodes
        if n.target == exir_ops.edge.cortex_m.dequantize_per_tensor.default
    )
    torch.testing.assert_close(
        program.module()(*inputs), expected, atol=scale + 1e-5, rtol=0
    )
    tester.to_executorch().serialize()


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul, torch.div])
def test_implementation_elementwise_layout(op, cortex_m_target):
    values = torch.arange(1, 25, dtype=torch.float32).reshape(1, 3, 2, 4)
    x = (values - 12).contiguous(memory_format=torch.channels_last)
    y = values.flip([2]).contiguous(memory_format=torch.channels_last)
    _check_implementation(BinaryOp(op), (x, y), op, cortex_m_target)


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul, torch.div])
@pytest.mark.parametrize(
    "lhs_format,rhs_format",
    [
        pytest.param(torch.contiguous_format, torch.channels_last, id="mixed_layout"),
        pytest.param(
            torch.channels_last, torch.contiguous_format, id="mixed_layout_reversed"
        ),
    ],
)
def test_dialect_aligns_mixed_elementwise_layout(
    op, lhs_format, rhs_format, cortex_m_target
):
    values = torch.arange(1, 25, dtype=torch.float32).reshape(1, 3, 2, 4)
    x = (values - 12).contiguous(memory_format=lhs_format)
    y = values.flip([2]).contiguous(memory_format=rhs_format)
    _check_layout_copy(BinaryOp(op), (x, y), op, cortex_m_target)


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul])
def test_implementation_channel_broadcast_layout(op, cortex_m_target):
    x = torch.full((1, 3, 2, 4), 4.0).contiguous(memory_format=torch.channels_last)
    bias = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 3, 1, 1)
    _check_implementation(ContiguousOutput(op), (x, bias), op, cortex_m_target)
    if op is torch.sub:
        _check_implementation(ContiguousOutput(op), (bias, x), op, cortex_m_target)


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul])
def test_dialect_aligns_channel_broadcast_with_noninnermost_channels(
    op, cortex_m_target
):
    x = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4).transpose(1, 2)
    bias = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 3, 1, 1)
    _check_layout_copy(ContiguousOutput(op), (x, bias), op, cortex_m_target)


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul])
def test_dialect_channel_broadcast_empty_batch(op, cortex_m_target):
    x = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 4)
    x = x.contiguous(memory_format=torch.channels_last)
    bias = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 3, 1, 1)
    inputs = (x[:0], bias)
    tester = CortexMTester(BinaryOp(op), inputs, cortex_m_target)
    tester.quantize(CortexMQuantize(calibration_samples=[(x, bias)]))
    tester.export().to_edge().run_passes()
    _assert_quantized_op(tester, op)
    graph = tester.get_artifact().exported_program().graph
    (output,) = graph.output_node().args[0]
    assert output.meta["val"].shape == op(*inputs).shape
    assert output.meta["val"].dim_order() == inputs[0].dim_order()


@pytest.mark.parametrize(
    "op,broadcast",
    [
        ("quantized_add", False),
        ("quantized_mul", False),
        ("quantized_div", False),
        ("quantized_add", True),
        ("quantized_mul", True),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_rejects_unsupported_arithmetic_layout(op, broadcast, device):
    lhs = torch.empty((1, 2, 3, 4), dtype=torch.int8, device=device)
    if broadcast:
        lhs = lhs.transpose(1, 2)
        rhs = lhs.new_empty((1, 3, 1, 1))
    else:
        rhs = lhs.contiguous(memory_format=torch.channels_last)
    args = {
        "quantized_add": (lhs, 0, 1, 0, rhs, 0, 1, 0, 0, 1, 0, -128, 127),
        "quantized_mul": (lhs, 0, rhs, 0, 0, 1, 0),
        "quantized_div": (lhs, 0, rhs, 0, 0, 1.0),
    }
    with pytest.raises(AssertionError, match="unsupported input storage orders"):
        getattr(torch.ops.cortex_m, op)(*args[op])


@pytest.mark.parametrize("batch", [0, 2])
@pytest.mark.parametrize("reverse", [False, True])
def test_meta_zero_channels(batch, reverse):
    full = torch.empty((batch, 0, 1, 1), dtype=torch.int8, device="meta")
    bias = full.new_empty((1, 0, 1, 1))
    x, y = (bias, full) if reverse else (full, bias)
    out = torch.ops.cortex_m.quantized_add(x, 0, 1, 0, y, 0, 1, 0, 0, 1, 0, -128, 127)
    assert out.shape == full.shape


@pytest.mark.parametrize("shape", [(1, 3, 1, 1), (1, 1, 2, 4)])
def test_meta_singleton_layout(shape):
    x = torch.empty(shape, dtype=torch.int8, device="meta")
    y = x.to(memory_format=torch.channels_last)
    out = torch.ops.cortex_m.quantized_mul(x, 0, y, 0, 0, 1, 0)
    assert out.shape == shape
    assert out.dim_order() == y.dim_order()


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul])
@pytest.mark.parametrize("channels", [0, 3])
def test_dialect_unsupported_broadcast_stays_in_aten(op, channels, cortex_m_target):
    x = torch.rand(2, channels, 2, 4)
    y = torch.rand(2, channels, 1, 1)
    tester = CortexMTester(BinaryOp(op), (x, y), cortex_m_target)
    tester.quantize().export()
    expected = tester.get_artifact().module()(x, y)
    tester.to_edge().run_passes()
    program = tester.get_artifact().exported_program()
    target = getattr(exir_ops.edge.aten, op.__name__).Tensor
    assert any(node.target == target for node in program.graph.nodes)
    torch.testing.assert_close(program.module()(x, y), expected)
    tester.to_executorch().serialize()


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul, torch.div])
def test_dialect_channels_last_full_like(op, cortex_m_target):
    class Fill(torch.nn.Module):
        def forward(self, x):
            return op(x, torch.full_like(x, 2.0))

    x = torch.rand(1, 3, 2, 4).contiguous(memory_format=torch.channels_last)
    _check_layout_copy(Fill(), (x,), op, cortex_m_target)


def test_dialect_vector_minus_channels_last(cortex_m_target):
    x = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 4)
    x = x.contiguous(memory_format=torch.channels_last)
    bias = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 3, 1, 1)
    _check_layout_copy(
        ContiguousOutput(torch.sub),
        (bias, x),
        torch.sub,
        cortex_m_target,
        expect_copy=False,
    )
