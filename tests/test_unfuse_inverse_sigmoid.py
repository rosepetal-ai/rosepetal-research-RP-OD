# RP-OD - Copyright (C) 2026 Rosepetal AI
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Rosepetal-Enterprise-License
# See LICENSE for licensing terms and commercial inquiries.
"""In fp32 the OpenVINO GPU plugin fuses the last pre_bbox_head layer, its bias, the Add of inverse_sigmoid and the
Sigmoid into one FullyConnected, and computes it wrong: the exporter makes the Log input depend on the other Add
operand, so the Add can no longer be a post-op of that FullyConnected."""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import pytest
import torch

from rpod import RPOD
from rpod.engine.exporter import unfuse_inverse_sigmoid, fusable_inverse_sigmoid  # unfuse first: the red check names it

ATOL = 1e-6


def run(onnx_path, feeds):
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    return sess.run(None, feeds)


def assert_same_outputs(a, b, atol=ATOL):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, rtol=0, atol=atol)


def fusable_graph(path, log_first=False, prefixed=False):
    """sigmoid(x @ W + b + log(r)): MatMul + bias, then an Add whose other operand comes out of a Log.

    log_first: the Log output is the Add's first input. prefixed: already in the fixed form log(r + 0*fc), built
    by hand with no marks."""
    rng = np.random.default_rng(0)
    w = numpy_helper.from_array(rng.standard_normal((4, 4)).astype(np.float32), 'W')
    b = numpy_helper.from_array(rng.standard_normal(4).astype(np.float32), 'b')
    zero = numpy_helper.from_array(np.array(0, np.float32), 'zero')
    nodes = [helper.make_node('MatMul', ['x', 'W'], ['xw']),
             helper.make_node('Add', ['xw', 'b'], ['fc'])]
    log_in = 'r'
    if prefixed:
        nodes += [helper.make_node('Mul', ['fc', 'zero'], ['fc0']),
                  helper.make_node('Add', ['r', 'fc0'], ['r_fc'])]
        log_in = 'r_fc'
    nodes += [helper.make_node('Log', [log_in], ['logr']),
              helper.make_node('Add', ['logr', 'fc'] if log_first else ['fc', 'logr'], ['s']),
              helper.make_node('Sigmoid', ['s'], ['y'])]
    graph = helper.make_graph(
        nodes, 'fusable_inverse_sigmoid',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 4]),
         helper.make_tensor_value_info('r', TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 4])],
        initializer=[w, b] + ([zero] if prefixed else []))
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)]), str(path))
    feeds = {'x': rng.standard_normal((1, 4)).astype(np.float32),
             'r': rng.uniform(0.01, 0.99, (1, 4)).astype(np.float32)}
    return feeds


def log_adds(path):
    """(Log input, other operand) of every Add fed by a Log, read from the graph without the checker under test."""
    nodes = onnx.load(str(path)).graph.node
    prod = {o: n for n in nodes for o in n.output}
    pairs = []
    for add in (n for n in nodes if n.op_type == 'Add'):
        for k, t in enumerate(add.input):
            if t in prod and prod[t].op_type == 'Log':
                pairs.append((prod[t].input[0], add.input[1 - k], prod))
    return pairs


def depends_on(tensor, ancestor, prod):
    """True when `ancestor` is upstream of `tensor` in the graph."""
    seen, todo = set(), [tensor]
    while todo:
        t = todo.pop()
        if t == ancestor:
            return True
        if t in seen or t not in prod:
            continue
        seen.add(t)
        todo.extend(prod[t].input)
    return False


def assert_log_depends_on_other_operand(path):
    """The fix itself: the Log input depends on the Add's other operand, so the Add cannot be a post-op of it."""
    pairs = log_adds(path)
    assert pairs
    for log_in, other, prod in pairs:
        assert depends_on(log_in, other, prod), f'Log input {log_in} does not depend on {other}'


@pytest.mark.parametrize('log_first', [False, True], ids=['log_second', 'log_first'])
def test_unfuse_a_hand_made_graph(tmp_path, log_first):
    path = tmp_path / 'fusable.onnx'
    feeds = fusable_graph(path, log_first=log_first)
    assert fusable_inverse_sigmoid(path)
    before = run(path, feeds)
    unfuse_inverse_sigmoid(path)
    assert fusable_inverse_sigmoid(path) == []
    assert_log_depends_on_other_operand(path)
    onnx.checker.check_model(onnx.load(str(path)))
    assert_same_outputs(before, run(path, feeds), atol=0)   # x + 0*other is exact for finite values


def test_a_graph_fixed_another_way_is_left_alone(tmp_path):
    """Already log(r + 0*fc), with no marks: not fusable, and the fix leaves the file as it is."""
    path = tmp_path / 'prefixed.onnx'
    fusable_graph(path, prefixed=True)
    assert_log_depends_on_other_operand(path)
    assert fusable_inverse_sigmoid(path) == []
    before = path.read_bytes()
    unfuse_inverse_sigmoid(path)
    assert path.read_bytes() == before


def test_unfuse_is_idempotent(tmp_path):
    path = tmp_path / 'fusable.onnx'
    fusable_graph(path)
    unfuse_inverse_sigmoid(path)
    once = path.read_bytes()
    unfuse_inverse_sigmoid(path)
    assert path.read_bytes() == once


def test_unfuse_accepts_str(tmp_path):
    path = tmp_path / 'fusable.onnx'
    fusable_graph(path)
    assert fusable_inverse_sigmoid(str(path))
    unfuse_inverse_sigmoid(str(path))
    assert fusable_inverse_sigmoid(str(path)) == []
    assert_log_depends_on_other_operand(path)


def test_export_without_unfuse_keeps_the_fusable_add(trained_ckpt, tmp_path, monkeypatch):
    """The decoder adds inverse_sigmoid(reference) to the pre_bbox_head output: without the fix it stays fusable."""
    monkeypatch.setattr('rpod.engine.exporter.unfuse_inverse_sigmoid', lambda p: None)
    out = RPOD(trained_ckpt).export(tmp_path / 'fused')
    assert fusable_inverse_sigmoid(out / 'model.onnx')


def test_export_unfuses_the_decoder(trained_ckpt, tmp_path, monkeypatch):
    m = RPOD(trained_ckpt)
    path = m.export(tmp_path / 'unfused') / 'model.onnx'
    assert fusable_inverse_sigmoid(path) == []
    assert_log_depends_on_other_operand(path)
    # DECISION: "outputs unchanged" = same ORT outputs as the same checkpoint exported with the unfuse disabled
    monkeypatch.setattr('rpod.engine.exporter.unfuse_inverse_sigmoid', lambda p: None)
    fused = m.export(tmp_path / 'fused') / 'model.onnx'
    feeds = {'images': torch.rand(1, 3, *m.imgsz, generator=torch.Generator().manual_seed(0)).numpy()}
    assert_same_outputs(run(fused, feeds), run(path, feeds))
