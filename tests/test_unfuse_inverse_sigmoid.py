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


def fusable_graph(path):
    """sigmoid(x @ W + b + log(r)): MatMul + bias, then an Add whose other operand comes out of a Log."""
    rng = np.random.default_rng(0)
    w = numpy_helper.from_array(rng.standard_normal((4, 4)).astype(np.float32), 'W')
    b = numpy_helper.from_array(rng.standard_normal(4).astype(np.float32), 'b')
    graph = helper.make_graph(
        [helper.make_node('MatMul', ['x', 'W'], ['xw']),
         helper.make_node('Add', ['xw', 'b'], ['fc']),
         helper.make_node('Log', ['r'], ['logr']),
         helper.make_node('Add', ['fc', 'logr'], ['s']),
         helper.make_node('Sigmoid', ['s'], ['y'])],
        'fusable_inverse_sigmoid',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 4]),
         helper.make_tensor_value_info('r', TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 4])],
        initializer=[w, b])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)]), str(path))
    feeds = {'x': rng.standard_normal((1, 4)).astype(np.float32),
             'r': rng.uniform(0.01, 0.99, (1, 4)).astype(np.float32)}
    return feeds


def test_unfuse_a_hand_made_graph(tmp_path):
    path = tmp_path / 'fusable.onnx'
    feeds = fusable_graph(path)
    assert fusable_inverse_sigmoid(path)
    before = run(path, feeds)
    unfuse_inverse_sigmoid(path)
    assert fusable_inverse_sigmoid(path) == []
    onnx.checker.check_model(onnx.load(str(path)))
    assert_same_outputs(before, run(path, feeds), atol=0)   # x + 0*other is exact for finite values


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


def test_export_without_unfuse_keeps_the_fusable_add(trained_ckpt, tmp_path, monkeypatch):
    """The decoder adds inverse_sigmoid(reference) to the pre_bbox_head output: without the fix it stays fusable."""
    monkeypatch.setattr('rpod.engine.exporter.unfuse_inverse_sigmoid', lambda p: None)
    out = RPOD(trained_ckpt).export(tmp_path / 'fused')
    assert fusable_inverse_sigmoid(out / 'model.onnx')


def test_export_unfuses_the_decoder(trained_ckpt, tmp_path, monkeypatch):
    m = RPOD(trained_ckpt)
    path = m.export(tmp_path / 'unfused') / 'model.onnx'
    assert fusable_inverse_sigmoid(path) == []
    # DECISION: "outputs unchanged" = same ORT outputs as the same checkpoint exported with the unfuse disabled
    monkeypatch.setattr('rpod.engine.exporter.unfuse_inverse_sigmoid', lambda p: None)
    fused = m.export(tmp_path / 'fused') / 'model.onnx'
    feeds = {'images': torch.rand(1, 3, *m.imgsz, generator=torch.Generator().manual_seed(0)).numpy()}
    assert_same_outputs(run(fused, feeds), run(path, feeds))
