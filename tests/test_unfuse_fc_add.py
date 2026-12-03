# RP-OD - Copyright (C) 2026 Rosepetal AI
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Rosepetal-Enterprise-License
# See LICENSE for licensing terms and commercial inquiries.
"""In fp32 the OpenVINO GPU plugin fuses into a FullyConnected any Add of its output with a non-constant operand (the
inverse_sigmoid Log in RP-OD, the GatherElements anchors in DEIMv2) and computes it wrong: the exporter makes that
operand depend on the FullyConnected output, so the Add can no longer be its post-op."""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import pytest
import torch

from rpod import RPOD
from rpod.engine.exporter import unfuse_fc_add, fusable_fc_add  # unfuse first: the red check names it
from rpod.engine.exporter import fusable_inverse_sigmoid, unfuse_inverse_sigmoid

ATOL = 1e-6


def run(path, feeds):
    return ort.InferenceSession(str(path), providers=['CPUExecutionProvider']).run(None, feeds)


def assert_same_outputs(a, b, atol=ATOL):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, rtol=0, atol=atol)


def save(path, nodes, inputs, outputs, inits, elem=TensorProto.FLOAT):
    """Every input and output [1, 4]."""
    graph = helper.make_graph(nodes, 'g', [helper.make_tensor_value_info(n, elem, [1, 4]) for n in inputs],
                              [helper.make_tensor_value_info(n, elem, [1, 4]) for n in outputs], initializer=inits)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)]), str(path))


def fc_nodes(kind, x='x', out='fc', dtype=np.float32, rng=None):
    """The FullyConnected the plugin builds: MatMul or Gemm with a constant weight, plus a constant bias or not."""
    rng = rng or np.random.default_rng(0)
    w = numpy_helper.from_array(rng.standard_normal((4, 4)).astype(dtype), f'{out}_W')
    b = numpy_helper.from_array(rng.standard_normal(4).astype(dtype), f'{out}_b')
    if kind == 'matmul_bias':
        return [helper.make_node('MatMul', [x, w.name], [f'{out}_xw']),
                helper.make_node('Add', [f'{out}_xw', b.name], [out])], [w, b]
    if kind == 'matmul':
        return [helper.make_node('MatMul', [x, w.name], [out])], [w]
    return [helper.make_node('Gemm', [x, w.name, b.name], [out])], [w, b]


def fusable_graph(path, kind='matmul_bias', fc_first=True, prefixed=False):
    """sigmoid(fc(x) + r), r a graph input. prefixed: already sigmoid(fc + (r + 0*fc)), built by hand with no marks."""
    rng = np.random.default_rng(0)
    nodes, inits = fc_nodes(kind, rng=rng)
    other = 'r'
    if prefixed:
        inits.append(numpy_helper.from_array(np.array(0, np.float32), 'zero'))
        nodes += [helper.make_node('Mul', ['fc', 'zero'], ['fc0']), helper.make_node('Add', ['r', 'fc0'], ['r_fc'])]
        other = 'r_fc'
    nodes += [helper.make_node('Add', ['fc', other] if fc_first else [other, 'fc'], ['s']),
              helper.make_node('Sigmoid', ['s'], ['y'])]
    save(path, nodes, ['x', 'r'], ['y'], inits)
    return {'x': rng.standard_normal((1, 4)).astype(np.float32), 'r': rng.standard_normal((1, 4)).astype(np.float32)}


def depends_on(tensor, ancestor, prod):
    """True when `ancestor` is upstream of `tensor` (or is it)."""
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


def fc_adds(path):
    """(FC output, other operand, producers) of every Add of a FullyConnected output with a non-constant operand,
    read from the graph without the checker under test. Constants are followed through Identity."""
    g = onnx.load(str(path)).graph
    prod = {t: n for n in g.node for t in n.output}
    ident = {n.output[0]: n.input[0] for n in g.node if n.op_type == 'Identity'}
    consts = {i.name for i in g.initializer} | {t for n in g.node if n.op_type == 'Constant' for t in n.output}

    def const(t):
        while t in ident:
            t = ident[t]
        return t in consts

    def matmul(t):
        n = prod.get(t)
        return n is not None and n.op_type in ('MatMul', 'Gemm') and const(n.input[1])

    def fc(t):
        n = prod.get(t)
        if n is not None and n.op_type == 'Add' and len(n.input) == 2:   # bias
            a, b = n.input
            if (const(b) and matmul(a)) or (const(a) and matmul(b)):
                return True
        return matmul(t)

    pairs = []
    for add in (n for n in g.node if n.op_type == 'Add' and len(n.input) == 2):
        for k, t in enumerate(add.input):
            other = add.input[1 - k]
            if fc(t) and not const(other) and not fc(other):
                pairs.append((t, other, prod))
    return pairs


def assert_other_depends_on_fc(path):
    """The fix itself: the other operand depends on the FC output, so the Add cannot be a post-op of the FC."""
    pairs = fc_adds(path)
    assert pairs
    for fc, other, prod in pairs:
        assert depends_on(other, fc, prod), f'{other} does not depend on the FC output {fc}'


@pytest.mark.parametrize('kind', ['matmul_bias', 'matmul', 'gemm'])
@pytest.mark.parametrize('fc_first', [True, False], ids=['fc_first', 'fc_second'])
def test_unfuse_a_hand_made_graph(tmp_path, kind, fc_first):
    path = tmp_path / 'fusable.onnx'
    feeds = fusable_graph(path, kind=kind, fc_first=fc_first)
    assert fusable_fc_add(path)
    before = run(path, feeds)
    unfuse_fc_add(path)
    assert fusable_fc_add(path) == []
    assert_other_depends_on_fc(path)
    onnx.checker.check_model(onnx.load(str(path)), full_check=True)
    for x, y in zip(before, run(path, feeds)):
        np.testing.assert_array_equal(x, y)   # r + 0*fc is exact for finite values


def test_unfuse_is_idempotent(tmp_path):
    path = tmp_path / 'fusable.onnx'
    fusable_graph(path)
    unfuse_fc_add(path)
    once = path.read_bytes()
    unfuse_fc_add(path)
    assert path.read_bytes() == once


def test_a_graph_fixed_another_way_is_left_alone(tmp_path):
    """Already fc + (r + 0*fc), with no marks: not fusable, and the fix leaves the file as it is."""
    path = tmp_path / 'prefixed.onnx'
    fusable_graph(path, prefixed=True)
    assert_other_depends_on_fc(path)
    assert fusable_fc_add(path) == []
    before = path.read_bytes()
    unfuse_fc_add(path)
    assert path.read_bytes() == before


@pytest.mark.parametrize('fc_first', [True, False], ids=['fc_first', 'fc_second'])
def test_constant_operand_is_left_alone(tmp_path, fc_first):
    """Add(fc, C) with C an initializer: a constant is no post-op input to unfuse, and the file is not touched."""
    path = tmp_path / 'const.onnx'
    nodes, inits = fc_nodes('matmul_bias')
    inits.append(numpy_helper.from_array(np.arange(4, dtype=np.float32).reshape(1, 4), 'C'))
    nodes += [helper.make_node('Add', ['fc', 'C'] if fc_first else ['C', 'fc'], ['s']),
              helper.make_node('Sigmoid', ['s'], ['y'])]
    save(path, nodes, ['x'], ['y'], inits)
    assert fc_adds(path) == []
    assert fusable_fc_add(path) == []
    before = path.read_bytes()
    unfuse_fc_add(path)
    assert path.read_bytes() == before


def test_two_adds_on_one_fc_in_fp16(tmp_path):
    """Both zeros take the FC output's real type, also on the second rewrite of the same FC."""
    path = tmp_path / 'fp16.onnx'
    nodes, inits = fc_nodes('matmul_bias', dtype=np.float16)
    nodes += [helper.make_node('Add', ['fc', 'a'], ['ya']), helper.make_node('Add', ['b', 'fc'], ['yb'])]
    save(path, nodes, ['x', 'a', 'b'], ['ya', 'yb'], inits, elem=TensorProto.FLOAT16)
    rng = np.random.default_rng(1)
    feeds = {n: rng.standard_normal((1, 4)).astype(np.float16) for n in ('x', 'a', 'b')}
    assert len(fusable_fc_add(path)) == 2
    before = run(path, feeds)
    unfuse_fc_add(path)
    assert fusable_fc_add(path) == []
    assert_other_depends_on_fc(path)
    onnx.checker.check_model(onnx.load(str(path)), full_check=True)
    for x, y in zip(before, run(path, feeds)):
        np.testing.assert_array_equal(x, y)


def gather_graph(path):
    """DEIMv2 /decoder/Add: sigmoid(fc(x) + GatherElements(anchors, idx)), no Log anywhere."""
    nodes, inits = fc_nodes('matmul_bias')
    nodes += [helper.make_node('GatherElements', ['anchors', 'idx'], ['g'], axis=1),
              helper.make_node('Add', ['fc', 'g'], ['s']),
              helper.make_node('Sigmoid', ['s'], ['y'])]
    graph = helper.make_graph(
        nodes, 'g',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 4]),
         helper.make_tensor_value_info('anchors', TensorProto.FLOAT, [1, 8]),
         helper.make_tensor_value_info('idx', TensorProto.INT64, [1, 4])],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 4])], initializer=inits)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)]), str(path))
    rng = np.random.default_rng(0)
    return {'x': rng.standard_normal((1, 4)).astype(np.float32),
            'anchors': rng.standard_normal((1, 8)).astype(np.float32), 'idx': np.array([[7, 0, 3, 3]], np.int64)}


def test_gather_elements_operand_only_the_new_fix_covers(tmp_path):
    """The old fix looks for a Log and leaves this site fusable; unfuse_fc_add fixes it."""
    path = tmp_path / 'gather.onnx'
    feeds = gather_graph(path)
    before = run(path, feeds)
    assert fusable_inverse_sigmoid(path) == []
    unfuse_inverse_sigmoid(path)
    assert fusable_fc_add(path)
    unfuse_fc_add(path)
    assert fusable_fc_add(path) == []
    assert_other_depends_on_fc(path)
    onnx.checker.check_model(onnx.load(str(path)), full_check=True)
    for x, y in zip(before, run(path, feeds)):
        np.testing.assert_array_equal(x, y)


def test_old_names_still_work(tmp_path):
    """unfuse_inverse_sigmoid and fusable_inverse_sigmoid stay: they still fix sigmoid(fc + log(r))."""
    path = tmp_path / 'log.onnx'
    nodes, inits = fc_nodes('matmul_bias')
    nodes += [helper.make_node('Log', ['r'], ['lr']), helper.make_node('Add', ['fc', 'lr'], ['s']),
              helper.make_node('Sigmoid', ['s'], ['y'])]
    save(path, nodes, ['x', 'r'], ['y'], inits)
    rng = np.random.default_rng(0)
    feeds = {'x': rng.standard_normal((1, 4)).astype(np.float32),
             'r': rng.uniform(0.01, 0.99, (1, 4)).astype(np.float32)}
    before = run(path, feeds)
    assert fusable_inverse_sigmoid(path)
    unfuse_inverse_sigmoid(path)
    assert fusable_inverse_sigmoid(path) == []
    for x, y in zip(before, run(path, feeds)):
        np.testing.assert_array_equal(x, y)


def test_export_without_unfuse_keeps_fusable_adds(trained_ckpt, tmp_path, monkeypatch):
    monkeypatch.setattr('rpod.engine.exporter.unfuse_fc_add', lambda p: None)
    out = RPOD(trained_ckpt).export(tmp_path / 'fused')
    assert fusable_fc_add(out / 'model.onnx')


def test_export_unfuses_every_fc_add(trained_ckpt, tmp_path, monkeypatch):
    m = RPOD(trained_ckpt)
    path = m.export(tmp_path / 'unfused') / 'model.onnx'
    assert fusable_fc_add(path) == []
    assert_other_depends_on_fc(path)
    # DECISION: "outputs unchanged" = same ORT outputs as the same checkpoint exported with unfuse_fc_add disabled
    monkeypatch.setattr('rpod.engine.exporter.unfuse_fc_add', lambda p: None)
    fused = m.export(tmp_path / 'fused') / 'model.onnx'
    feeds = {'images': torch.rand(1, 3, *m.imgsz, generator=torch.Generator().manual_seed(0)).numpy()}
    assert_same_outputs(run(fused, feeds), run(path, feeds))
