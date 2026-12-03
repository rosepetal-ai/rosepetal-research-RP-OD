# RP-OD - Copyright (C) 2026 Rosepetal AI
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Rosepetal-Enterprise-License
# See LICENSE for licensing terms and commercial inquiries.
"""Export for serving: model.onnx + config.json in one folder.

ONNX contract:
  input   images  float32 [1, 3, H, W], values 0-1, letterboxed as predict() does (the model normalizes inside)
  outputs dets    float32 [1, K, 4]  boxes cxcywh, normalized 0-1 on the letterboxed input
          labels  float32 [1, K, C]  class logits: apply a sigmoid, keep the scores above the threshold; no NMS
config.json: model name, input shape, classes and the confidence threshold recommended by validation.
A TensorRT engine (or any other runtime's) is built from the ONNX on the machine that serves it.
"""
import copy
import json
import warnings
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as oh, numpy_helper as nh
import torch
import torch.nn as nn

OPSET = 17   # grid_sample (deformable attention) needs >= 16


class _Exportable(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, images):
        out = self.net(images)
        return out['pred_boxes'], out['pred_logits']


def platform_config(model_name, names, imgsz, threshold):
    return {
        'common': {'model_name': f'rpod-{model_name}', 'task': 'detection',
                   'image_shape': {'height': int(imgsz[0]), 'width': int(imgsz[1]), 'channels': 3}, 'max_batch': 1},
        'task_specific': {'classes': {str(i): n for i, n in sorted(names.items())},
                          'confidence': round(float(threshold), 4), 'iou': 0.7},
        'model_specific': {},
    }


def export_onnx(net, model_name, names, imgsz, threshold, output_dir, check=False):
    """model_name: the size ('s', 'm', 'l'); config.json names the model rpod-<size>.

    check: compare the export with PyTorch (_check). Off by default for now: the first version rejected a correct
    size-l export, and a failed check leaves a training with no ONNX at all."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / 'model.onnx'
    reference = copy.deepcopy(net).cpu().eval()
    fused = copy.deepcopy(reference).fuse()
    x = torch.rand(1, 3, int(imgsz[0]), int(imgsz[1]))
    with warnings.catch_warnings():   # tracer notices about constant shapes: expected for a fixed-size export
        warnings.simplefilter('ignore')
        torch.onnx.export(_Exportable(fused), (x,), str(onnx_path), input_names=['images'], output_names=['dets', 'labels'],
                          opset_version=OPSET, dynamo=False)
    untie_shared_initializers(onnx_path)
    unfuse_fc_add(onnx_path)
    (output_dir / 'config.json').write_text(json.dumps(platform_config(model_name, names, imgsz, threshold), indent=2))
    if check:
        _check(onnx_path, reference, x)
    return output_dir


# The OpenVINO GPU plugin compiles shared weights wrong in fp16 (0 of 18 detections on a trained model, no error):
# the decoder layers share query_pos_head, so every consumer of a weight gets its own copy (~+1 MB).
def _identity_root(graph):
    """Follows Identity chains back to their source tensor."""
    ident = {n.output[0]: n.input[0] for n in graph.node if n.op_type == 'Identity'}

    def root(name):
        while name in ident:
            name = ident[name]
        return name
    return root


def _shared(graph):
    """Initializers with more than one consumer (a graph output counts as one), directly or through Identity."""
    inits = {i.name for i in graph.initializer}
    root = _identity_root(graph)
    uses = {}
    for n in graph.node:
        if n.op_type != 'Identity':
            for t in n.input:
                if root(t) in inits:
                    uses[root(t)] = uses.get(root(t), 0) + 1
    for o in graph.output:
        if root(o.name) in inits:
            uses[root(o.name)] = uses.get(root(o.name), 0) + 1
    return sorted(k for k, v in uses.items() if v > 1)


def shared_initializers(onnx_path):
    """Names of the initializers with more than one consumer; [] once untied."""
    return _shared(onnx.load(str(onnx_path)).graph)


def untie_shared_initializers(onnx_path):
    """Rewrites the ONNX in place: each consumer of a shared initializer reads its own copy, unused Identity nodes
    go. Same outputs; a file with nothing shared is not touched."""
    model = onnx.load(str(onnx_path))
    g = model.graph
    shared = set(_shared(g))
    if not shared:
        return
    init = {i.name: i for i in g.initializer}
    root = _identity_root(g)
    names = {i.name for i in g.initializer} | {t for n in g.node for t in n.output} | {i.name for i in g.input}
    copies = {}
    for n in g.node:
        if n.op_type == 'Identity':
            continue
        for j, t in enumerate(n.input):
            r = root(t)
            if r not in shared:
                continue
            k = copies.get(r, 0)
            copies[r] = k + 1
            if k == 0 and t == r:
                continue   # the first direct consumer keeps the original
            name = f'{r}__untied{k}'
            while name in names:
                name += '_'
            names.add(name)
            g.initializer.append(nh.from_array(nh.to_array(init[r]), name))
            n.input[j] = name
    while True:   # Identity nodes left with no consumer, then initializers nobody reads
        used = {t for n in g.node for t in n.input} | {o.name for o in g.output}
        dead = [n for n in g.node if n.op_type == 'Identity' and n.output[0] not in used]
        if not dead:
            break
        for n in dead:
            g.node.remove(n)
    used = {t for n in g.node for t in n.input} | {o.name for o in g.output}
    for i in [i for i in g.initializer if i.name not in used]:
        g.initializer.remove(i)
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))


# In fp32 the OpenVINO GPU plugin fuses the last pre_bbox_head layer, its bias, the Add of inverse_sigmoid and the
# Sigmoid into one FullyConnected, and computes it wrong. Log(x) -> Log(x + 0*other) (exact for finite values) makes
# the Log depend on the FullyConnected output, so the Add can no longer be its post-op.
def _depends_on(tensor, ancestor, prod):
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


def _fusable(graph):
    """(Add, Log, other operand) for every Add fed by a Log whose input does not depend on the other operand yet."""
    prod = {t: n for n in graph.node for t in n.output}
    root = _identity_root(graph)
    constants = {i.name for i in graph.initializer} | {t for n in graph.node if n.op_type == 'Constant' for t in n.output}
    found = []
    for add in (n for n in graph.node if n.op_type == 'Add'):
        for k, t in enumerate(add.input[:2]):
            log = prod.get(t)
            if log is None or log.op_type != 'Log':
                continue
            other = add.input[1 - k]
            # DECISION: a constant operand comes out of no FullyConnected, so there is nothing to unfuse; rewriting
            # it would give the initializer a second consumer (shared again) or, once untied, a copy the check can't follow
            if root(other) in constants:
                continue
            # already fixed, or impossible: other computed from this Log (log(a) + log(b) after fixing one side)
            if _depends_on(log.input[0], other, prod) or _depends_on(other, t, prod):
                continue
            found.append((add, log, other))
    return found


def fusable_inverse_sigmoid(onnx_path):
    """Names of the Add nodes still fusable into a FullyConnected; [] once unfused."""
    return [add.name or add.output[0] for add, _, _ in _fusable(onnx.load(str(onnx_path)).graph)]


def _toposort(graph):
    """Stable topological order: a node goes after the producers of its inputs, otherwise keeps its place."""
    nodes = list(graph.node)
    prod = {t: i for i, n in enumerate(nodes) for t in n.output}
    done, order = set(), []
    for start in range(len(nodes)):
        stack = [(start, False)]
        while stack:
            i, expanded = stack.pop()
            if i in done:
                continue
            if expanded:
                done.add(i)
                order.append(nodes[i])
                continue
            stack.append((i, True))
            for t in reversed(nodes[i].input):
                if t in prod and prod[t] not in done:
                    stack.append((prod[t], False))
    order = [_copy(n) for n in order]   # detach before clearing the repeated field
    del graph.node[:]
    graph.node.extend(order)


def _copy(node):
    c = onnx.NodeProto()
    c.CopyFrom(node)
    return c


def unfuse_inverse_sigmoid(onnx_path):
    """Rewrites the ONNX in place: the input of every Log feeding an Add gets + 0*(the Add's other operand).
    Same outputs; idempotent, a file with nothing fusable is not touched."""
    model = onnx.load(str(onnx_path))
    g = model.graph
    names = {i.name for i in g.initializer} | {t for n in g.node for t in n.output} | {i.name for i in g.input}
    types = {v.name: v.type.tensor_type.elem_type
             for v in onnx.shape_inference.infer_shapes(model).graph.value_info} | \
            {v.name: v.type.tensor_type.elem_type for v in list(g.input) + list(g.output)} | \
            {i.name: i.data_type for i in g.initializer}

    def fresh(base):
        name = base
        while name in names:
            name += '_'
        names.add(name)
        return name

    sites = _fusable(g)
    if not sites:
        return
    for add, log, other in sites:
        if _depends_on(other, log.output[0], {t: n for n in g.node for t in n.output}):
            continue   # the other side of this Add was fixed first (log(a) + log(b))
        base = log.name or log.output[0]
        # DECISION: zero in the Log input's type, float32 when shape inference cannot tell (RP-OD exports float32)
        elem = types.get(log.input[0]) or onnx.TensorProto.FLOAT
        dtype = onnx.helper.tensor_dtype_to_np_dtype(elem)
        zero, z, x = fresh(f'{base}_unfuse_zero'), fresh(f'{base}_unfuse_z'), fresh(f'{base}_unfuse_x')
        g.initializer.append(nh.from_array(np.array(0, dtype), zero))
        g.node.extend([oh.make_node('Mul', [other, zero], [z], name=z),
                       oh.make_node('Add', [log.input[0], z], [x], name=x)])
        log.input[0] = x
        types[x] = elem   # the same Log may feed another Add: its next zero needs this type too
    _toposort(g)
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))


# More generally, in fp32 the plugin fuses into a FullyConnected any Add of its output with a non-constant operand
# (the inverse_sigmoid Log above, the GatherElements anchors in DEIMv2). other -> other + 0*fc_out (exact for finite
# values) makes that operand depend on the FullyConnected output, so the Add can no longer be its post-op.
def _fc_adds(graph):
    """(Add, FC output, other operand) for every Add of a FullyConnected output (MatMul/Gemm with a constant weight,
    plus a constant bias or not) with a non-constant operand that does not depend on that output yet."""
    prod = {t: n for n in graph.node for t in n.output}
    root = _identity_root(graph)
    constants = {i.name for i in graph.initializer} | {t for n in graph.node if n.op_type == 'Constant' for t in n.output}

    def const(t):
        return root(t) in constants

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

    found = []
    for add in (n for n in graph.node if n.op_type == 'Add' and len(n.input) == 2):
        for k, t in enumerate(add.input):
            other = add.input[1 - k]
            # DECISION: Add(fc1, fc2) is left alone: rewriting one side turns the other into a new site, so the fix
            # would not be idempotent in one pass; neither DEIMv2 nor RP-OD has that pattern at a failing site
            if fc(t) and not const(other) and not fc(other) and not _depends_on(other, t, prod):
                found.append((add, t, other))
                break
    return found


def fusable_fc_add(onnx_path):
    """Names of the Add nodes still fusable into a FullyConnected as a post-op; [] once unfused."""
    return [add.name or add.output[0] for add, _, _ in _fc_adds(onnx.load(str(onnx_path)).graph)]


def unfuse_fc_add(onnx_path):
    """Rewrites the ONNX in place: the non-constant operand of every Add on a FullyConnected output gets + 0*(that
    output). Same outputs; idempotent, a file with nothing fusable is not touched."""
    model = onnx.load(str(onnx_path))
    g = model.graph
    sites = _fc_adds(g)
    if not sites:
        return
    names = {i.name for i in g.initializer} | {t for n in g.node for t in n.output} | {i.name for i in g.input}
    types = {v.name: v.type.tensor_type.elem_type
             for v in onnx.shape_inference.infer_shapes(model).graph.value_info} | \
            {v.name: v.type.tensor_type.elem_type for v in list(g.input) + list(g.output)} | \
            {i.name: i.data_type for i in g.initializer}

    def fresh(base):
        name = base
        while name in names:
            name += '_'
        names.add(name)
        return name

    for add, fc, other in sites:
        base = add.name or add.output[0]
        # DECISION: zero in the FC output's type, float32 when shape inference cannot tell (RP-OD exports float32)
        dtype = onnx.helper.tensor_dtype_to_np_dtype(types.get(fc) or onnx.TensorProto.FLOAT)
        zero, z, o = fresh(f'{base}_unfuse_zero'), fresh(f'{base}_unfuse_z'), fresh(f'{base}_unfuse_o')
        g.initializer.append(nh.from_array(np.array(0, dtype), zero))
        g.node.extend([oh.make_node('Mul', [fc, zero], [z], name=z),
                       oh.make_node('Add', [other, z], [o], name=o)])
        add.input[list(add.input).index(other)] = o
    _toposort(g)
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))


# float32 rounding, accumulated in another order by ONNX Runtime, moves a detection by up to ~1e-2 on a trained
# size l at 1024x1024, and a near tie in the query selection swaps a few candidates for others with no twin at all
# (single detections then sit 0.04-0.26 apart). So the check counts twins instead of taking the worst one: over 30
# random inputs an intact export kept 89-100 % of its top detections within PARITY_TOL, weights 10 % off kept 0 %.
PARITY_TOL = 1e-2
MIN_TWIN_SHARE = 0.5


def _check(onnx_path, reference, x, top=100):
    """ONNX Runtime must reproduce PyTorch. Candidates come out sorted by score, and a 1e-6 difference can swap two
    nearly tied ones, so the comparison ignores order: most confident detections must have their twin on the other
    side."""
    try:
        import onnxruntime as ort
    except ImportError:
        return
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    dets, labels = sess.run(None, {'images': x.numpy()})
    with torch.no_grad():
        ref = reference(x)
    a = np.concatenate([dets[0], labels[0]], 1)
    b = np.concatenate([ref['pred_boxes'][0].numpy(), ref['pred_logits'][0].numpy()], 1)
    share = 1.0
    for p, q in ((a, b), (b, a)):
        best = p[np.argsort(-p[:, 4:].max(1))[:top]]
        dist = np.abs(best[:, None, :] - q[None, :, :]).max(-1).min(1)
        share = min(share, float((dist <= PARITY_TOL).mean()))
    if share < MIN_TWIN_SHARE:
        raise RuntimeError(f'exported ONNX differs from PyTorch (only {share:.0%} of the top {top} detections '
                           f'within {PARITY_TOL:g})')
