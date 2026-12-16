import torch


def cpu_transformer_layer(layer, x, x_size, params):
    qkv = _cpu_qkv(layer, x, params)
    v_lepe = layer.v_LePE(qkv[..., -layer.nattn_dim:], x_size)
    out, similar = layer.attn_win(qkv, v_lepe, params, x_size)
    del v_lepe
    out.add_(x)
    if similar is None:
        update = layer.convffn(layer.norm2(out), x_size)
    else:
        update = layer.convffn(layer.norm2(out), layer.norm3(similar), x_size)
    return out.add_(update)


def _cpu_qkv(layer, x, params):
    # Each projection is fully consumed before the next layer. Keep only one
    # workspace for this image, even when the head width changes (IET-light).
    b, n, _ = x.shape
    width = layer.wqkv.out_features
    buf = params.get('qkv')
    if buf is None or buf.size(-1) != width:
        buf = params['qkv'] = x.new_empty(b, n, width)
    norm = layer.norm1(x)
    if layer.wqkv.bias is None:
        torch.mm(norm.flatten(0, 1), layer.wqkv.weight.T, out=buf.flatten(0, 1))
    else:
        torch.addmm(layer.wqkv.bias, norm.flatten(0, 1), layer.wqkv.weight.T, out=buf.flatten(0, 1))
    return buf


def _stripes(x_size, radius):
    # Only split the pointwise and depthwise operators. Include the adjacent
    # rows needed by the convolution, then keep each output pixel exactly once.
    h, w = x_size
    rows = max(1, 8192 // w)
    for start in range(0, h, rows):
        end = min(start + rows, h)
        lo, hi = max(0, start - radius), min(h, end + radius)
        yield (slice(lo*w, hi*w), hi-lo, slice((start-lo)*w, (end-lo)*w), slice(start*w, end*w))


def cpu_dwconv(mod, x, x_size):
    """Compute the positional encoding with bounded intermediate storage."""
    b, n, c = x.shape
    conv = mod.depthwise_conv[0]
    result = x.new_empty((b, n, c))
    for src, height, inner, dst in _stripes(x_size, conv.padding[0]):
        u = x[:, src].view(b, height, x_size[1], c).permute(0, 3, 1, 2)
        v = conv(u.contiguous(memory_format=torch.channels_last)).flatten(2).transpose(1, 2)
        torch.ops.aten.gelu.out(v[:, inner], out=result[:, dst])
        del v
    return result


def cpu_ffn(x, x_size, fc1, dw, fc2):
    """Keep the expanded hidden features local to one stripe."""
    b, n, _ = x.shape
    conv = dw.depthwise_conv[0]
    result = x.new_empty((b, n, fc2.out_features))
    for src, height, inner, dst in _stripes(x_size, conv.padding[0]):
        u = fc1(x[:, src])
        torch.ops.aten.gelu.out(u, out=u)
        v = conv(u.view(b, height, x_size[1], -1).permute(0, 3, 1, 2))
        v = v.flatten(2).transpose(1, 2)[:, inner]
        torch.ops.aten.gelu.out(v, out=v)
        v.add_(u[:, inner])
        del u
        if b == 1:
            torch.addmm(fc2.bias, v[0], fc2.weight.T, out=result[0, dst])
        else:
            result[:, dst].copy_(fc2(v))
        del v
    return result


def cpu_attention(layer, qkv, v_lepe, params, x_size):
    try:
        from ops_cpu import iet_cpu
    except ImportError as exc:
        raise ImportError("Build IET's CPU extension with 'cd ops_cpu && python setup.py build_ext --inplace'") from exc
    b, n, _ = qkv.shape
    heads = layer.num_heads
    d = qkv.size(-1) // (3 * heads)
    qkv = qkv.view(b, n, 3, heads, d).permute(3, 2, 0, 1, 4)
    packed = params.get('packed')
    if packed is None or packed.size(-1) != d:
        packed = params['packed'] = qkv.new_empty((3, b, n, d))
    # Each head can release its previous table as soon as its rows have been
    # consumed. Accumulate the AV result into the private positional features.
    output = v_lepe.view(b, n, heads, d)
    state = params.setdefault('heads', [(None, None)] * heads)
    cascade = not layer.is_first or layer.block_idx in layer.progressive_layer
    bias = getattr(layer, 'relative_position_bias', None)
    similar = []
    self_pos = torch.arange(n) if layer.block_idx > 5 else None
    for head in range(heads):
        packed.copy_(qkv[head])
        packed[0].mul_(layer.scale)
        idx, prev = state[head]
        x, prob, idx = iet_cpu.attention(
            packed, idx, prev if cascade else None, bias[head:head+1].detach() if bias is not None else None,
            1, *x_size, layer.local_range, layer.sparse_range, layer.dilation, layer.topk_focus, layer.eps)
        output[:, :, head].add_(x)
        if layer.is_last and layer.topk_prop_3 > 0:
            ranked = torch.topk(prob, layer.topk_prop_1, dim=-1).indices
            ranked = idx.gather(-1, ranked)
            idx = iet_cpu.propagate(idx, ranked, layer.topk_prop_2, layer.topk_focus + layer.topk_prop_3)
            prob = None
        if self_pos is not None:
            pair = idx.gather(-1, torch.topk(prob, 2, dim=-1, sorted=False).indices)
            first, second = pair.unbind(-1)
            similar.append(torch.where(first == self_pos, second, first))
        state[head] = (idx, prob)
        del prev, x, idx, prob

    x = layer.proj(v_lepe)
    x_sim = None
    if similar:
        ids = torch.stack(similar, dim=2).long()
        ids.add_(torch.arange(b).view(b, 1, 1) * n).mul_(heads).add_(torch.arange(heads))
        rows = x.view(b * n * heads, -1)
        x_sim = rows.index_select(0, ids.flatten()).view_as(x)
    return x, x_sim
