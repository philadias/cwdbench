FUSION_LAYERS = {4: "p3", 6: "p4", 10: "p5"}



def _detect_tap_ch(model, layers):
    """Run a tiny dummy forward and read the actual channel count at each fusion tap,
    so the fusion modules match whatever YOLO11 width (n/s/m/l/x) was loaded."""
    import torch as _t
    was_training = model.training
    model.eval()
    ch = {}
    x = _t.zeros(1, 3, 64, 64)
    y = []
    with _t.no_grad():
        for m in model.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            if m.i in layers:
                ch[m.i] = x.shape[1]
            y.append(x if m.i in model.save else None)
            if m.i >= max(layers):
                break
    model.train(was_training)
    return ch
