import os
import torch


def mkdir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def cal_total_params(our_model):
    total_parameters = 0
    for variable in our_model.parameters():
        shape = variable.size()
        variable_parameters = 1
        for dim in shape:
            variable_parameters *= dim
        total_parameters += variable_parameters

    return total_parameters


# Mamba's Triton kernels require CUDA, so the model is moved there
# temporarily (and restored after) if it isn't already.
# FlopCounterMode can't see inside Mamba's custom kernel, so the count is
# a lower bound for Mamba-backed branches, not an exact total.
# Never raises - FLOPs are a diagnostic extra; failures are logged and
# this returns None instead.
def cal_flops(model, opt, device=None):
    from torch.utils.flop_counter import FlopCounterMode

    net = model.model if hasattr(model, "model") else model
    original_device = next(net.parameters()).device
    if device is not None:
        target_device = torch.device(device)
    elif torch.cuda.is_available():
        target_device = torch.device("cuda")
    else:
        target_device = original_device

    was_training = net.training
    net.eval()
    moved = target_device != original_device
    if moved:
        net.to(target_device)

    total_flops = None
    try:
        dummy_input = torch.randn(
            1,
            getattr(opt, "lead", 12),
            getattr(opt, "fs", 100) * getattr(opt, "data_length", 10),
            device=target_device,
        )
        flop_counter = FlopCounterMode(display=False)
        with torch.no_grad():
            with flop_counter:
                net(dummy_input)
        total_flops = flop_counter.get_total_flops()
    except Exception as e:
        print(f"[cal_flops] Warning: FLOPs computation failed, skipping ({e})")
    finally:
        if moved:
            net.to(original_device)
        if was_training:
            net.train()

    return total_flops
