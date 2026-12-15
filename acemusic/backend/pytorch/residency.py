"""Keep a host copy of a module's weights so that leaving the GPU costs no download."""

import torch


class Resident:
    """A module that visits the GPU from a host copy of its weights.

    Leaving the GPU only drops the device tensors, and returning copies from the host
    copy, so a visit costs one upload instead of a download and an upload. With
    ``pin=True`` the host copy is page-locked, which makes the upload faster but takes
    RAM the OS cannot page out; ``pin=False`` keeps ordinary memory.
    """

    def __init__(self, module, device, *, pin=True, exclude=()):
        self.device = device
        self.slots = []
        hosts = {}
        excluded = {id(owner) for child in exclude for owner in child.modules()}
        first = None
        for owner in module.modules():
            if id(owner) in excluded:
                continue
            for store in (owner._parameters, owner._buffers):
                for name, tensor in store.items():
                    if tensor is None:
                        continue
                    if first is None:
                        first = tensor
                    # Tensors registered twice stay one tensor on the device.
                    if id(tensor) not in hosts:
                        host = tensor.detach().to("cpu")
                        hosts[id(tensor)] = host.pin_memory() if pin else host
                    self.slots.append((store, name, hosts[id(tensor)], isinstance(tensor, torch.nn.Parameter)))
        self.on_device = first is not None and first.device == torch.device(device)
        if first is not None and torch.device(device).index is None:
            self.on_device = first.device.type == torch.device(device).type

    def _place(self, on_device):
        if on_device == self.on_device:
            return
        placed = {}
        for store, name, host, is_parameter in self.slots:
            if id(host) not in placed:
                placed[id(host)] = host.to(self.device, non_blocking=True) if on_device else host
            if is_parameter:
                store[name].data = placed[id(host)]
            else:
                store[name] = placed[id(host)]
        self.on_device = on_device

    def enter(self):
        self._place(True)

    def leave(self):
        self._place(False)
