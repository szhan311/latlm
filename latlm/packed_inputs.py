"""Coalesce small, typed graph inputs into one host-to-device transfer."""
from __future__ import annotations

import torch


class PackedInputs:
    def __init__(self, owner, host_tensors):
        layout, offset = {}, 0
        for name, host in host_tensors.items():
            offset = ((offset + 255) // 256) * 256
            size = host.numel() * host.element_size()
            layout[name] = (offset, size, host.dtype, host.shape)
            offset += size
        self.host = torch.empty(offset, dtype=torch.uint8, device='cpu',
                                pin_memory=owner.device.type == 'cuda')
        self.device = torch.empty(offset, dtype=torch.uint8, device=owner.device)
        self.host_tensors = {}
        for name, (start, size, dtype, shape) in layout.items():
            cpu = self.host.narrow(0, start, size).view(dtype).view(shape)
            gpu = self.device.narrow(0, start, size).view(dtype).view(shape)
            cpu.copy_(host_tensors[name])
            gpu.copy_(getattr(owner, name))
            self.host_tensors[name] = cpu
            setattr(owner, name, gpu)

    def copy(self):
        self.device.copy_(self.host, non_blocking=True)
