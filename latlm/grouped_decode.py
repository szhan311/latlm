"""Batch consecutive known commit groups without changing their visibility.

All tokens are already known; no prediction or selection crosses a group
boundary. At every layer, a commit attends only earlier groups and the
previous cache. Current queries see all groups. This is causal prefill of
known tokens, with the original row window and original commit histories.
"""
import torch
from .graph_decode import StaticLatticeDecoder


class GroupedLatticeDecoder(StaticLatticeDecoder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.c_groups = torch.zeros(self.width, dtype=torch.long, device=self.device)
        self.slot_groups = torch.zeros(self.slots, dtype=torch.long, device=self.device)
        self.h['c_groups'] = torch.zeros_like(self.c_groups, device='cpu',
                                             pin_memory=self.device.type == 'cuda')

    def _visibility_mask(self, C, Q, new):
        self.slot_groups.index_copy_(0, self.c_slots, self.c_groups)
        earlier = self.c_groups[:, None] > self.slot_groups[None, :]
        commits = self.valid[None] | (new[None] & earlier)
        return torch.cat((commits, (self.valid | new)[None].expand(Q, self.slots)))

    @torch.no_grad()
    def round_groups(self, frontier, groups):
        if self.copied is not None:
            self.copied.synchronize()
        coords, tokens, group_ids = [], [], []
        for index, (cells, values) in enumerate(groups):
            if len(cells) != len(values):
                raise ValueError('commit tokens must align with coordinates')
            coords.extend(cells); tokens.extend(values)
            group_ids.extend([index] * len(cells))
        if len(set(coords)) != len(coords):
            raise ValueError('known commit groups repeat a cell')
        if len(coords) > self.width:
            # An unusually long known prefix can keep the original grouping;
            # never merge histories or truncate cells to fit a graph.
            if any(len(cells) > self.width for cells, _ in groups):
                raise ValueError('a commit group exceeds the prepared slots')
            for group in groups[:-1]:
                self.round_groups([], [group])
            return self.round_groups(frontier, groups[-1:])
        self.h['c_groups'].zero_()
        if group_ids:
            self.h['c_groups'][:len(group_ids)] = torch.tensor(group_ids)
        return self.round(frontier, (coords, tokens))
