"""Fusion network architecture, copied faithfully (structure, names, forward logic) from the
owner's research repo so the frozen `model_state_dict.pt` loads into an identical module graph.
No code is imported from the research repo at runtime (hard rule): this is a copy, attributed
per source file below. Python 3.10 compatible (no `X | Y` runtime use beyond what `from __future__
import annotations` already allows in type positions).

Sources (read-only, research repo `multimodal-flight-delay-propagation`):
- src/models/neural.py      -> EMB_DIM, embedding_dim(), RotationEncoder
- src/models/fusion.py      -> mlp(), draw_keep(), apply_hidden(), FusionNet, BLOCKS

Only the inference path is needed here (eval mode, nothing hidden): FusionNet.tokens() calls
draw_keep(..., training=False, force_hide=()) which always returns an all-ones "keep" tensor,
so `apply_hidden` is a no-op and `hidden_tabular` can be {} when building the net for inference.
Both helpers are still copied (not used by the engine) so a later feature (e.g. "simulate a
radar outage") can reuse FusionNet.force_hide without re-deriving this code.
"""
from __future__ import annotations

import torch
from torch import nn

EMB_DIM = 128
BLOCKS = ("text", "radar")
ARCHITECTURES = ("late", "cross_attention", "gated")


def embedding_dim(cardinality: int) -> int:
    """src/models/neural.py::embedding_dim - width of a category embedding table."""
    return int(min(16, max(2, round(1.6 * cardinality ** 0.56))))


def mlp(width: int, hidden, out: int, dropout: float, last_relu: bool) -> nn.Sequential:
    """src/models/fusion.py::mlp - Linear -> ReLU -> Dropout per hidden size, then Linear(out)."""
    layers, previous = [], width
    for size in hidden:
        layers += [nn.Linear(previous, size), nn.ReLU(), nn.Dropout(dropout)]
        previous = size
    layers.append(nn.Linear(previous, out))
    if last_relu:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def draw_keep(n: int, active, p: float, training: bool, device, force_hide=()) -> torch.Tensor:
    """src/models/fusion.py::draw_keep. In eval mode (training=False) and with an empty
    force_hide (the engine's case), this always returns all-ones: nothing is ever hidden."""
    keep = torch.ones(n, len(BLOCKS), device=device)
    for j, block in enumerate(BLOCKS):
        if training and p > 0 and active[j]:
            keep[:, j] = (torch.rand(n, device=device) >= p).float()
        if block in force_hide:
            keep[:, j] = 0.0
    return keep


def apply_hidden(numbers, codes, keep: torch.Tensor, hidden: dict):
    """src/models/fusion.py::apply_hidden. A no-op when every column of `keep` is 1 (the
    engine's default): kept for parity / a future outage-simulation feature."""
    for j, block in enumerate(BLOCKS):
        h = hidden.get(block)
        if not h:
            continue
        hide = (keep[:, j] == 0).unsqueeze(1)
        if numbers is not None and h["numbers"]:
            values = torch.tensor(h["number_values"], dtype=numbers.dtype, device=numbers.device)
            numbers = numbers.clone()
            numbers[:, h["numbers"]] = torch.where(hide, values, numbers[:, h["numbers"]])
        if codes is not None and h["codes"]:
            values = torch.tensor(h["code_values"], dtype=codes.dtype, device=codes.device)
            codes = codes.clone()
            codes[:, h["codes"]] = torch.where(hide, values, codes[:, h["codes"]])
    return numbers, codes


class RotationEncoder(nn.Module):
    """src/models/neural.py::RotationEncoder - the aircraft's earlier legs (oldest -> newest)
    through a GRU -> one vector per flight (zero vector + present=0 when there is no earlier
    leg)."""

    def __init__(self, n_numbers: int, n_statuses: int, n_airports: int, hidden: int = 64,
                status_dim: int = 4, airport_dim: int = 8):
        super().__init__()
        self.status = nn.Embedding(n_statuses, status_dim, padding_idx=0)
        self.airport = nn.Embedding(n_airports, airport_dim, padding_idx=0)
        self.gru = nn.GRU(n_numbers + status_dim + 2 * airport_dim, hidden, batch_first=True)
        self.out_dim = hidden

    def forward(self, b: dict):
        lengths = b["seq_len"]
        here = lengths > 0
        out = torch.zeros(len(lengths), self.out_dim, device=lengths.device)
        if here.any():
            codes = b["seq_codes"][here]
            x = torch.cat([b["seq_numbers"][here], self.status(codes[..., 0]),
                          self.airport(codes[..., 1]), self.airport(codes[..., 2])], dim=-1)
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths[here].cpu(), batch_first=True,
                                                       enforce_sorted=False)
            _, last = self.gru(packed)
            out[here] = last[-1]
        return out, here.float()


class FusionSpec:
    """Plain re-implementation of src/models/fusion.py::FusionSpec, enough to drive `slots`
    (the engine only ever builds it from a saved run's own settings, so validation is skipped)."""

    def __init__(self, modalities, no_destination: bool = False, drop_sources=()):
        self.modalities = tuple(modalities)
        self.no_destination = bool(no_destination)
        self.drop_sources = tuple(drop_sources)

    @property
    def slots(self) -> list:
        text_slots = (("o_metar", "metar"), ("o_taf", "taf"), ("d_metar", "metar"),
                     ("d_taf", "taf"))
        radar_slots = (("o_radar", "radar"), ("d_radar", "radar"))
        out = []
        for modality, slots in (("text", text_slots), ("radar", radar_slots)):
            if modality in self.modalities:
                out += [(slot, table, modality) for slot, table in slots
                       if not (self.no_destination and slot.startswith("d_"))]
        return out


class FusionNet(nn.Module):
    """src/models/fusion.py::FusionNet, copied faithfully. Token order: tabular (if selected),
    rotation (if selected), then the text/radar slots of spec.slots. Each token is
    layer-normalised and multiplied by its presence (0 = missing); a missing part never adds
    anything. See fusion.py's own docstring (module header) for the full description."""

    def __init__(self, arch: str, spec: FusionSpec, slot_dims, *, n_numbers: int = 0,
                cardinalities=(), sequence=None, median: float = 0.0, late_rate: float = 0.2,
                next_median: float = 0.0, token_dim: int = 128, tabular_hidden=(512, 256),
                hidden=(256,), dropout: float = 0.1, modality_dropout: float = 0.15,
                heads: int = 4, layers: int = 2, hidden_tabular: dict | None = None):
        super().__init__()
        if arch not in ARCHITECTURES:
            raise ValueError(f"unknown architecture {arch!r}: one of {ARCHITECTURES}")
        slots = spec.slots
        if len(slot_dims) != len(slots):
            raise ValueError(f"{len(slots)} slots but {len(slot_dims)} slot widths")
        has_tab = "tabular" in spec.modalities
        d = token_dim
        self.arch, self.spec, self.modality_dropout = arch, spec, modality_dropout
        slot_modality = [m for _, _, m in slots]
        self.slot_block = [BLOCKS.index(m) for m in slot_modality]
        self.hidden = {block: h for block, h in (hidden_tabular or {}).items()
                       if has_tab and (h["numbers"] or h["codes"])}
        self.active = [block in slot_modality or block in self.hidden for block in BLOCKS]
        self.force_hide: set = set()
        self.token_modality = (["tabular"] * has_tab + ["rotation"] * (sequence is not None)
                               + slot_modality)
        self.token_names = (["tabular"] * has_tab + ["rotation"] * (sequence is not None)
                            + [s for s, _, _ in slots])
        self.embeddings = nn.ModuleList(
            nn.Embedding(card, embedding_dim(card), padding_idx=0) for card in cardinalities)
        self.tabular = (mlp(n_numbers + sum(e.embedding_dim for e in self.embeddings),
                            tabular_hidden, d, dropout, last_relu=False) if has_tab else None)
        self.sequence = sequence
        self.rotation_proj = nn.Linear(sequence.out_dim, d) if sequence is not None else None
        self.slot_proj = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d), nn.ReLU(), nn.Dropout(dropout))
            for dim in slot_dims)
        n_tokens = len(self.token_names)
        self.token_norm = nn.ModuleList(nn.LayerNorm(d) for _ in range(n_tokens))
        if arch == "late":
            fused = n_tokens * d + (n_tokens - int(has_tab))
        elif arch == "cross_attention":
            self.summary = nn.Parameter(torch.zeros(1, 1, d))
            self.token_type = nn.Parameter(torch.zeros(1, n_tokens + 1, d))
            nn.init.normal_(self.summary, std=0.02)
            nn.init.normal_(self.token_type, std=0.02)
            layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True,
                                               norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.final_norm = nn.LayerNorm(d)
            fused = d
        else:
            self.gate_modalities = list(spec.modalities)
            self.gate_cols = [[j for j, m in enumerate(self.token_modality) if m == modality]
                              for modality in self.gate_modalities]
            self.group_proj = nn.ModuleDict()
            for modality, cols in zip(self.gate_modalities, self.gate_cols):
                if modality in ("text", "radar"):
                    k = len(cols)
                    self.group_proj[modality] = nn.Sequential(nn.Linear(k * d + k, d),
                                                              nn.LayerNorm(d))
            n_mod = len(self.gate_modalities)
            self.gate = nn.Linear(n_mod * d + n_mod, n_mod)
            fused = d
        self.trunk = mlp(fused, hidden, EMB_DIM, dropout, last_relu=True)
        self.minutes = nn.Linear(EMB_DIM, 1)
        self.late = nn.Linear(EMB_DIM, 1)
        self.next_minutes = nn.Linear(EMB_DIM, 1)
        with torch.no_grad():
            self.minutes.bias.fill_(median)
            self.late.bias.fill_(float(torch.log(torch.tensor(late_rate / (1 - late_rate)))))
            self.next_minutes.bias.fill_(next_median)

    def tokens(self, b: dict):
        n, device = len(b["y_delay"]), b["y_delay"].device
        keep = draw_keep(n, self.active, self.modality_dropout, self.training, device,
                         self.force_hide)
        tok, present = [], []
        if self.tabular is not None:
            numbers, codes = apply_hidden(b.get("numbers"), b.get("codes"), keep, self.hidden)
            parts = [numbers] if numbers is not None else []
            parts += [table(codes[:, j]) for j, table in enumerate(self.embeddings)]
            tok.append(self.tabular(torch.cat(parts, dim=1)))
            present.append(torch.ones(n, device=device))
        if self.sequence is not None:
            vector, here = self.sequence(b)
            tok.append(self.rotation_proj(vector))
            present.append(here)
        if len(self.slot_proj):
            slot_present = b["present"] * keep[:, self.slot_block]
            for s, proj in enumerate(self.slot_proj):
                tok.append(proj(b["slots"][s]))
                present.append(slot_present[:, s])
        present = torch.stack(present, dim=1)
        tok = torch.stack([norm(t) for norm, t in zip(self.token_norm, tok)], dim=1)
        return tok * present.unsqueeze(2), present

    def modality_vectors(self, tokens, present):
        vectors, here = [], []
        for modality, cols in zip(self.gate_modalities, self.gate_cols):
            if modality in self.group_proj:
                p = present[:, cols]
                v = self.group_proj[modality](torch.cat([tokens[:, cols].flatten(1), p], 1))
                h = p.amax(dim=1)
            else:
                v, h = tokens[:, cols[0]], present[:, cols[0]]
            vectors.append(v * h.unsqueeze(1))
            here.append(h)
        return torch.stack(vectors, dim=1), torch.stack(here, dim=1)

    def fuse(self, tokens, present):
        if self.arch == "late":
            optional = present[:, 1:] if self.tabular is not None else present
            return torch.cat([tokens.flatten(1), optional], dim=1), {}
        if self.arch == "cross_attention":
            n = len(tokens)
            x = torch.cat([self.summary.expand(n, -1, -1), tokens], dim=1) + self.token_type
            ignore = torch.cat([torch.zeros(n, 1, dtype=torch.bool, device=x.device),
                                present == 0], dim=1)
            out = self.encoder(x, src_key_padding_mask=ignore)
            return self.final_norm(out[:, 0]), {}
        vectors, here = self.modality_vectors(tokens, present)
        scores = self.gate(torch.cat([vectors.flatten(1), here], dim=1))
        weights = torch.softmax(scores.masked_fill(here == 0, -1e9), dim=1) * here
        weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-9)
        return (weights.unsqueeze(2) * vectors).sum(dim=1), {"weights": weights, "here": here}

    def embed(self, b: dict):
        tokens, present = self.tokens(b)
        fused, info = self.fuse(tokens, present)
        return self.trunk(fused), info

    def forward(self, b: dict):
        emb, _ = self.embed(b)
        return (self.minutes(emb).squeeze(1), self.late(emb).squeeze(1),
               self.next_minutes(emb).squeeze(1))
