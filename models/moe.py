import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


class Expert(nn.Module):
    def __init__(self, feat_dim, hidden_dim):
        super(Expert, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.BatchNorm1d(feat_dim // 2),
            nn.GELU(),
            nn.Linear(feat_dim // 2, hidden_dim),
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(x)


class NoisyTopkRouter(nn.Module):
    def __init__(self, n_embed, num_experts, top_k):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.route_linear = nn.Linear(n_embed, num_experts)
        self.noise_linear = nn.Linear(n_embed, num_experts)
        self._initialize_weights()

    def _initialize_weights(self):
        nn.init.kaiming_normal_(
            self.route_linear.weight, nonlinearity='linear')
        nn.init.zeros_(self.route_linear.bias)
        nn.init.kaiming_normal_(
            self.noise_linear.weight, nonlinearity='linear')
        nn.init.zeros_(self.noise_linear.bias)

    def forward(self, x):
        logits = self.route_linear(x)
        noise_std = F.softplus(self.noise_linear(x))
        noise = torch.randn_like(logits) * noise_std
        noisy_logits = logits + noise
        topk_logits, indices = noisy_logits.topk(self.top_k, dim=-1)
        sparse_logits = torch.full_like(noisy_logits, float('-inf'))
        sparse_logits.scatter_(1, indices, topk_logits)
        routing_weights = F.softmax(sparse_logits, dim=-1)
        return routing_weights, indices


def auxiliary_loss(gating_output, indices, num_experts, beta=0.01):
    B, E = gating_output.shape
    device = gating_output.device
    used_experts = torch.zeros(E, device=device, dtype=torch.float32)
    used_experts.scatter_add_(
        0,
        indices.view(-1),
        torch.ones_like(indices.view(-1), dtype=torch.float32)
    )
    expert_usage_ratio = (used_experts > 0).float().mean()
    routing_entropy = -torch.sum(gating_output *
                                 torch.log(gating_output + 1e-10), dim=1).mean()
    usage_penalty = torch.abs(expert_usage_ratio - 0.5)
    entropy_penalty = -routing_entropy
    return beta * (usage_penalty + entropy_penalty)


class SparseMoE(nn.Module):
    def __init__(self, n_embed, experts, top_k, hidden_dim, beta=0.01):
        super().__init__()
        self.router = NoisyTopkRouter(n_embed, len(experts), top_k)
        self.experts = nn.ModuleList(experts)
        self.top_k = top_k
        self.hidden_dim = hidden_dim
        self.beta = beta
        self.auxiliary_loss = torch.tensor(0.0)

    def forward(self, x):
        B, D = x.shape
        gating_output, indices = self.router(x)
        final_output = torch.zeros(B, self.hidden_dim, device=x.device)
        for i, expert in enumerate(self.experts):
            expert_mask = (indices == i).any(dim=-1)
            if expert_mask.any():
                expert_input = x[expert_mask]
                if expert_input.size(0) == 1:
                    expert.eval()
                    expert_output = expert(expert_input)
                    expert.train()
                else:
                    expert_output = expert(expert_input)
                gating_scores = gating_output[expert_mask, i].unsqueeze(1)
                weighted_output = expert_output * gating_scores
                final_output[expert_mask] += weighted_output
        self.auxiliary_loss = auxiliary_loss(
            gating_output, indices, len(self.experts), self.beta)
        return final_output
