import math

import torch
from torch import nn


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class Tenc(nn.Module):
    def __init__(
        self,
        hidden_size,
        diffuser_type,
        device,
    ):
        super(Tenc, self).__init__()
        self.hidden_size = hidden_size
        self.diffuser_type = diffuser_type
        self.device = device
        self.none_embedding = nn.Embedding(
            num_embeddings=1,
            embedding_dim=self.hidden_size,
        ).to(self.device)
        nn.init.normal_(self.none_embedding.weight, 0, 1)

        self.step_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(self.hidden_size),
            nn.Linear(self.hidden_size, self.hidden_size * 2),
            nn.GELU(),
            nn.Linear(self.hidden_size * 2, self.hidden_size),
        ).to(self.device)

        if self.diffuser_type == "mlp1":
            self.diffuser = nn.Sequential(
                nn.Linear(self.hidden_size * 3, self.hidden_size)
            ).to(self.device)
        elif self.diffuser_type == "mlp2":
            self.diffuser = nn.Sequential(
                nn.Linear(self.hidden_size * 3, self.hidden_size * 2),
                nn.GELU(),
                nn.Linear(self.hidden_size * 2, self.hidden_size),
            ).to(self.device)

    def forward(self, x, h, step):
        t = self.step_mlp(step)
        res = self.diffuser(torch.cat((x, h, t), dim=1))
        return res

    def forward_uncon(self, x, step):
        h = self.none_embedding(torch.tensor([0], dtype=torch.int).to(self.device))
        h = torch.cat([h.view(1, 64)] * x.shape[0], dim=0)

        t = self.step_mlp(step)

        res = self.diffuser(torch.cat((x, h, t), dim=1))

        return res

    def predict(self, x_start, guide_info, diff, flag=0):
        if flag == 0 or flag == 1:
            x = guide_info
            item_emb = diff.sample(self.forward, self.forward_uncon, x, x_start)
        elif flag == 2:
            x = x_start + guide_info
            item_emb = diff.sample(self.forward, self.forward_uncon, x, guide_info)
        elif flag == 3:
            x = x_start
            item_emb = diff.sample(self.forward, self.forward_uncon, x, guide_info)
        return item_emb
