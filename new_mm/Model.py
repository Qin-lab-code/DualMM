import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from Args import args
from Diffusion import Diffusion
from Tenc import Tenc


class Model(nn.Module):
    def __init__(
        self, user_num, item_num, image_feature, text_feature, graph, adj_trn, device
    ):
        super(Model, self).__init__()
        self.hidden_size = args.hidden_factor
        self.diffuser_type = args.diffuser_type
        self.device = device
        self.timesteps = args.timesteps
        self.item_num = item_num
        self.user_num = user_num
        self.image_feature = torch.from_numpy(image_feature).float().to(self.device)
        self.text_feature = torch.from_numpy(text_feature).float().to(self.device)
        self.flag_t = args.flag_t
        self.flag_v = args.flag_v
        self.uEmbs = nn.Embedding(
            num_embeddings=user_num,
            embedding_dim=self.hidden_size,
        ).to(self.device)
        nn.init.normal_(self.uEmbs.weight, 0, 1)
        self.iEmbs = nn.Embedding(
            num_embeddings=item_num,
            embedding_dim=self.hidden_size,
        ).to(self.device)
        nn.init.normal_(self.iEmbs.weight, 0, 1)
        # image用的预测
        self.i_image_denosing = Tenc(
            hidden_size=self.hidden_size,
            diffuser_type=self.diffuser_type,
            device=self.device,
        )
        self.u_image_denosing = Tenc(
            hidden_size=self.hidden_size,
            diffuser_type=self.diffuser_type,
            device=self.device,
        )
        # text用的预测
        self.i_text_denosing = Tenc(
            hidden_size=self.hidden_size,
            diffuser_type=self.diffuser_type,
            device=self.device,
        )
        self.u_text_denosing = Tenc(
            hidden_size=self.hidden_size,
            diffuser_type=self.diffuser_type,
            device=self.device,
        )
        # 加噪声工具类
        self.diff = Diffusion(self.timesteps, args.beta_start, args.beta_end, args.w)
        self.graph = graph.to(self.device)
        self.adj_trn = torch.tensor(adj_trn.toarray(), dtype=torch.float32).to(
            self.device
        )
        self.UU = self.generate_user_graph(adj_trn)
        self.trans_t = nn.Linear(args.text_dim, self.hidden_size).to(self.device)
        self.trans_i = nn.Linear(args.image_dim, self.hidden_size).to(self.device)
        self.raw_weight = nn.Parameter(torch.Tensor([0.7, 0.3]))
        self.raw_a = nn.Parameter(torch.tensor([0.3, 0.7], dtype=torch.float32))
        self.user_graph = User_Graph_sample()

    # 这里user分支的训练设计其实有点问题，后续接手的话可以考虑再优化一下，所以a必须固定，不固定的话会训很烂
    def pre_epoch_processing(self):
        self.epoch_user_graph, self.user_weight_matrix = self.topk_sample(args.node)

        self.user_weight_matrix = self.user_weight_matrix.to(self.device)

    def forward(self, user, pos, neg):
        weight = F.softmax(self.raw_weight, dim=0)
        a = [0.3, 0.7]
        i_start = self.iEmbs(pos)
        u_start = self.uEmbs(user)
        guide_info_t = self.trans_t(self.text_feature[pos])
        guide_info_i = self.trans_i(self.image_feature[pos])
        n_i_text = torch.randint(
            0,
            self.timesteps,
            (i_start.shape[0],),
            device=self.device,
        ).long()
        n_i_image = torch.randint(
            0,
            self.timesteps,
            (i_start.shape[0],),
            device=self.device,
        ).long()
        n_u_text = torch.randint(
            0,
            self.timesteps,
            (i_start.shape[0],),
            device=self.device,
        ).long()
        n_u_image = torch.randint(
            0,
            self.timesteps,
            (i_start.shape[0],),
            device=self.device,
        ).long()
        i_image_reconloss, i_image_reverse = self.diff.p_losses(
            self.i_image_denosing,
            i_start,
            guide_info_i,
            n_i_image,
            loss_type="l2",
            flag=self.flag_v,
        )
        i_text_reconloss, i_text_reverse = self.diff.p_losses(
            self.i_text_denosing,
            i_start,
            guide_info_t,
            n_i_text,
            loss_type="l2",
            flag=self.flag_t,
        )
        u_image_reconloss, u_image_reverse = self.diff.p_losses(
            self.u_image_denosing,
            u_start,
            guide_info_i,
            n_u_image,
            loss_type="l2",
            flag=self.flag_v,
        )
        u_text_reconloss, u_text_reverse = self.diff.p_losses(
            self.u_text_denosing,
            u_start,
            guide_info_t,
            n_u_text,
            loss_type="l2",
            flag=self.flag_t,
        )
        i_reverse = i_text_reverse * weight[0] + i_image_reverse * weight[1]
        u_reverse = u_text_reverse * weight[0] + u_image_reverse * weight[1]
        user_emb0 = self.uEmbs(user)
        pos_emb0 = self.iEmbs(pos)
        neg_item = pos[neg]
        neg_emb0 = self.iEmbs(neg_item)
        h_i = self.user_graph(
            self.uEmbs.weight, self.epoch_user_graph, self.user_weight_matrix, user
        )
        user_emb = u_reverse + h_i
        # 只引导user时用的itemembding
        u_pos_emb = i_start
        u_neg_emb = i_start[neg]
        # 只引导item时用的itemembding
        i_pos_emb = i_reverse
        i_neg_emb = i_reverse[neg]
        # 只引导user时的得分
        u_pos_scores = torch.mul(user_emb, u_pos_emb)
        u_pos_scores = torch.sum(u_pos_scores, dim=1)
        u_neg_scores = torch.mul(user_emb, u_neg_emb)
        u_neg_scores = torch.sum(u_neg_scores, dim=1)
        # 只引导item时的得分
        i_pos_scores = torch.mul(user_emb0, i_pos_emb)
        i_pos_scores = torch.sum(i_pos_scores, dim=1)
        i_neg_scores = torch.mul(user_emb0, i_neg_emb)
        i_neg_scores = torch.sum(i_neg_scores, dim=1)
        pos_scores = a[0] * u_pos_scores + a[1] * i_pos_scores
        neg_scores = a[0] * u_neg_scores + a[1] * i_neg_scores
        reconloss_u = u_image_reconloss * weight[1] + u_text_reconloss * weight[0]
        reconloss_i = i_image_reconloss * weight[1] + i_text_reconloss * weight[0]
        reconloss = a[0] * reconloss_u + a[1] * reconloss_i
        bprloss = torch.mean(torch.nn.functional.softplus(neg_scores - pos_scores))
        regloss = (
            (1 / 2)
            * (
                user_emb0.norm(2).pow(2)
                + pos_emb0.norm(2).pow(2)
                + neg_emb0.norm(2).pow(2)
            )
            / len(user)
        )
        u_text_reverse_loss = u_text_reverse.norm(2).pow(2) / len(user)
        u_image_reverse_loss = u_image_reverse.norm(2).pow(2) / len(user)
        i_text_reverse_loss = i_text_reverse.norm(2).pow(2) / len(pos)
        i_image_reverse_loss = i_image_reverse.norm(2).pow(2) / len(pos)
        u_reverse_loss = u_text_reverse_loss + u_image_reverse_loss
        i_reverse_loss = i_text_reverse_loss + i_image_reverse_loss
        reverse_loss = a[0] * u_reverse_loss + a[1] * i_reverse_loss
        loss = (
            reconloss * (1 - args.bpr_alpha)
            + bprloss * args.bpr_alpha
            + (regloss + torch.norm(self.raw_weight, p=2)) * args.reg_alpha
            + 2 * reverse_loss
        )
        return loss

    def prediction(self, tst_users_tensor, csrmat):
        a = self.raw_a
        weight = F.softmax(self.raw_weight, dim=0)
        guide_info_t = self.trans_t(self.text_feature)
        guide_info_i = self.trans_i(self.image_feature)
        text_iemb = self.i_text_denosing.predict(
            self.iEmbs.weight, guide_info_t, self.diff, flag=self.flag_t
        )
        image_iemb = self.i_image_denosing.predict(
            self.iEmbs.weight, guide_info_i, self.diff, flag=self.flag_v
        )
        iemb = text_iemb * weight[0] + image_iemb * weight[1]
        interaction_matrix = torch.tensor(csrmat.toarray(), device=self.device).float()
        u_guide_info_t = (
            interaction_matrix @ guide_info_t
        )  # (self.user_num, hidden_size)
        u_guide_info_i = (
            interaction_matrix @ guide_info_i
        )  # (self.user_num, hidden_size)
        text_uemb = self.u_text_denosing.predict(
            self.uEmbs.weight, u_guide_info_t, self.diff, flag=self.flag_t
        )
        image_uemb = self.u_image_denosing.predict(
            self.uEmbs.weight, u_guide_info_i, self.diff, flag=self.flag_v
        )
        uemb = text_uemb * weight[0] + image_uemb * weight[1]
        u_prediction = self.compute_prediction(
            uemb,
            self.iEmbs.weight,
            args.n_layers,
            self.graph,
            self.user_num,
            self.item_num,
            tst_users_tensor,
        )
        i_prediction = self.compute_prediction(
            self.uEmbs.weight,
            iemb,
            args.n_layers,
            self.graph,
            self.user_num,
            self.item_num,
            tst_users_tensor,
        )
        prediction = a[0] * u_prediction + a[1] * i_prediction
        return prediction

    def compute_prediction(
        self, user_emb_tmp, item_emb_tmp, n_layers, UIgraph, n_user, n_item, tst_users
    ):
        all_emb = torch.cat([user_emb_tmp, item_emb_tmp])
        embs = [all_emb]
        for _ in range(n_layers):
            all_emb = torch.sparse.mm(UIgraph, all_emb)
            embs.append(all_emb)
        embs = torch.stack(embs, dim=1)
        light_out = torch.mean(embs, dim=1)
        users_final, items_final = torch.split(light_out, [n_user, n_item])
        pred = torch.matmul(users_final[tst_users], items_final.t())
        pred = torch.sigmoid(pred)
        return pred

    def generate_user_graph(self, adj_matrix, top_k=40):
        """
        通过 user-item 交互矩阵构建用户-用户共现图，并生成 user_graph_dict
        :param adj_matrix: 用户-物品交互矩阵（SciPy 稀疏矩阵）
        :param top_k: 选择每个用户最相似的 k 个邻居
        :param save_path: 保存路径
        """
        # 计算用户-用户共现矩阵 UU = R * R^T
        UU = adj_matrix @ adj_matrix.T  # 结果是 scipy.sparse.csr_matrix

        # 存储用户共现字典
        user_graph_dict = {}

        for u in range(UU.shape[0]):
            row = UU.getrow(u).toarray().flatten()  # 获取用户 u 的相似度向量
            row[u] = 0  # 自身相似度设为 0，避免自连接

            # 取 top-k 相关用户
            top_k_users = row.argsort()[-top_k:]  # 获取索引（用户ID）
            top_k_weights = row[top_k_users]  # 获取对应的共现值（相似度）

            # 过滤掉相似度为 0 的用户
            valid_indices = top_k_weights > 0
            top_k_users = top_k_users[valid_indices].tolist()
            top_k_weights = top_k_weights[valid_indices].tolist()

            # 存入字典
            user_graph_dict[u] = (top_k_users, top_k_weights)
            self.user_graph_dict = user_graph_dict

    def topk_sample(self, k=40):
        user_graph_index = []
        user_weight_matrix = torch.zeros(len(self.user_graph_dict), k)  # 创建权重矩阵

        for i in range(len(self.user_graph_dict)):
            if len(self.user_graph_dict[i][0]) < k:
                # 如果某个用户的邻居少于 k，随机补充
                user_graph_sample = self.user_graph_dict[i][0][:k]
                user_graph_weight = self.user_graph_dict[i][1][:k]
                if len(user_graph_sample) == 0:
                    # 如果用户没有邻居，随机选取 k 个其他用户
                    user_graph_sample = np.random.choice(
                        list(self.user_graph_dict.keys()), k, replace=False
                    ).tolist()
                    user_graph_weight = [1.0 / k] * k  # 给予均匀权重
                while len(user_graph_sample) < k:
                    rand_index = np.random.randint(0, len(user_graph_sample))
                    user_graph_sample.append(user_graph_sample[rand_index])
                    user_graph_weight.append(user_graph_weight[rand_index])
            else:
                user_graph_sample = self.user_graph_dict[i][0][:k]
                user_graph_weight = self.user_graph_dict[i][1][:k]

            # # 归一化用户权重
            # if self.user_aggr_mode == 'softmax':
            user_weight_matrix[i] = F.softmax(torch.tensor(user_graph_weight), dim=0)
            # elif self.user_aggr_mode == 'mean':
            #     user_weight_matrix[i] = torch.ones(k) / k  # 取均值

            user_graph_index.append(user_graph_sample)

        return torch.tensor(user_graph_index, device=self.device), user_weight_matrix


class User_Graph_sample(torch.nn.Module):
    def __init__(self):
        super(User_Graph_sample, self).__init__()

    def forward(self, features, user_graph, user_matrix, user):
        index = user_graph  # 取出用户图索引（即用户的 top-k 相关用户）
        u_features = features[
            index
        ]  # 根据索引提取 top-k 用户的特征，形状：[num_user, k, dim_latent]

        user_matrix = user_matrix.unsqueeze(1)  # 形状变为 [num_user, 1, k]

        # 矩阵乘法，计算加权和（权重是 user_matrix，特征是 u_features）
        u_pre = torch.matmul(user_matrix, u_features)  # [num_user, 1, dim_latent]
        u_pre = u_pre.squeeze()  # 变回 [num_user, dim_latent]

        return u_pre[user]
