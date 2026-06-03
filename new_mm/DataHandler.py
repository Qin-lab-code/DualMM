import os
from Args import args
import numpy as np
import scipy
import scipy.sparse as sp
from Log import log_print
import time
from torch.utils.data import DataLoader
import torch
from DataLoader import TrnData, TstData
class DataHandler:
    def __init__(self):
        self.data_directory=os.path.join(args.data_dir, args.data)
        self.trn_file = os.path.join(self.data_directory, 'train_list.npy')
        self.tst_file = os.path.join(self.data_directory, 'tst_list.npy')
        self.image_feat_file = os.path.join(self.data_directory, "image_feat.npy")
        self.text_feat_file = os.path.join(self.data_directory, "text_feat.npy")
    def get_num_users_items(self,path):
        adj = np.load(path)
        users = adj[:, 0]
        items = adj[:, 1]
        return max(users), max(items)
    def load_adj(self,path):
        adj = np.load(path)
        users = adj[:, 0]
        items = adj[:, 1]
        data = np.ones(len(users))
        adj = scipy.sparse.csr_matrix((data, (users, items)), (self.n_user,self.n_item))
        return adj
    def get_sparse_graph(self,adj_trn):
        log_print("loading adjacency matrix")
        file_path = self.data_directory + "/s_pre_adj_mat.npz"
        if os.path.exists(file_path):
            pre_adj_mat = sp.load_npz(file_path)
            log_print("successfully loaded...")
            norm_adj = pre_adj_mat
        else:
            log_print("generating adjacency matrix")
            s = time.time()
            adj_mat = sp.dok_matrix((self.n_user + self.n_item, self.n_user + self.n_item), dtype=np.float32)
            adj_mat = adj_mat.tolil()
            R = adj_trn.tocsr().tolil()
            adj_mat[:self.n_user, self.n_user:] = R
            adj_mat[self.n_user:, :self.n_user] = R.T
            adj_mat = adj_mat.todok()
            rowsum = np.array(adj_mat.sum(axis=1))
            d_inv = np.power(rowsum, -0.5).flatten()
            d_inv[np.isinf(d_inv)] = 0.0
            d_mat = sp.diags(d_inv)
            norm_adj = d_mat.dot(adj_mat)
            norm_adj = norm_adj.dot(d_mat)
            norm_adj = norm_adj.tocsr()
            end = time.time()
            log_print(f"costing {end - s}s, saved norm_mat...")
            sp.save_npz(file_path, norm_adj)
        graph = self.convert_sp_mat_to_sp_tensor(norm_adj)
        graph = graph.coalesce()
        log_print("don't split the matrix")
        return graph
    def load_data(self):
        users_trn, item_trn = self.get_num_users_items(self.trn_file)
        users_tst, item_tst =  self.get_num_users_items(self.tst_file)
        self.n_user = max(users_trn, users_tst) + 1
        self.n_item = max(item_trn, item_tst) + 1
        adj_trn=self.load_adj(self.trn_file)
        self.adj_trn=adj_trn
        adj_tst=self.load_adj(self.tst_file)
        self.graph=self.get_sparse_graph(adj_trn)
        train_dataset = TrnData(adj_trn)
        self.dict=train_dataset.csrmat
        tst_dataset = TstData(adj_tst, adj_trn)
        self.trn_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
        self.tst_loader = DataLoader(
        tst_dataset, batch_size=args.tstBat, shuffle=False, num_workers=0
    )
        self.image_feat=np.load(self.image_feat_file)
        self.text_feat=np.load(self.text_feat_file)
    def convert_sp_mat_to_sp_tensor(self,adj):
        coo = adj.tocoo().astype(np.float32)
        row = torch.Tensor(coo.row).long()
        col = torch.Tensor(coo.col).long()
        index = torch.stack([row, col])
        data = torch.FloatTensor(coo.data)
        return torch.sparse_coo_tensor(index, data, torch.Size(coo.shape))