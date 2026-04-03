import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_sparse import SparseTensor
from scipy.sparse import coo_matrix, csr_matrix
from time import time

def sparse_matrix_to_tensor(sparse_matrix,device):

    coo = sparse_matrix.tocoo()
    indices = torch.LongTensor([coo.row, coo.col])
    values = torch.FloatTensor(coo.data)
    shape = coo.shape
    return torch.sparse.FloatTensor(indices, values, shape).to(device)


def coo_to_sparse_tensor(H, device):
    
    row = torch.from_numpy(H.row).long()
    col = torch.from_numpy(H.col).long()
    val = torch.from_numpy(H.data).float()

    H_st = SparseTensor(row=row, col=col, value=val,
                        sparse_sizes=H.shape).coalesce()
    return H_st.to(device)


def Split_HyperGraph_to_device(H, device, split_num=10):
    H_list = []
    length = H.shape[0] // split_num
    for i in range(split_num):
        if i == split_num - 1:
            H_list.append(H[length * i : H.shape[0]])
        else:
            H_list.append(H[length * i : length * (i + 1)])
    H_split = [SparseTensor.from_scipy(H_i).to(device) for H_i in H_list]
    return H_split


def normalize_Hyper(H):
    D_v = sp.diags(1 / (np.sqrt(H.sum(axis=1).A.ravel()) + 1e-8))
    D_e = sp.diags(1 / (np.sqrt(H.sum(axis=0).A.ravel()) + 1e-8))
    H_nomalized = D_v @ H @ D_e @ H.T @ D_v
    return H_nomalized


def mix_hypergraph(raw_graph, threshold=500):
    ui_graph, bi_graph, ub_graph = raw_graph
    uu_graph = (ub_graph @ ub_graph.T > threshold).astype(np.float32)

    bb_graph = (ub_graph.T @ ub_graph > threshold).astype(np.float32)

    ui_bi_combined = sp.vstack([ui_graph, bi_graph])
    ii_graph = (ui_bi_combined.T @ ui_bi_combined > threshold).astype(np.float32)

    H = sp.bmat([
        [uu_graph, ui_graph, ub_graph],
        [ui_graph.T, ii_graph, bi_graph.T],
        [ub_graph.T, bi_graph, bb_graph]
    ], format='csr')
    return H


class CRA_SHNN(nn.Module):
    def __init__(self, raw_graph, device, dp, l2_norm,dataset , args):
        super().__init__()
        self.device = device
        emb_size = args.emb_size
        threshold = args.threshold
        split_num = args.split_num
        self.residual = args.residual
        self.item_eb = args.item_eb
        self.item_eu = args.item_eu
        self.enhance_weight = args.enhance_weight
        self.device = device
        self.ui_graph, self.bi_graph, self.ub_graph = raw_graph
        self.num_users, self.num_bundles, self.num_items = (
            self.ub_graph.shape[0],
            self.ub_graph.shape[1],
            self.ui_graph.shape[1],
        )
        self.dataset = dataset
        
        self.H = mix_hypergraph(raw_graph)
        self.norm_H = normalize_Hyper(self.H)
        self.atom_graph = Split_HyperGraph_to_device(self.norm_H, device)
        
        print("finish generating hypergraph")
        # embeddings
        self.users_feature = nn.Parameter(
            torch.FloatTensor(self.num_users, emb_size).normal_(0, 0.5 / emb_size)
        )
        self.bundles_feature = nn.Parameter(
            torch.FloatTensor(self.num_bundles, emb_size).normal_(0, 0.5 / emb_size)
        )
        self.items_feature = nn.Parameter(
            torch.FloatTensor(self.num_items, emb_size).normal_(0, 0.5 / emb_size)
        )
        self.user_bound = nn.Parameter(
            torch.FloatTensor(emb_size, 1).normal_(0, 0.5 / emb_size)
        )
        self.drop = nn.Dropout(dp)
        self.embed_L2_norm = l2_norm

        self.bi_graph_sparse = sparse_matrix_to_tensor(self.bi_graph,self.device)
        self.ui_graph_sparse = sparse_matrix_to_tensor(self.ui_graph,self.device)
    
    def propagate(self):
        embed_0 = torch.cat([self.users_feature,self.items_feature, self.bundles_feature], dim=0)
        embed_complex = F.leaky_relu(embed_0)
        embed_1 = torch.cat([G @ embed_complex for G in self.atom_graph], dim=0)
        all_embeds = embed_0 *(1-self.residual) + self.drop(embed_1) * self.residual
        
        users_feature,items_feature, bundles_feature = torch.split(
            all_embeds, [self.num_users, self.num_items, self.num_bundles], dim=0
        )
        enhanced_bundles = bundles_feature + self.item_eb * (self.bi_graph_sparse @ items_feature) #[bundles,emb]
        bundles_feature = enhanced_bundles

        enhanced_users = users_feature + self.item_eu * (self.ui_graph_sparse @ items_feature)
        users_feature = enhanced_users

        return users_feature, bundles_feature

    def predict(self, users_feature, bundles_feature):
        pred = torch.sum(users_feature * bundles_feature, 2)
        return pred

    def regularize(self, users_feature, bundles_feature):
        loss = self.embed_L2_norm * (
            (users_feature ** 2).sum() + (bundles_feature ** 2).sum()
        )
        return loss

    def forward(self, users, bundles):
        users_feature, bundles_feature = self.propagate()
        users_embedding = users_feature[users].expand(-1, bundles.shape[1], -1)
        bundles_embedding = bundles_feature[bundles]
        pred = self.predict(users_embedding, bundles_embedding)
        loss = self.regularize(users_feature, bundles_feature)
        user_score_bound = users_feature[users] @ self.user_bound
        return pred, user_score_bound, loss

    def evaluate(self, propagate_result, users):
        users_feature, bundles_feature = propagate_result
        users_feature = users_feature[users]
        scores = users_feature @ (bundles_feature.T)
        return scores
    