"""
SpatialEx training utilities (Modified for SpatialCMN with K+1 Context).
Supports Single-Slice (SpatialEx) and Dual-Slice (SpatialEx+) modes.
"""

import os
import torch
import random
import warnings
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch.nn.functional as F

# 导入
from .model import SpatialCMN
from .model import SpatialCMN_Plus
from . import utils
from . import preprocess as pp 

warnings.filterwarnings("ignore")

class SpatialEx:
    def __init__(self, 
                 adata1, 
                 adata2=None,  # [修改] 改为可选参数，默认为 None
                 hidden_dim=512, 
                 num_slots=2048, 
                 device='cuda', 
                 learning_rate=1e-4, 
                 weight_decay=1e-5, 
                 alpha=1.0,
                 k_local=6,
                 k_global=8):
        
        self.device = device
        self.alpha = alpha
        self.k_local = k_local
        self.k_global = k_global
        
        # 判断是否为双模型模式
        self.dual_mode = (adata2 is not None)
        mode_str = "Dual-Slice (SpatialEx+)" if self.dual_mode else "Single-Slice (SpatialEx Base)"
        print(f"Initializing SpatialCMN on {device}...")
        print(f"Mode: {mode_str}")
        
        # --- 1. Data Preparation (Slice 1) ---
        print("Processing Slice 1...")
        feat1, coor1 = pp.build_spatial_context(adata1, feature_key='he', k_local=k_local, k_global=k_global)
        self.he1 = torch.FloatTensor(feat1).to(device) 
        self.coor1 = torch.FloatTensor(coor1).to(device)
        
        if hasattr(adata1.X, 'toarray'):
            self.exp1 = torch.FloatTensor(adata1.X.toarray()).to(device)
        else:
            self.exp1 = torch.FloatTensor(adata1.X).to(device)

        self.in_dim = self.he1.shape[-1]
        self.out_dim = self.exp1.shape[1]

        # --- 2. Model A Initialization ---
        self.modelA = SpatialCMN(in_dim=self.in_dim, hidden_dim=hidden_dim, out_dim=self.out_dim, num_slots=num_slots).to(device)
        self.optA = torch.optim.Adam(self.modelA.parameters(), lr=learning_rate, weight_decay=weight_decay)

        # --- 3. Data Preparation & Model B Initialization (Optional) ---
        if self.dual_mode:
            print("Processing Slice 2...")
            feat2, coor2 = pp.build_spatial_context(adata2, feature_key='he', k_local=k_local, k_global=k_global)
            self.he2 = torch.FloatTensor(feat2).to(device)
            self.coor2 = torch.FloatTensor(coor2).to(device)
            
            if hasattr(adata2.X, 'toarray'):
                self.exp2 = torch.FloatTensor(adata2.X.toarray()).to(device)
            else:
                self.exp2 = torch.FloatTensor(adata2.X).to(device)
            
            # 确保两个切片输出维度一致（如果是同一组学）
            # 如果是不同组学，这里的 out_dim 可能需要根据 exp2 单独设置，
            # 但目前的 SpatialEx 类假设 out_dim 是一样的。如果组学不同，需要修改这里。
            # 假设目前只处理相同 gene panel 或对齐后的数据：
            self.modelB = SpatialCMN(in_dim=self.in_dim, hidden_dim=hidden_dim, out_dim=self.exp2.shape[1], num_slots=num_slots).to(device)
            self.optB = torch.optim.Adam(self.modelB.parameters(), lr=learning_rate, weight_decay=weight_decay)
        else:
            self.modelB = None
            self.he2 = None
            self.coor2 = None
            self.exp2 = None

    def train(self, epochs=1000, batch_size=4096, verbose_step=50):
        self.modelA.train()
        if self.dual_mode:
            self.modelB.train()
        
        N1 = self.he1.shape[0]
        pbar = tqdm(range(epochs))
        
        for epoch in pbar:
            # --- Model A Training ---
            idx1 = torch.randperm(N1)
            batch_idx1 = idx1[:batch_size]
            
            batch_he1 = self.he1[batch_idx1]
            batch_coor1 = self.coor1[batch_idx1]
            batch_y1  = self.exp1[batch_idx1]
            
            predA, alignA = self.modelA(batch_he1, batch_coor1, gt_omics=batch_y1)
            lossA = F.mse_loss(predA, batch_y1) + self.alpha * alignA
            
            self.optA.zero_grad()
            lossA.backward()
            self.optA.step()
            
            # --- Model B Training (Optional) ---
            lossB_val = 0.0
            if self.dual_mode:
                N2 = self.he2.shape[0]
                idx2 = torch.randperm(N2)
                batch_idx2 = idx2[:batch_size]
                
                batch_he2 = self.he2[batch_idx2]
                batch_coor2 = self.coor2[batch_idx2]
                batch_y2  = self.exp2[batch_idx2]
                
                predB, alignB = self.modelB(batch_he2, batch_coor2, gt_omics=batch_y2)
                lossB = F.mse_loss(predB, batch_y2) + self.alpha * alignB
                
                self.optB.zero_grad()
                lossB.backward()
                self.optB.step()
                lossB_val = lossB.item()
            
            # --- Logging ---
            if epoch % verbose_step == 0:
                if self.dual_mode:
                    pbar.set_description(f"Ep {epoch} | A_MSE: {lossA.item():.4f} | B_MSE: {lossB_val:.4f}")
                else:
                    pbar.set_description(f"Ep {epoch} | A_MSE: {lossA.item():.4f}")

    def auto_inference(self, batch_size=4096):
        """
        [注意] 此函数原意是用于双切片互相预测 (Cross-Inference)。
        如果是单模型模式，此函数无法正常运行完整的交叉预测。
        这里做了修改：如果是单模式，仅返回 ModelA 对自身的预测（或者你可以定义其他行为）。
        """
        if not self.dual_mode:
            print("Warning: Single-slice mode enabled. auto_inference cannot perform cross-slice prediction (A->2, B->1).")
            print("Returning inference of Model A on Slice 1 instead.")
            # 单模式下，可以复用 inference 函数
            return self.inference(None, model_type='A', feature_key='he', batch_size=batch_size, use_internal_data=True)

        self.modelA.eval()
        self.modelB.eval()
        
        # --- Model A -> Slice 2 ---
        preds_A_on_2 = []
        N2 = self.he2.shape[0]
        with torch.no_grad():
            for i in range(0, N2, batch_size):
                batch_pred, _ = self.modelA(self.he2[i:i+batch_size], self.coor2[i:i+batch_size])
                preds_A_on_2.append(batch_pred.cpu())
        panelA2 = torch.cat(preds_A_on_2, dim=0).numpy()

        # --- Model B -> Slice 1 ---
        preds_B_on_1 = []
        N1 = self.he1.shape[0]
        with torch.no_grad():
            for i in range(0, N1, batch_size):
                batch_pred, _ = self.modelB(self.he1[i:i+batch_size], self.coor1[i:i+batch_size])
                preds_B_on_1.append(batch_pred.cpu())
        panelB1 = torch.cat(preds_B_on_1, dim=0).numpy()
            
        return panelA2, panelB1
    
    def inference(self, adata_full, model_type='A', feature_key='he', batch_size=4096, use_internal_data=False):
        """
        通用推理函数。
        use_internal_data: 如果为True，直接使用训练时加载的 slice 1 数据进行预测（方便调试）
        """
        from . import preprocess as pp
        from tqdm import tqdm
        
        if model_type == 'B' and not self.dual_mode:
            raise ValueError("Cannot use model_type='B' in Single-Slice mode (Model B is not trained).")

        model = self.modelA if model_type == 'A' else self.modelB
        model.eval()
        
        if use_internal_data and model_type == 'A':
            context_feat = self.he1
            context_coor = self.coor1
        elif use_internal_data and model_type == 'B':
            context_feat = self.he2
            context_coor = self.coor2
        else:
            # 常规推理，从外部 adata 构建上下文
            context_feat, context_coor = pp.build_spatial_context(adata_full, feature_key=feature_key, 
                                                                  k_local=self.k_local, k_global=self.k_global)
            context_feat = torch.FloatTensor(context_feat)
            context_coor = torch.FloatTensor(context_coor)
        
        preds = []
        num_cells = context_feat.shape[0]
        
        with torch.no_grad():
            for i in tqdm(range(0, num_cells, batch_size), desc="Inferencing"):
                batch_feat = context_feat[i : i + batch_size].to(self.device)
                batch_coor = context_coor[i : i + batch_size].to(self.device)
                # 传入坐标
                pred, _ = model(batch_feat, batch_coor, gt_omics=None)
                preds.append(pred.cpu())
        
        return torch.cat(preds, dim=0).numpy()





class SpatialEx_Plus:
    def __init__(self, 
                 adata_dict,       # e.g. {'rna': adata_rna, 'metabolite': adata_meta}
                 hidden_dim=512, 
                 num_slots=2048, 
                 device='cuda', 
                 learning_rate=1e-4, 
                 alpha=1.0,
                 k_local=6,
                 k_global=8):
        
        self.device = device
        self.alpha = alpha
        self.k_local = k_local
        self.k_global = k_global
        self.modality_names = list(adata_dict.keys())
        
        # 1. 准备数据字典
        self.data_store = {}
        omics_configs = {}
        
        print("Initializing SpatialCMN+ Multi-Omics Model...")
        
        # 假设所有模态使用相同的 HE 特征提取方式
        in_dim = 0
        
        for name, adata in adata_dict.items():
            print(f"Processing modality: {name} ...")
            # 构建上下文 (HE features + Coords)
            feat, coor = pp.build_spatial_context(adata, feature_key='he', k_local=k_local, k_global=k_global)
            
            # 转为 Tensor
            he_tensor = torch.FloatTensor(feat).to(device)
            coor_tensor = torch.FloatTensor(coor).to(device)
            
            if hasattr(adata.X, 'toarray'):
                exp_tensor = torch.FloatTensor(adata.X.toarray()).to(device)
            else:
                exp_tensor = torch.FloatTensor(adata.X).to(device)
            
            self.data_store[name] = {
                'he': he_tensor,
                'coor': coor_tensor,
                'exp': exp_tensor,
                'N': he_tensor.shape[0]
            }
            
            omics_configs[name] = exp_tensor.shape[1]
            in_dim = he_tensor.shape[-1]

        # 2. 初始化模型
        self.model = SpatialCMN_Plus(
            omics_configs=omics_configs,
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_slots=num_slots
        ).to(device)
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

    def train(self, epochs=1000, batch_size=4096, verbose_step=50):
        self.model.train()
        pbar = tqdm(range(epochs))
        
        for epoch in pbar:
            total_loss_val = 0
            # 策略：每一轮，对每个模态都采样一个 batch 进行更新
            # 这比混合 batch 更简单，且适用于不同模态细胞数不一致的情况
            
            self.optimizer.zero_grad()
            current_epoch_loss = 0
            
            for name in self.modality_names:
                data = self.data_store[name]
                N = data['N']
                
                # 随机采样
                idx = torch.randperm(N)[:batch_size]
                batch_he = data['he'][idx]
                batch_coor = data['coor'][idx]
                batch_y = data['exp'][idx]
                
                # 构造 GT 字典，当前模态有值，其他为 None (Masked Training)
                gt_dict = {k: (batch_y if k == name else None) for k in self.modality_names}
                
                # 前向传播
                preds, align_loss = self.model(batch_he, batch_coor, gt_omics_dict=gt_dict)
                
                # 计算损失
                # 1. 重建损失 (MSE)
                recon_loss = F.mse_loss(preds[name], batch_y)
                
                # 2. 总损失
                loss = recon_loss + self.alpha * align_loss
                loss.backward() # 累积梯度
                
                current_epoch_loss += loss.item()
            
            self.optimizer.step()
            
            if epoch % verbose_step == 0:
                pbar.set_description(f"Ep {epoch} | Loss: {current_epoch_loss:.4f}")

    def inference(self, adata, modality_key, feature_key='he', batch_size=4096):
        """
        modality_key: 'rna' 或 'metabolite'，指定预测哪个头
        """
        self.model.eval()
        
        # 构建上下文
        context_feat, context_coor = pp.build_spatial_context(
            adata, feature_key=feature_key, 
            k_local=self.k_local, k_global=self.k_global
        )
        context_feat = torch.FloatTensor(context_feat)
        context_coor = torch.FloatTensor(context_coor)
        
        preds = []
        num_cells = context_feat.shape[0]
        
        with torch.no_grad():
            for i in tqdm(range(0, num_cells, batch_size), desc=f"Inferencing {modality_key}"):
                batch_feat = context_feat[i : i + batch_size].to(self.device)
                batch_coor = context_coor[i : i + batch_size].to(self.device)
                
                # 预测
                batch_preds, _ = self.model(batch_feat, batch_coor, gt_omics_dict=None)
                preds.append(batch_preds[modality_key].cpu())
        
        return torch.cat(preds, dim=0).numpy()
    


class SpatialEx_Time:
    """
    专门为单组学、多切片/时序数据设计的训练管线。
    强制所有切片共享同一个 SpatialCMN 基础模型的所有权重。
    在构建图（Context）时严格物理隔离，在训练时 Batch 融合。
    """
    def __init__(self, 
                 adata_train_list,  # 传入一个包含所有训练切片的列表 e.g., [adata_E12, adata_E13]
                 hidden_dim=512, 
                 num_slots=2048, 
                 device='cuda', 
                 learning_rate=1e-4, 
                 weight_decay=1e-5, 
                 alpha=1.0,
                 k_local=6,
                 k_global=8):
        
        self.device = device
        self.alpha = alpha
        self.k_local = k_local
        self.k_global = k_global
        
        print(f"Initializing SpatialCMN for Time-Series (Fully Shared Weights) on {device}...")
        
        all_he = []
        all_coor = []
        all_exp = []
        
        # 1. 独立为每个切片构建局部空间上下文 (严格物理隔离)
        for i, adata in enumerate(adata_train_list):
            print(f"Processing Train Slice {i+1}/{len(adata_train_list)}...")
            
            # 这里保证了细胞只会在自己所在的切片里找邻居
            feat, coor = pp.build_spatial_context(adata, feature_key='he', 
                                                  k_local=k_local, k_global=k_global)
            
            he_tensor = torch.FloatTensor(feat)
            coor_tensor = torch.FloatTensor(coor)
            
            if hasattr(adata.X, 'toarray'):
                exp_tensor = torch.FloatTensor(adata.X.toarray())
            else:
                exp_tensor = torch.FloatTensor(adata.X)
            
            all_he.append(he_tensor)
            all_coor.append(coor_tensor)
            all_exp.append(exp_tensor)
            
        # 2. 在 Batch 维度 (dim=0) 强行融合所有切片的数据
        self.train_he = torch.cat(all_he, dim=0).to(device)
        self.train_coor = torch.cat(all_coor, dim=0).to(device)
        self.train_exp = torch.cat(all_exp, dim=0).to(device)
        
        self.N_total = self.train_he.shape[0]
        self.in_dim = self.train_he.shape[-1]
        self.out_dim = self.train_exp.shape[1]
        
        print(f"Total training cells across all pooled slices: {self.N_total}")
        
        # 3. 初始化单一的 SpatialCMN 基础模型 (权重完全共享)
        self.model = SpatialCMN(in_dim=self.in_dim, 
                                hidden_dim=hidden_dim, 
                                out_dim=self.out_dim, 
                                num_slots=num_slots).to(device)
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), 
                                          lr=learning_rate, 
                                          weight_decay=weight_decay)

    def train(self, epochs=1000, batch_size=4096, verbose_step=50):
        self.model.train()
        pbar = tqdm(range(epochs))
        
        for epoch in pbar:
            # 每一轮随机打乱融合后的数据集，让模型同时看到不同切片的特征
            idx = torch.randperm(self.N_total)
            batch_idx = idx[:batch_size]
            
            batch_he = self.train_he[batch_idx]
            batch_coor = self.train_coor[batch_idx]
            batch_y  = self.train_exp[batch_idx]
            
            # 前向传播
            pred, align_loss = self.model(batch_he, batch_coor, gt_omics=batch_y)
            
            # 计算损失
            recon_loss = F.mse_loss(pred, batch_y)
            loss = recon_loss + self.alpha * align_loss
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            if epoch % verbose_step == 0:
                pbar.set_description(f"Ep {epoch} | Total Loss: {loss.item():.4f} | Recon: {recon_loss.item():.4f}")

    def inference(self, adata_test, feature_key='he', batch_size=4096):
        self.model.eval()
        
        print("Building context for Test Slice...")
        # 同样，在测试切片内部独立构建上下文
        context_feat, context_coor = pp.build_spatial_context(
            adata_test, feature_key=feature_key, 
            k_local=self.k_local, k_global=self.k_global
        )
        context_feat = torch.FloatTensor(context_feat)
        context_coor = torch.FloatTensor(context_coor)
        
        preds = []
        num_cells = context_feat.shape[0]
        
        with torch.no_grad():
            for i in tqdm(range(0, num_cells, batch_size), desc="Inferencing Time-Series"):
                batch_feat = context_feat[i : i + batch_size].to(self.device)
                batch_coor = context_coor[i : i + batch_size].to(self.device)
                
                batch_preds, _ = self.model(batch_feat, batch_coor, gt_omics=None)
                preds.append(batch_preds.cpu())
        
        return torch.cat(preds, dim=0).numpy()
    







class SpatialCMN_Time_Pipeline:
    """
    针对时空序列预测设计的完整训练管线。
    结合了 CMN (跨模态记忆矩阵) 与 Temporal Cross-Attention (历史演化约束)。
    """
    def __init__(self, 
                 adata_hist,       # 历史时刻的数据 (例如 E12.5)
                 adata_curr,       # 当前时刻的数据 (例如 E13.5)
                 hidden_dim=512, 
                 num_slots=4096,   # [新增] 暴露给外部的记忆槽参数
                 alpha=1.0,        # [新增] 暴露给外部的对齐损失权重
                 device='cuda', 
                 learning_rate=1e-4, 
                 k_spatial=6, 
                 k_temporal=4):
        
        self.device = device
        self.alpha = alpha
        self.k_spatial = k_spatial
        self.k_temporal = k_temporal
        
        print(f"Building Spatiotemporal Context for Training... (k_spatial={k_spatial}, k_temporal={k_temporal})")
        # 调用 preprocess.py 中的时空序列构建函数
        s_feat, s_coor, t_feat, t_omics = pp.build_spatiotemporal_context(
            adata_curr=adata_curr, adata_hist=adata_hist, 
            k_spatial=k_spatial, k_temporal=k_temporal
        )
        
        # 将数据挂载到 GPU
        self.train_s_feat = torch.FloatTensor(s_feat).to(device)
        self.train_s_coor = torch.FloatTensor(s_coor).to(device)
        self.train_t_feat = torch.FloatTensor(t_feat).to(device)
        self.train_t_omics = torch.FloatTensor(t_omics).to(device)
        
        # 获取当前时刻的 Ground Truth
        y_gt = adata_curr.X.toarray() if hasattr(adata_curr.X, 'toarray') else adata_curr.X
        self.train_y = torch.FloatTensor(y_gt).to(device)
        
        self.N_total = self.train_s_feat.shape[0]
        in_dim = self.train_s_feat.shape[-1]
        out_dim = self.train_y.shape[-1]
        
        print(f"Initializing SpatialCMN_Temporal (num_slots={num_slots}, alpha={alpha})...")
        # 实例化核心网络，将 num_slots 传递下去
        from .model import SpatialCMN_Temporal
        self.model = SpatialCMN_Temporal(in_dim=in_dim, 
                                         hidden_dim=hidden_dim, 
                                         out_dim=out_dim,
                                         num_slots=num_slots).to(device)
                                         
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

    def train(self, epochs=500, batch_size=2048, verbose_step=50):
        self.model.train()
        pbar = tqdm(range(epochs), desc="Training Spatiotemporal Model")
        
        for epoch in pbar:
            # 打乱数据
            idx = torch.randperm(self.N_total)
            batch_idx = idx[:batch_size]
            
            b_s_feat = self.train_s_feat[batch_idx]
            b_s_coor = self.train_s_coor[batch_idx]
            b_t_feat = self.train_t_feat[batch_idx]
            b_t_omics = self.train_t_omics[batch_idx]
            b_y = self.train_y[batch_idx]
            
            # 前向传播：传入 GT 以计算 CMN 的蒸馏/对齐损失
            pred, align_loss = self.model(b_s_feat, b_s_coor, b_t_feat, b_t_omics, gt_omics=b_y)
            
            # 损失计算 = 重构损失 + alpha * 对齐损失
            recon_loss = F.mse_loss(pred, b_y)
            loss = recon_loss + self.alpha * align_loss
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            if epoch % verbose_step == 0:
                pbar.set_description(f"Ep {epoch} | Tot: {loss.item():.4f} | Rec: {recon_loss.item():.4f} | Align: {align_loss.item():.4f}")

    def inference(self, adata_test_hist, adata_test_curr, batch_size=2048):
        """
        推理阶段: 给定一个历史切片(提供约束)，推理当前切片的表达
        """
        self.model.eval()
        print("Building Spatiotemporal Context for Inference...")
        
        s_feat, s_coor, t_feat, t_omics = pp.build_spatiotemporal_context(
            adata_curr=adata_test_curr, adata_hist=adata_test_hist, 
            k_spatial=self.k_spatial, k_temporal=self.k_temporal
        )
        
        s_feat = torch.FloatTensor(s_feat)
        s_coor = torch.FloatTensor(s_coor)
        t_feat = torch.FloatTensor(t_feat)
        t_omics = torch.FloatTensor(t_omics)
        
        preds = []
        with torch.no_grad():
            for i in tqdm(range(0, s_feat.shape[0], batch_size), desc="Inferencing"):
                b_s_feat = s_feat[i:i+batch_size].to(self.device)
                b_s_coor = s_coor[i:i+batch_size].to(self.device)
                b_t_feat = t_feat[i:i+batch_size].to(self.device)
                b_t_omics = t_omics[i:i+batch_size].to(self.device)
                
                # 推理时不传 gt_omics
                b_pred, _ = self.model(b_s_feat, b_s_coor, b_t_feat, b_t_omics, gt_omics=None)
                preds.append(b_pred.cpu())
                
        return torch.cat(preds, dim=0).numpy()
