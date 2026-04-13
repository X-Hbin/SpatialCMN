import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# [新增类] 方案一：空间位置编码
class SpatialPositionalEncoding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        # 将 2维坐标 (x, y) 映射到 d_model 维度
        self.pos_mlp = nn.Sequential(
            nn.Linear(2, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, d_model)
        )

    def forward(self, coords):
        # coords: [Batch, Seq_Len, 2]
        return self.pos_mlp(coords)

class MemoryBlock(nn.Module):
    """
    CMN 核心记忆模块 (保持不变)
    """
    def __init__(self, channel, num_slots):
        super(MemoryBlock, self).__init__()
        self.channel = channel
        self.memory = nn.Parameter(torch.FloatTensor(num_slots, channel))
        nn.init.xavier_uniform_(self.memory)
        self.key_proj = nn.Linear(channel, channel, bias=False)
        self.value_proj = nn.Linear(channel, channel, bias=False)

    def forward(self, query):
        K = self.key_proj(self.memory)
        att_logits = torch.matmul(query, K.t()) / math.sqrt(self.channel)
        att_weights = F.softmax(att_logits, dim=-1)
        V = self.value_proj(self.memory)
        context = torch.matmul(att_weights, V)
        return context, att_weights

class SpatialCMN(nn.Module):
    """
    修改后的 SpatialCMN：支持位置编码 + 任意长度序列输入 + 组学重构约束
    """
    def __init__(self, 
                 in_dim=1024,      
                 hidden_dim=512,   
                 out_dim=500,      
                 num_slots=2048,   
                 num_layers=2,     
                 dropout=0.1):
        super(SpatialCMN, self).__init__()
        
        self.hidden_dim = hidden_dim

        # 1. 视觉编码器
        self.img_adapter = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # [新增] 位置编码器
        self.pos_encoder = SpatialPositionalEncoding(hidden_dim)

        # 2. 组学编码器 (用于提取 q_omics)
        self.omics_adapter = nn.Sequential(
            nn.Linear(out_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), 
            nn.ReLU()
        )
        
        # [修改: 方案B新增] 组学解码器 (用于重构约束，防止 omics_adapter 乱学)
        self.omics_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )

        # 3. 共享记忆模块
        self.cmn_memory = MemoryBlock(hidden_dim, num_slots)

        # 4. 特征融合层
        self.fusion = nn.Linear(hidden_dim * 2, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)

        # 5. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=4, 
            dim_feedforward=hidden_dim*2, 
            dropout=dropout, 
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 6. 回归头 (视觉 -> 组学预测)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim) 
        )

    def forward(self, he_features, coords, gt_omics=None):
        """
        Args:
            he_features: [batch, Seq_Len, in_dim]
            coords:      [batch, Seq_Len, 2]  
            gt_omics:    [batch, out_dim]
        """
        batch_size, seq_len, feat_dim = he_features.shape 
        
        # ==========================
        # Part A: 视觉推理通路
        # ==========================
        
        # 1. [Flatten] 
        flat_input = he_features.view(batch_size * seq_len, feat_dim)
        
        # 2. 编码 & Memory 查询
        q_img = self.img_adapter(flat_input) 
        img_context, img_attn = self.cmn_memory(q_img)
        
        # 3. 融合
        combined = torch.cat([q_img, img_context], dim=1)
        feat_flat = self.fusion(combined)
        feat_flat = self.layer_norm(feat_flat + q_img)
        
        # 4. [Reshape]
        feat_seq = feat_flat.view(batch_size, seq_len, -1)

        # 5. 加上位置编码 
        pe = self.pos_encoder(coords) # [batch, seq_len, hidden]
        feat_seq = feat_seq + pe      # Element-wise add
        
        # 6. Transformer 推理
        feat_transformed = self.transformer(feat_seq)
        
        # 7. 提取中心点 (Center Spot, index 0)
        center_feat = feat_transformed[:, 0, :] 
        pred_omics = self.head(center_feat)

        # ==========================
        # Part B: 组学对齐通路 (含重构约束)
        # ==========================
        align_loss = torch.tensor(0.0, device=he_features.device)
        
        if not self.training:
            gt_omics = None

        if gt_omics is not None:
            # 1. 组学特征降维
            q_omics = self.omics_adapter(gt_omics)
            
            # [关键修正] 2. 先通过 Memory 获取 context 和 attention
            omics_context, omics_attn = self.cmn_memory(q_omics)
            
            # [关键修正] 3. 用 omics_context 去重构！(迫使 Memory 学习组学语义)
            recon_omics = self.omics_decoder(omics_context)
            omics_recon_loss = F.mse_loss(recon_omics, gt_omics)

            # 4. 计算对齐损失 (依然 detach 保护老师的注意力不被学生的愚蠢早期预测带偏)
            img_attn_seq = img_attn.view(batch_size, seq_len, -1)
            center_img_attn = img_attn_seq[:, 0, :] 
            attention_mse_loss = F.mse_loss(center_img_attn, omics_attn.detach())
            
            # 5. 总对齐损失 (建议给重构加个超参权重 β，比如 0.1 或 1.0)
            align_loss = attention_mse_loss + omics_recon_loss

        return pred_omics, align_loss
    

class SpatialCMN_Plus(nn.Module):
    def __init__(self, 
                 omics_configs,    # e.g., {'rna': 2000, 'metabolite': 500}
                 in_dim=1024,      
                 hidden_dim=512,   
                 num_slots=2048,   
                 num_layers=2,     
                 dropout=0.1):
        super(SpatialCMN_Plus, self).__init__()
        
        self.hidden_dim = hidden_dim
        
        # 1. 共享视觉编码器 (Shared H&E Encoder)
        self.img_adapter = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 2. 共享记忆模块 (Shared Memory Hub)
        self.cmn_memory = MemoryBlock(hidden_dim, num_slots)
        
        # 3. 模态特定的适配器与解码器 (用于训练时的对齐与重构约束)
        self.omics_adapters = nn.ModuleDict()
        self.omics_decoders = nn.ModuleDict() # [修改: 方案B新增]
        
        for name, dim in omics_configs.items():
            # 编码器
            self.omics_adapters[name] = nn.Sequential(
                nn.Linear(dim, hidden_dim),
                nn.LayerNorm(hidden_dim), 
                nn.ReLU()
            )
            # [修改: 方案B新增] 解码器
            self.omics_decoders[name] = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, dim)
            )

        # 4. 共享特征融合与位置编码
        self.fusion = nn.Linear(hidden_dim * 2, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.pos_encoder = SpatialPositionalEncoding(hidden_dim)

        # 5. 共享 Transformer (Shared Spatial Context)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=4, 
            dim_feedforward=hidden_dim*2, 
            dropout=dropout, 
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 6. 独立预测头 (Independent Prediction Heads)
        self.heads = nn.ModuleDict()
        for name, dim in omics_configs.items():
            self.heads[name] = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, dim) 
            )

    def forward(self, he_features, coords, gt_omics_dict=None):
        """
        Args:
            gt_omics_dict: {'rna': tensor, 'metabolite': tensor} or None
        """
        batch_size, seq_len, feat_dim = he_features.shape 
        
        # --- Part A: 共享视觉推理 ---
        flat_input = he_features.view(batch_size * seq_len, feat_dim)
        q_img = self.img_adapter(flat_input) 
        img_context, img_attn = self.cmn_memory(q_img)
        
        combined = torch.cat([q_img, img_context], dim=1)
        feat_flat = self.fusion(combined)
        feat_flat = self.layer_norm(feat_flat + q_img)
        
        feat_seq = feat_flat.view(batch_size, seq_len, -1)
        pe = self.pos_encoder(coords)
        feat_seq = feat_seq + pe
        
        feat_transformed = self.transformer(feat_seq)
        center_feat = feat_transformed[:, 0, :] 
        
        # 多头预测
        predictions = {}
        for name, head in self.heads.items():
            predictions[name] = head(center_feat)

        # --- Part B: 多模态对齐损失与重构约束 ---
        align_loss = torch.tensor(0.0, device=he_features.device)
        
        if self.training and gt_omics_dict is not None:
            img_attn_seq = img_attn.view(batch_size, seq_len, -1)
            center_img_attn = img_attn_seq[:, 0, :] 
            
            valid_count = 0
            for name, gt_data in gt_omics_dict.items():
                if gt_data is not None and name in self.omics_adapters:
                    # 1. 降维
                    q_omics = self.omics_adapters[name](gt_data)
                    
                    # [关键修正] 2. 查询 Memory 获取组学上下文
                    omics_context, omics_attn = self.cmn_memory(q_omics)
                    
                    # [关键修正] 3. 使用 context 计算重构损失
                    recon_omics = self.omics_decoders[name](omics_context)
                    omics_recon_loss = F.mse_loss(recon_omics, gt_data)
                    
                    # 4. 计算对齐损失
                    attention_mse_loss = F.mse_loss(center_img_attn, omics_attn.detach())
                    
                    # 5. 累加混合损失
                    align_loss += (attention_mse_loss + omics_recon_loss)
                    valid_count += 1
            
            if valid_count > 0:
                align_loss = align_loss / valid_count

        return predictions, align_loss
    





class SpatialCMN_Temporal(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_slots=4096, n_heads=8, num_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # 1. 投影层与位置编码
        self.img_proj = nn.Linear(in_dim, hidden_dim)
        self.omics_proj = nn.Linear(out_dim, hidden_dim)
        self.pos_encoder = SpatialPositionalEncoding(hidden_dim) # 使用你原有的位置编码
        
        # 2. 空间 Transformer (提取当前切片上下文)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=n_heads, 
                                                   dim_feedforward=hidden_dim*4, 
                                                   dropout=dropout, batch_first=True)
        self.spatial_transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # =================================================================
        # 3. 核心修复：找回你的 CMN 记忆矩阵！(恢复 num_slots 参数)
        self.cmn_memory = MemoryBlock(hidden_dim, num_slots)
        self.omics_decoder = nn.Linear(hidden_dim, out_dim)
        # =================================================================
        
        # 4. 历史约束的 Temporal Cross-Attention
        self.cross_attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=n_heads, 
                                                     dropout=dropout, batch_first=True)
        
        # 5. 融合与预测头
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, spatial_feat, spatial_coor, temporal_feat, temporal_omics, gt_omics=None):
        # --- 阶段 1：当前时刻的空间自注意力 ---
        x_spatial = self.img_proj(spatial_feat)
        pos_emb = self.pos_encoder(spatial_coor)
        x_spatial = x_spatial + pos_emb  
        
        spatial_out = self.spatial_transformer(x_spatial)
        center_feat = spatial_out[:, 0, :]  # [Batch, hidden_dim]
        
        # --- 阶段 2：通过 CMN 记忆矩阵获取跨模态 Context ---
        # img_context 包含了模型基于“共享字典”翻译出的初始组学特征
        img_context, img_attn = self.cmn_memory(center_feat)
        
        # --- 阶段 3：加入历史约束 (Temporal Cross-Attention) ---
        q_temporal = img_context.unsqueeze(1) # [Batch, 1, hidden_dim]
        k_temporal = self.img_proj(temporal_feat) # [Batch, K_temporal, hidden_dim]
        v_temporal = self.omics_proj(temporal_omics) # [Batch, K_temporal, hidden_dim]
        
        attn_out, _ = self.cross_attention(query=q_temporal, key=k_temporal, value=v_temporal)
        attn_out = attn_out.squeeze(1) # [Batch, hidden_dim]
        
        # 残差连接：将 CMN 的预测与历史修正相融合
        fused_feat = self.layer_norm(img_context + attn_out)
        
        # 拼接原始空间特征，防止特征过度平滑，输出最终预测
        final_rep = torch.cat([center_feat, fused_feat], dim=-1)
        pred_omics = self.fusion_mlp(final_rep)
        
        # --- 阶段 4：CMN 的对齐损失计算 (完全恢复你之前的设定) ---
        align_loss = torch.tensor(0.0, device=spatial_feat.device)
        
        if self.training and gt_omics is not None:
            # 真实组学去查 Memory
            q_omics = self.omics_proj(gt_omics)
            omics_context, omics_attn = self.cmn_memory(q_omics)
            
            # 重构损失保证 Memory 记住了真正的组学信息
            recon_omics = self.omics_decoder(omics_context)
            omics_recon_loss = F.mse_loss(recon_omics, gt_omics)
            
            # 注意力蒸馏：让 H&E 的注意力分布逼近组学的注意力分布
            attention_mse_loss = F.mse_loss(img_attn, omics_attn.detach())
            
            align_loss = attention_mse_loss + omics_recon_loss
            
        return pred_omics, align_loss
