# role_rotary_refined.py
# 精化的 Role-aware Rotary Embedding 实现
#
# 理论动机：
# 1. 参考 RoPE (Rotary Position Embedding) 的成功经验
# 2. Role embedding 产生"角色频率"而非简单相位，使不同角色在 embedding space 中占据不同"轨道"
# 3. Role-specific 旋转矩阵，而非全局统一旋转
#
# 核心改进：
# - 多尺度频率设计（类似 RoPE 的频率衰减）
# - 角色间正交性约束
# - 可学习的角色频率基

import torch
import torch.nn as nn
import math
from typing import Optional

from role_utils import ROLE_SYSTEM, ROLE_INSTRUCTION, ROLE_INPUT, ROLE_ASSISTANT


class RefinedRoleRotaryEmbedding(nn.Module):
    """
    精化的 Role-aware Rotary Embedding

    核心设计:
    1. 每个角色有独立的"频率基"，而非共享
    2. 频率按维度衰减（类似 RoPE），低维高频，高维低频
    3. 角色间正交性：不同角色的旋转轨迹尽量不重叠

    数学形式：
    对于角色 r，维度 d：
        freq_r[d] = base_freq_r * decay_factor[d]
        theta_r = freq_r * position_weight

    输出：
        x_rot = rotate(x, theta_r)
    """

    def __init__(
        self,
        hidden_size: int,
        num_roles: int = 4,
        rotary_dim: Optional[int] = None,
        base_freq_init: float = 1.0,
        freq_decay_base: float = 10000.0,  # 类似 RoPE 的衰减基
        role_scale: float = 1.0,
        learnable_freq: bool = True,
        orthogonal_constraint: bool = True,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_roles = num_roles
        self.rotary_dim = rotary_dim if rotary_dim is not None else hidden_size
        self.rotary_dim = max(0, self.rotary_dim - (self.rotary_dim % 2))  # 奇数时减1

        self.role_scale = role_scale
        self.learnable_freq = learnable_freq
        self.orthogonal_constraint = orthogonal_constraint

        # ========== 核心改进1: 多尺度频率设计 ==========
        # 每个维度有不同的衰减因子，低维高频，高维低频
        # freq_decay[d] = 1 / (freq_decay_base ^ (2d / rotary_dim))
        inv_freq_decay = 1.0 / (freq_decay_base ** (torch.arange(0, self.rotary_dim, 2).float() / self.rotary_dim))
        self.register_buffer("inv_freq_decay", inv_freq_decay)  # (rotary_dim/2,)

        # ========== 核心改进2: 角色-独立的频率基 ==========
        # 每个角色有自己的频率缩放因子，可学习或固定
        if learnable_freq:
            # 初始化为相近但有区分的值
            role_freq_base = torch.ones(num_roles, 1) * base_freq_init
            # 添加小的偏移使角色有区分度
            for r in range(num_roles):
                role_freq_base[r] = base_freq_init * (1.0 + 0.1 * r)
            self.role_freq_base = nn.Parameter(role_freq_base)  # (num_roles, 1)
        else:
            role_freq_base = torch.ones(num_roles, 1) * base_freq_init
            self.register_buffer("role_freq_base", role_freq_base)

        # ========== 核心改进3: 角色相位偏移（正交性） ==========
        # 每个角色有初始相位偏移，使旋转轨迹不重叠
        # ROLE_SYSTEM = 0°, ROLE_INSTRUCTION = 90°, ROLE_INPUT = 180°, ROLE_ASSISTANT = 270°
        # 这样四个角色的旋转方向尽量正交
        phase_offset = torch.tensor([0.0, math.pi/2, math.pi, 3*math.pi/2])[:num_roles]
        if learnable_freq:
            self.role_phase_offset = nn.Parameter(phase_offset.unsqueeze(1))  # (num_roles, 1)
        else:
            self.register_buffer("role_phase_offset", phase_offset.unsqueeze(1))

        # ========== 额外: 角色特定的增益因子 ==========
        # 让 ASSISTANT role 有更大的增益（因为模型需要更关注响应生成）
        role_gain = torch.tensor([0.5, 0.8, 0.6, 1.0])[:num_roles]  # SYSTEM最小，ASSISTANT最大
        self.role_gain = nn.Parameter(role_gain.unsqueeze(1) * role_scale)  # (num_roles, 1)

        # 统计信息（用于分析和可视化）
        self._cached_freqs = None
        self._last_role_ids = None

    def _compute_role_freqs(self, role_ids: torch.LongTensor) -> torch.Tensor:
        """
        计算每个位置的角色频率

        Args:
            role_ids: (B, L) 角色ID序列

        Returns:
            freqs: (B, L, rotary_dim/2) 每个位置的频率
        """
        B, L = role_ids.shape

        # role_freq_base[role_ids]: (B, L, 1)
        role_freq = self.role_freq_base[role_ids]  # (B, L, 1)

        # inv_freq_decay: (rotary_dim/2,)
        # freqs = role_freq * inv_freq_decay: (B, L, rotary_dim/2)
        freqs = role_freq * self.inv_freq_decay.unsqueeze(0).unsqueeze(0)  # broadcast

        # 加上相位偏移
        phase_offset = self.role_phase_offset[role_ids]  # (B, L, 1)
        freqs = freqs + phase_offset

        # 缓存用于分析
        self._cached_freqs = freqs.detach()
        self._last_role_ids = role_ids.detach()

        return freqs

    def forward(
        self,
        x: torch.Tensor,
        role_ids: torch.LongTensor,
    ) -> torch.Tensor:
        """
        对输入 x 应用角色条件化的旋转

        Args:
            x: (B, L, H) 输入 embedding
            role_ids: (B, L) 角色ID序列

        Returns:
            x_rot: (B, L, H) 旋转后的 embedding
        """
        if self.rotary_dim <= 0:
            return x

        B, L, H = x.shape
        device = x.device
        dtype = x.dtype

        # 只对前 rotary_dim 维做旋转
        x_rot = x[..., :self.rotary_dim]
        x_pass = x[..., self.rotary_dim:]  # 后面的维度不变

        # 计算角色频率
        freqs = self._compute_role_freqs(role_ids)  # (B, L, rotary_dim/2)

        # 计算旋转角度 theta
        # theta = freqs * role_gain[role_ids]
        role_gain = self.role_gain[role_ids]  # (B, L, 1)
        theta = freqs * role_gain  # (B, L, rotary_dim/2)
        theta = theta.to(dtype=dtype)

        # 构造 cos/sin
        cos_theta = torch.cos(theta)  # (B, L, rotary_dim/2)
        sin_theta = torch.sin(theta)  # (B, L, rotary_dim/2)

        # 分离偶数/奇数维度进行旋转
        # x_rot 的形状是 (B, L, rotary_dim)
        # 我们按 (d, d+1) 配对，所以 x_even = x[..., 0::2], x_odd = x[..., 1::2]
        x_even = x_rot[..., 0::2]  # (B, L, rotary_dim/2)
        x_odd = x_rot[..., 1::2]   # (B, L, rotary_dim/2)

        # 旋转公式:
        # x_rot_even = x_even * cos - x_odd * sin
        # x_rot_odd  = x_even * sin + x_odd * cos
        x_rot_even = x_even * cos_theta - x_odd * sin_theta
        x_rot_odd = x_even * sin_theta + x_odd * cos_theta

        # 合并回去
        x_out = torch.empty_like(x_rot)
        x_out[..., 0::2] = x_rot_even
        x_out[..., 1::2] = x_rot_odd

        # 如果有未旋转的维度，拼接回去
        if x_pass.shape[-1] > 0:
            x_out = torch.cat([x_out, x_pass], dim=-1)

        return x_out

    def get_role_embedding_stats(self) -> dict:
        """
        获取角色嵌入的统计信息，用于可视化分析

        Returns:
            stats: dict 包含各角色的频率、相位、增益等信息
        """
        stats = {
            "role_freq_base": self.role_freq_base.detach().cpu().numpy(),
            "role_phase_offset": self.role_phase_offset.detach().cpu().numpy(),
            "role_gain": self.role_gain.detach().cpu().numpy(),
            "inv_freq_decay": self.inv_freq_decay.detach().cpu().numpy(),
        }

        if self._cached_freqs is not None:
            stats["cached_freqs"] = self._cached_freqs.cpu().numpy()
            stats["last_role_ids"] = self._last_role_ids.cpu().numpy()

        return stats

    def compute_role_orthogonality(self) -> torch.Tensor:
        """
        计算角色间的正交性分数

        Returns:
            orth_matrix: (num_roles, num_roles) 正交性矩阵，值越接近0表示越正交
        """
        # 用频率向量作为角色的"轨道"表示
        # freq_vector_r = role_freq_base[r] * inv_freq_decay + phase_offset[r]
        role_freq_vectors = self.role_freq_base * self.inv_freq_decay.unsqueeze(0)  # (num_roles, rotary_dim/2)
        role_freq_vectors = role_freq_vectors + self.role_phase_offset

        # 计算内积矩阵
        # 正交性 = 内积 / (norm1 * norm2)
        norms = torch.norm(role_freq_vectors, dim=-1, keepdim=True)  # (num_roles, 1)
        normalized = role_freq_vectors / (norms + 1e-8)

        orth_matrix = torch.mm(normalized, normalized.t())  # (num_roles, num_roles)

        return orth_matrix.detach()


class RoleEmbeddingWithRefinedRotary(nn.Module):
    """
    完整的 Role Embedding 模块，集成精化的旋转编码

    支持多种编码类型:
    - additive: 纯加法
    - sinusoidal_rotary: 原始简单相位调制
    - refined_rotary: 精化的多尺度频率旋转（推荐）
    """

    def __init__(
        self,
        hidden_size: int,
        num_roles: int = 4,
        role_embedding_scale: float = 1.0,
        role_encoding_type: str = "additive",
        rotary_dim: Optional[int] = None,
        rotary_scale: float = 1.0,
        rotary_learnable: bool = True,
        rotary_orthogonal: bool = True,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_roles = num_roles
        self.role_embedding_scale = role_embedding_scale
        self.role_encoding_type = role_encoding_type

        # 基础加法角色嵌入
        self.role_embeddings = nn.Embedding(num_roles, hidden_size)
        # 初始化策略：不破坏原模型分布，但有区分度
        nn.init.normal_(self.role_embeddings.weight, mean=0.0, std=0.02)

        # 精化旋转模块（如果启用）
        if role_encoding_type == "refined_rotary":
            self.refined_rotary = RefinedRoleRotaryEmbedding(
                hidden_size=hidden_size,
                num_roles=num_roles,
                rotary_dim=rotary_dim,
                base_freq_init=rotary_scale,
                role_scale=rotary_scale,
                learnable_freq=rotary_learnable,
                orthogonal_constraint=rotary_orthogonal,
            )
        else:
            self.refined_rotary = None

        # 原始简单旋转的参数（兼容旧代码）
        if role_encoding_type == "sinusoidal_rotary":
            self.role_rotary_scale = rotary_scale
            self.role_rotary_dim = rotary_dim
        else:
            self.role_rotary_scale = 1.0
            self.role_rotary_dim = None

    def forward(
        self,
        token_embeds: torch.Tensor,
        role_ids: torch.LongTensor,
    ) -> torch.Tensor:
        """
        将角色嵌入注入到 token embeddings

        Args:
            token_embeds: (B, L, H) 原始 token embeddings
            role_ids: (B, L) 角色ID序列

        Returns:
            inputs_embeds: (B, L, H) 增强后的 embeddings
        """
        # 1. 加法角色嵌入
        role_embeds = self.role_embeddings(role_ids)  # (B, L, H)
        inputs_embeds = token_embeds + self.role_embedding_scale * role_embeds

        # 2. 根据编码类型应用旋转
        if self.role_encoding_type == "refined_rotary":
            inputs_embeds = self.refined_rotary(inputs_embeds, role_ids)

        elif self.role_encoding_type == "sinusoidal_rotary":
            # 兼容旧代码的简单旋转
            inputs_embeds = self._apply_simple_rotary(inputs_embeds, role_embeds)

        return inputs_embeds

    def _apply_simple_rotary(self, x: torch.Tensor, role_embeds: torch.Tensor) -> torch.Tensor:
        """兼容旧代码的简单相位调制"""
        rotary_dim = self.role_rotary_dim if self.role_rotary_dim is not None else x.shape[-1]
        rotary_dim = max(0, rotary_dim - (rotary_dim % 2))

        if rotary_dim <= 0:
            return x

        x_rot = x[..., :rotary_dim]
        x_pass = x[..., rotary_dim:]

        x_even = x_rot[..., 0::2]
        x_odd = x_rot[..., 1::2]

        role_phase = role_embeds[..., :rotary_dim][..., 0::2]
        theta = torch.tanh(role_phase) * float(self.role_rotary_scale)
        theta = theta.to(dtype=x.dtype)

        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)

        x_rot_even = x_even * cos_t - x_odd * sin_t
        x_rot_odd = x_even * sin_t + x_odd * cos_t

        x_out = torch.empty_like(x_rot)
        x_out[..., 0::2] = x_rot_even
        x_out[..., 1::2] = x_rot_odd

        if x_pass.shape[-1] > 0:
            x_out = torch.cat([x_out, x_pass], dim=-1)

        return x_out

    def get_analysis_stats(self) -> dict:
        """获取用于分析和可视化的统计信息"""
        stats = {
            "role_encoding_type": self.role_encoding_type,
            "num_roles": self.num_roles,
            "role_embedding_scale": self.role_embedding_scale,
            "role_embeddings_weight": self.role_embeddings.weight.detach().cpu().numpy(),
        }

        if self.role_encoding_type == "refined_rotary" and self.refined_rotary is not None:
            stats["refined_rotary"] = self.refined_rotary.get_role_embedding_stats()
            stats["role_orthogonality"] = self.refined_rotary.compute_role_orthogonality().cpu().numpy()

        return stats


# ========== 使用示例 ==========
def demo_refined_rotary():
    """演示精化旋转的效果"""
    B, L, H = 2, 128, 4096
    num_roles = 4

    # 创建模块
    role_module = RoleEmbeddingWithRefinedRotary(
        hidden_size=H,
        num_roles=num_roles,
        role_encoding_type="refined_rotary",
        rotary_dim=H // 2,  # 只旋转一半维度
        rotary_scale=1.0,
        rotary_learnable=True,
    )

    # 模拟输入
    token_embeds = torch.randn(B, L, H)

    # 构造角色序列：前32是SYSTEM，32-64是INSTRUCTION，64-96是INPUT，96-128是ASSISTANT
    role_ids = torch.zeros(B, L, dtype=torch.long)
    role_ids[:, 0:32] = ROLE_SYSTEM
    role_ids[:, 32:64] = ROLE_INSTRUCTION
    role_ids[:, 64:96] = ROLE_INPUT
    role_ids[:, 96:128] = ROLE_ASSISTANT

    # 应用角色嵌入
    output = role_module(token_embeds, role_ids)

    # 获取分析统计
    stats = role_module.get_analysis_stats()

    print("Role Embedding Stats:")
    print(f"  Role freq base: {stats['refined_rotary']['role_freq_base']}")
    print(f"  Role phase offset: {stats['refined_rotary']['role_phase_offset']}")
    print(f"  Role gain: {stats['refined_rotary']['role_gain']}")
    print(f"  Role orthogonality matrix:")
    print(stats['role_orthogonality'])

    return output, stats


if __name__ == "__main__":
    demo_refined_rotary()