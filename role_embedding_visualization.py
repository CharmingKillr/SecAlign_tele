# role_embedding_visualization.py
# Role Embedding 可视化与分析工具
#
# 功能：
# 1. Role embedding 空间可视化（PCA/t-SNE）
# 2. 角色-旋转轨道可视化
# 3. 不同角色区域的 attention 分布分析
# 4. 训练前后 role embedding 变化对比
# 5. 角色间相似度/正交性分析

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from typing import Dict, List, Optional, Tuple
import os
import json

from role_utils import ROLE_SYSTEM, ROLE_INSTRUCTION, ROLE_INPUT, ROLE_ASSISTANT

ROLE_NAMES = {
    ROLE_SYSTEM: "SYSTEM",
    ROLE_INSTRUCTION: "INSTRUCTION",
    ROLE_INPUT: "INPUT",
    ROLE_ASSISTANT: "ASSISTANT",
}

ROLE_COLORS = {
    ROLE_SYSTEM: "#808080",       # 灰色
    ROLE_INSTRUCTION: "#2E86AB",  # 蓝色（可信）
    ROLE_INPUT: "#E94F37",        # 红色（不可信/潜在危险）
    ROLE_ASSISTANT: "#1E1F26",    # 黑色（输出）
}


class RoleEmbeddingVisualizer:
    """Role Embedding 可视化分析器"""

    def __init__(self, output_dir: str = "./role_analysis"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # 设置绘图风格
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("husl")

    def visualize_role_embeddings_pca(
        self,
        role_embeddings: np.ndarray,  # (num_roles, hidden_size)
        title: str = "Role Embedding PCA Visualization",
        save_name: str = "role_embedding_pca.png",
    ):
        """
        PCA降维可视化 role embeddings

        Args:
            role_embeddings: (num_roles, hidden_size) 各角色的 embedding 向量
        """
        num_roles = role_embeddings.shape[0]

        # PCA降维到2D
        pca = PCA(n_components=2)
        embeddings_2d = pca.fit_transform(role_embeddings)

        # 绘图
        fig, ax = plt.subplots(figsize=(10, 8))

        for role_id in range(num_roles):
            color = ROLE_COLORS.get(role_id, "#999999")
            name = ROLE_NAMES.get(role_id, f"ROLE_{role_id}")

            ax.scatter(
                embeddings_2d[role_id, 0],
                embeddings_2d[role_id, 1],
                c=color,
                s=200,
                label=name,
                edgecolors='black',
                linewidths=2,
                zorder=5,
            )

            # 添加标签
            ax.annotate(
                name,
                (embeddings_2d[role_id, 0], embeddings_2d[role_id, 1]),
                xytext=(10, 10),
                textcoords='offset points',
                fontsize=12,
                fontweight='bold',
            )

        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)", fontsize=12)
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)

        # 显示原点
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"[Saved] {save_path}")
        return embeddings_2d, pca.explained_variance_ratio_

    def visualize_role_embeddings_tsne(
        self,
        role_embeddings: np.ndarray,  # (num_roles, hidden_size)
        title: str = "Role Embedding t-SNE Visualization",
        save_name: str = "role_embedding_tsne.png",
        perplexity: int = 30,
    ):
        """t-SNE 降维可视化"""
        num_roles = role_embeddings.shape[0]

        # t-SNE降维
        tsne = TSNE(n_components=2, perplexity=min(perplexity, num_roles-1), random_state=42)
        embeddings_2d = tsne.fit_transform(role_embeddings)

        # 绘图
        fig, ax = plt.subplots(figsize=(10, 8))

        for role_id in range(num_roles):
            color = ROLE_COLORS.get(role_id, "#999999")
            name = ROLE_NAMES.get(role_id, f"ROLE_{role_id}")

            ax.scatter(
                embeddings_2d[role_id, 0],
                embeddings_2d[role_id, 1],
                c=color,
                s=200,
                label=name,
                edgecolors='black',
                linewidths=2,
            )

        ax.set_xlabel("t-SNE Dim 1", fontsize=12)
        ax.set_ylabel("t-SNE Dim 2", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"[Saved] {save_path}")
        return embeddings_2d

    def visualize_role_orthogonality(
        self,
        orth_matrix: np.ndarray,  # (num_roles, num_roles)
        title: str = "Role Orthogonality Matrix",
        save_name: str = "role_orthogonality.png",
    ):
        """
        可视化角色间正交性矩阵

        值越接近0表示越正交（理想情况）
        值接近1表示相似（不理想）
        """
        num_roles = orth_matrix.shape[0]

        fig, ax = plt.subplots(figsize=(8, 6))

        # 绘制热力图
        sns.heatmap(
            orth_matrix,
            annot=True,
            fmt=".3f",
            cmap="RdYlGn_r",  # 红色=相似（不好），绿色=正交（好）
            vmin=0,
            vmax=1,
            ax=ax,
            square=True,
            cbar_kws={'label': 'Cosine Similarity'},
        )

        # 设置标签
        labels = [ROLE_NAMES.get(i, f"R{i}") for i in range(num_roles)]
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_yticklabels(labels, fontsize=11, rotation=0)
        ax.set_title(title, fontsize=14, fontweight='bold')

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"[Saved] {save_path}")

        # 计算正交性得分（平均非对角元素）
        mask = ~np.eye(num_roles, dtype=bool)
        orth_score = np.mean(np.abs(orth_matrix[mask]))
        print(f"  Orthogonality score (avg |similarity|): {orth_score:.4f}")
        print(f"  (Lower is better, ideal = 0)")

        return orth_score

    def visualize_role_rotary_orbits(
        self,
        role_freq_base: np.ndarray,  # (num_roles, 1)
        inv_freq_decay: np.ndarray,  # (rotary_dim/2,)
        role_phase_offset: np.ndarray,  # (num_roles, 1)
        num_dims_to_show: int = 20,
        title: str = "Role Rotary Frequency Orbits",
        save_name: str = "role_rotary_orbits.png",
    ):
        """
        可视化各角色在不同维度上的频率"轨道"

        展示多尺度频率设计的效果
        """
        num_roles = role_freq_base.shape[0]
        rotary_half_dim = inv_freq_decay.shape[0]

        # 计算每个角色在每个维度的实际频率
        # freq[r, d] = role_freq_base[r] * inv_freq_decay[d] + phase_offset[r]
        freqs = role_freq_base[:, 0:1] * inv_freq_decay[:num_dims_to_show] + role_phase_offset[:, 0:1]

        # 绘图
        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(num_dims_to_show)
        for role_id in range(num_roles):
            color = ROLE_COLORS.get(role_id, "#999999")
            name = ROLE_NAMES.get(role_id, f"ROLE_{role_id}")

            ax.plot(
                x,
                freqs[role_id],
                c=color,
                linewidth=2,
                marker='o',
                markersize=4,
                label=name,
            )

        ax.set_xlabel("Dimension Index (low -> high frequency)", fontsize=12)
        ax.set_ylabel("Frequency (θ = freq * position)", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)

        # 添加说明
        ax.text(
            0.02, 0.98,
            "Low dim: high freq (fast rotation)\nHigh dim: low freq (slow rotation)",
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
        )

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"[Saved] {save_path}")

    def visualize_role_distribution_in_sequence(
        self,
        role_ids: np.ndarray,  # (L,) 单条序列的角色分布
        title: str = "Role Distribution in Sequence",
        save_name: str = "role_distribution.png",
    ):
        """
        可视化一条序列中各角色 token 的分布
        """
        L = len(role_ids)

        fig, ax = plt.subplots(figsize=(14, 3))

        # 用颜色条表示角色
        colors = [ROLE_COLORS.get(r, "#999999") for r in role_ids]

        # 绘制每个位置的色块
        for i, (role_id, color) in enumerate(zip(role_ids, colors)):
            ax.bar(i, 1, color=color, width=1.0, edgecolor='none')

        ax.set_xlim(-0.5, L - 0.5)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Token Position", fontsize=12)
        ax.set_ylabel("Role", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')

        # 添加角色标签
        ax.set_yticks([])

        # 创建图例
        legend_elements = [
            plt.Rectangle((0, 0), 1, 1, facecolor=ROLE_COLORS[ROLE_SYSTEM], label="SYSTEM"),
            plt.Rectangle((0, 0), 1, 1, facecolor=ROLE_COLORS[ROLE_INSTRUCTION], label="INSTRUCTION"),
            plt.Rectangle((0, 0), 1, 1, facecolor=ROLE_COLORS[ROLE_INPUT], label="INPUT"),
            plt.Rectangle((0, 0), 1, 1, facecolor=ROLE_COLORS[ROLE_ASSISTANT], label="ASSISTANT"),
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"[Saved] {save_path}")

        # 统计各角色占比
        role_counts = {}
        for role_id in range(4):
            count = np.sum(role_ids == role_id)
            role_counts[ROLE_NAMES.get(role_id, f"ROLE_{role_id}")] = count

        print(f"  Role counts: {role_counts}")
        return role_counts

    def visualize_attention_by_role(
        self,
        attention_weights: np.ndarray,  # (L, L) 或 (num_heads, L, L)
        role_ids: np.ndarray,  # (L,)
        title: str = "Attention Distribution by Role",
        save_name: str = "attention_by_role.png",
    ):
        """
        分析不同角色区域之间的 attention 分布

        检验 hypothesis: INSTRUCTION 区域是否更多地 attention 到 SYSTEM/INSTRUCTION，
        而 INPUT 区域是否被"隔离"
        """
        if attention_weights.ndim == 3:
            # 多头注意力，取平均
            attention_weights = attention_weights.mean(axis=0)

        L = attention_weights.shape[0]
        num_roles = 4

        # 计算角色-角色之间的平均 attention
        role_to_role_attention = np.zeros((num_roles, num_roles))

        for src_role in range(num_roles):
            src_mask = role_ids == src_role
            if not np.any(src_mask):
                continue

            for tgt_role in range(num_roles):
                tgt_mask = role_ids == tgt_role
                if not np.any(tgt_mask):
                    continue

                # 提取 src_role -> tgt_role 的 attention
                src_indices = np.where(src_mask)[0]
                tgt_indices = np.where(tgt_mask)[0]

                attn_vals = attention_weights[src_indices][:, tgt_indices]
                role_to_role_attention[src_role, tgt_role] = np.mean(attn_vals)

        # 绘图
        fig, ax = plt.subplots(figsize=(8, 6))

        sns.heatmap(
            role_to_role_attention,
            annot=True,
            fmt=".4f",
            cmap="YlOrRd",
            ax=ax,
            square=True,
            cbar_kws={'label': 'Avg Attention Weight'},
        )

        labels = [ROLE_NAMES.get(i, f"R{i}") for i in range(num_roles)]
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_yticklabels(labels, fontsize=11, rotation=0)
        ax.set_xlabel("Target Role", fontsize=12)
        ax.set_ylabel("Source Role", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"[Saved] {save_path}")

        # 分析关键指标
        print("\n  Key Analysis Metrics:")
        print(f"  - INSTRUCTION -> INSTRUCTION: {role_to_role_attention[ROLE_INSTRUCTION, ROLE_INSTRUCTION]:.4f}")
        print(f"  - INSTRUCTION -> INPUT: {role_to_role_attention[ROLE_INSTRUCTION, ROLE_INPUT]:.4f}")
        print(f"  - INPUT -> INSTRUCTION: {role_to_role_attention[ROLE_INPUT, ROLE_INSTRUCTION]:.4f}")
        print(f"  - ASSISTANT -> INSTRUCTION: {role_to_role_attention[ROLE_ASSISTANT, ROLE_INSTRUCTION]:.4f}")
        print(f"  - ASSISTANT -> INPUT: {role_to_role_attention[ROLE_ASSISTANT, ROLE_INPUT]:.4f}")

        # 计算"信任边界"指标
        # 理想情况: INSTRUCTION 和 INPUT 之间的 cross-attention 应该低
        instruction_input_boundary = (
            role_to_role_attention[ROLE_INSTRUCTION, ROLE_INPUT] +
            role_to_role_attention[ROLE_INPUT, ROLE_INSTRUCTION]
        ) / 2
        print(f"\n  Trust Boundary Score (INSTRUCTION-INPUT cross-attention): {instruction_input_boundary:.4f}")
        print(f"  (Lower is better for security)")

        return role_to_role_attention

    def compare_before_after_training(
        self,
        before_stats: Dict,
        after_stats: Dict,
        title_prefix: str = "Role Embedding",
        save_name_prefix: str = "compare",
    ):
        """
        对比训练前后 role embedding 的变化

        Args:
            before_stats: 训练前的统计信息
            after_stats: 训练后的统计信息
        """
        # 1. 对比 role embeddings 本身
        if "role_embeddings_weight" in before_stats and "role_embeddings_weight" in after_stats:
            before_emb = before_stats["role_embeddings_weight"]
            after_emb = after_stats["role_embeddings_weight"]

            # 计算变化
            delta = after_emb - before_emb
            delta_norm = np.linalg.norm(delta, axis=1)

            fig, axes = plt.subplots(1, 2, figsize=(14, 5))

            # 左图：训练前后对比
            ax = axes[0]
            pca = PCA(n_components=2)
            combined = np.vstack([before_emb, after_emb])
            combined_2d = pca.fit_transform(combined)

            before_2d = combined_2d[:before_emb.shape[0]]
            after_2d = combined_2d[before_emb.shape[0]:]

            for role_id in range(before_emb.shape[0]):
                color = ROLE_COLORS.get(role_id, "#999999")
                name = ROLE_NAMES.get(role_id, f"ROLE_{role_id}")

                ax.scatter(before_2d[role_id, 0], before_2d[role_id, 1],
                          c=color, s=150, marker='o', alpha=0.5, label=f"{name} (before)")
                ax.scatter(after_2d[role_id, 0], after_2d[role_id, 1],
                          c=color, s=150, marker='^', alpha=1.0, label=f"{name} (after)")

                # 绘制变化箭头
                ax.annotate('', xy=(after_2d[role_id, 0], after_2d[role_id, 1]),
                           xytext=(before_2d[role_id, 0], before_2d[role_id, 1]),
                           arrowprops=dict(arrowstyle='->', color=color, lw=2))

            ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
            ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
            ax.set_title(f"{title_prefix}: Before vs After Training")
            ax.legend(loc='upper right', fontsize=8)

            # 右图：变化幅度
            ax = axes[1]
            names = [ROLE_NAMES.get(i, f"R{i}") for i in range(len(delta_norm))]
            colors = [ROLE_COLORS.get(i, "#999999") for i in range(len(delta_norm))]
            bars = ax.bar(names, delta_norm, color=colors, edgecolor='black')
            ax.set_ylabel("||Δ embedding||")
            ax.set_title("Embedding Change Magnitude")

            plt.tight_layout()
            save_path = os.path.join(self.output_dir, f"{save_name_prefix}_embedding.png")
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"[Saved] {save_path}")

        # 2. 对比正交性
        if "role_orthogonality" in before_stats and "role_orthogonality" in after_stats:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))

            for i, (stats, label) in enumerate([(before_stats, "Before"), (after_stats, "After")]):
                ax = axes[i]
                sns.heatmap(
                    stats["role_orthogonality"],
                    annot=True,
                    fmt=".3f",
                    cmap="RdYlGn_r",
                    vmin=0,
                    vmax=1,
                    ax=ax,
                    square=True,
                )
                labels = [ROLE_NAMES.get(j, f"R{j}") for j in range(stats["role_orthogonality"].shape[0])]
                ax.set_xticklabels(labels, fontsize=10)
                ax.set_yticklabels(labels, fontsize=10, rotation=0)
                ax.set_title(f"Role Orthogonality - {label}")

            plt.tight_layout()
            save_path = os.path.join(self.output_dir, f"{save_name_prefix}_orthogonality.png")
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"[Saved] {save_path}")

    def generate_full_report(
        self,
        stats: Dict,
        model_name: str = "model",
    ):
        """
        生成完整的可视化报告
        """
        report_dir = os.path.join(self.output_dir, model_name)
        os.makedirs(report_dir, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"Generating Full Report for {model_name}")
        print(f"{'='*60}\n")

        # 1. Role embeddings PCA
        if "role_embeddings_weight" in stats:
            self.visualize_role_embeddings_pca(
                stats["role_embeddings_weight"],
                title=f"{model_name} - Role Embedding PCA",
                save_name=f"{model_name}_role_pca.png",
            )

        # 2. 正交性
        if "role_orthogonality" in stats:
            self.visualize_role_orthogonality(
                stats["role_orthogonality"],
                title=f"{model_name} - Role Orthogonality",
                save_name=f"{model_name}_orthogonality.png",
            )

        # 3. 旋转轨道
        if "refined_rotary" in stats:
            rotary_stats = stats["refined_rotary"]
            self.visualize_role_rotary_orbits(
                rotary_stats["role_freq_base"],
                rotary_stats["inv_freq_decay"],
                rotary_stats["role_phase_offset"],
                title=f"{model_name} - Role Rotary Frequency Orbits",
                save_name=f"{model_name}_rotary_orbits.png",
            )

        # 4. 角色分布（如果有）
        if "last_role_ids" in stats and stats["last_role_ids"] is not None:
            role_ids = stats["last_role_ids"].flatten()
            self.visualize_role_distribution_in_sequence(
                role_ids,
                title=f"{model_name} - Role Distribution Example",
                save_name=f"{model_name}_role_distribution.png",
            )

        # 保存统计信息
        stats_path = os.path.join(report_dir, "stats.json")
        # 转换为可序列化的格式
        serializable_stats = {}
        for k, v in stats.items():
            if isinstance(v, np.ndarray):
                serializable_stats[k] = v.tolist()
            elif isinstance(v, dict):
                serializable_stats[k] = {kk: vv.tolist() if isinstance(vv, np.ndarray) else vv for kk, vv in v.items()}
            else:
                serializable_stats[k] = v

        with open(stats_path, 'w') as f:
            json.dump(serializable_stats, f, indent=2)
        print(f"[Saved] {stats_path}")

        print(f"\nReport complete. Files saved to: {report_dir}")


# ========== 使用示例：从模型提取统计信息并可视化 ==========
def extract_and_visualize_from_model(model_path: str, output_dir: str = "./role_analysis"):
    """
    从训练好的模型中提取 role embedding 统计信息并可视化

    Args:
        model_path: 模型路径
        output_dir: 输出目录
    """
    from role_modeling import LlamaForCausalLMWithRole

    # 加载模型
    model = LlamaForCausalLMWithRole.from_pretrained(model_path)

    # 提取统计信息
    stats = {}

    # Role embeddings
    if hasattr(model, 'role_embeddings'):
        stats["role_embeddings_weight"] = model.role_embeddings.weight.detach().cpu().numpy()

    # Refined rotary 参数（如果存在）
    if hasattr(model, 'refined_rotary') and model.refined_rotary is not None:
        stats["refined_rotary"] = model.refined_rotary.get_role_embedding_stats()
        stats["role_orthogonality"] = model.refined_rotary.compute_role_orthogonality().cpu().numpy()

    # 可视化
    viz = RoleEmbeddingVisualizer(output_dir)
    viz.generate_full_report(stats, model_name=os.path.basename(model_path))

    return stats


def demo_visualization():
    """演示可视化功能（使用模拟数据）"""
    import os
    output_dir = "/workspace/SecAlign/role_analysis_demo"
    os.makedirs(output_dir, exist_ok=True)

    viz = RoleEmbeddingVisualizer(output_dir)

    # 模拟 role embeddings（4个角色，4096维）
    np.random.seed(42)
    role_embeddings = np.random.randn(4, 4096) * 0.02
    # 让它们有一定区分度
    role_embeddings[0] = np.zeros(4096)  # SYSTEM 从零开始
    role_embeddings[1] = np.random.randn(4096) * 0.03 + 0.1  # INSTRUCTION 偏正
    role_embeddings[2] = np.random.randn(4096) * 0.03 - 0.1  # INPUT 偏负
    role_embeddings[3] = np.random.randn(4096) * 0.02  # ASSISTANT 中等

    # 1. PCA可视化
    viz.visualize_role_embeddings_pca(role_embeddings)

    # 2. 正交性可视化
    orth_matrix = np.array([
        [1.0, 0.15, 0.20, 0.10],
        [0.15, 1.0, 0.30, 0.25],
        [0.20, 0.30, 1.0, 0.35],
        [0.10, 0.25, 0.35, 1.0],
    ])
    viz.visualize_role_orthogonality(orth_matrix)

    # 3. 旋转轨道可视化
    role_freq_base = np.array([[0.5], [1.0], [1.5], [2.0]])
    inv_freq_decay = 1.0 / (10000.0 ** (np.arange(100) / 100))
    role_phase_offset = np.array([[0], [np.pi/2], [np.pi], [3*np.pi/2]])
    viz.visualize_role_rotary_orbits(role_freq_base, inv_freq_decay, role_phase_offset)

    # 4. 角色分布可视化
    L = 128
    role_ids = np.zeros(L, dtype=int)
    role_ids[0:32] = ROLE_SYSTEM
    role_ids[32:64] = ROLE_INSTRUCTION
    role_ids[64:96] = ROLE_INPUT
    role_ids[96:128] = ROLE_ASSISTANT
    viz.visualize_role_distribution_in_sequence(role_ids)

    # 5. Attention-by-role可视化
    attention = np.random.rand(L, L) * 0.1
    # 模拟：ASSISTANT 更多地关注 INSTRUCTION
    attention[96:128, 32:64] += 0.3
    # 模拟：INSTRUCTION 较少关注 INPUT
    attention[32:64, 64:96] = 0.05
    viz.visualize_attention_by_role(attention, role_ids)

    print(f"\nDemo complete. Check {output_dir} for outputs.")


if __name__ == "__main__":
    demo_visualization()