# Lesson 2: The Silhouette Coefficient
# Topic: Silhouette Loss: Differentiable Global Structure Learning for Deep Representations
# Level: Basics
# What you'll learn:
#   - What the Silhouette coefficient is and how it measures cluster quality
#   - How to compute Silhouette scores for individual samples
#   - The mathematical formula: (b - a) / max(a, b)
#   - Why Silhouette scores range from -1 to +1
# Run: python basics/02_core_concepts.py
# Time: ~20 min

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple


def compute_sample_silhouette(embedding: np.ndarray, 
                              all_embeddings: np.ndarray, 
                              labels: np.ndarray, 
                              sample_label: int) -> Tuple[float, float, float]:
    """
    Compute the Silhouette coefficient for a single sample.
    
    The Silhouette coefficient measures how well a sample fits in its cluster:
    - Compare distance to own cluster (a) vs nearest other cluster (b)
    - Formula: s = (b - a) / max(a, b)
    - Range: [-1, +1]
      +1 = perfectly clustered (far from other clusters)
       0 = on the boundary between clusters
      -1 = probably in the wrong cluster
    
    Args:
        embedding: The sample's embedding vector
        all_embeddings: All embeddings in the dataset
        labels: Class labels for all embeddings
        sample_label: The class label of this sample
        
    Returns:
        silhouette_score, a (intra-cluster distance), b (nearest-cluster distance)
    """
    # Step 1: Compute 'a' - average distance to samples in the SAME cluster
    same_cluster_mask = labels == sample_label
    same_cluster_embeddings = all_embeddings[same_cluster_mask]
    
    # Distance to all samples in same cluster (excluding self)
    distances_to_same = np.linalg.norm(same_cluster_embeddings - embedding, axis=1)
    # Exclude distance to self (which is 0)
    distances_to_same = distances_to_same[distances_to_same > 0]
    
    if len(distances_to_same) == 0:
        # Only one sample in this cluster - silhouette is undefined, return 0
        return 0.0, 0.0, 0.0
    
    a = np.mean(distances_to_same)
    
    # Step 2: Compute 'b' - average distance to samples in the NEAREST other cluster
    unique_labels = np.unique(labels)
    other_labels = unique_labels[unique_labels != sample_label]
    
    if len(other_labels) == 0:
        # Only one cluster exists - silhouette is undefined, return 0
        return 0.0, a, 0.0
    
    min_avg_distance = float('inf')
    for other_label in other_labels:
        other_cluster_mask = labels == other_label
        other_cluster_embeddings = all_embeddings[other_cluster_mask]
        
        # Average distance to this other cluster
        distances_to_other = np.linalg.norm(other_cluster_embeddings - embedding, axis=1)
        avg_distance = np.mean(distances_to_other)
        
        if avg_distance < min_avg_distance:
            min_avg_distance = avg_distance
    
    b = min_avg_distance
    
    # Step 3: Compute Silhouette coefficient
    # s = (b - a) / max(a, b)
    # If b >> a: s approaches +1 (good: far from other clusters)
    # If a >> b: s approaches -1 (bad: closer to other clusters)
    # If a ≈ b: s approaches 0 (on the boundary)
    silhouette = (b - a) / max(a, b)
    
    return silhouette, a, b


def compute_dataset_silhouette(embeddings: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute the average Silhouette coefficient for the entire dataset.
    
    This is the metric we want to maximize during training.
    Higher average Silhouette = better cluster quality.
    """
    silhouette_scores = []
    
    for i in range(len(embeddings)):
        score, _, _ = compute_sample_silhouette(
            embeddings[i], embeddings, labels, labels[i]
        )
        silhouette_scores.append(score)
    
    return np.mean(silhouette_scores)


def visualize_silhouette_scores(embeddings: np.ndarray, labels: np.ndarray):
    """
    Visualize embeddings colored by their Silhouette scores.
    
    This helps us see which samples are well-clustered (green)
    vs poorly-clustered (red).
    """
    silhouette_scores = []
    
    for i in range(len(embeddings)):
        score, _, _ = compute_sample_silhouette(
            embeddings[i], embeddings, labels, labels[i]
        )
        silhouette_scores.append(score)
    
    silhouette_scores = np.array(silhouette_scores)
    
    plt.figure(figsize=(10, 4))
    
    # Plot 1: Embeddings colored by Silhouette score
    plt.subplot(1, 2, 1)
    scatter = plt.scatter(embeddings[:, 0], embeddings[:, 1], 
                         c=silhouette_scores, cmap='RdYlGn', 
                         vmin=-1, vmax=1, s=50, alpha=0.7)
    plt.colorbar(scatter, label='Silhouette Score')
    plt.xlabel('Embedding Dimension 1')
    plt.ylabel('Embedding Dimension 2')
    plt.title('Embeddings Colored by Silhouette Score')
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Histogram of Silhouette scores
    plt.subplot(1, 2, 2)
    plt.hist(silhouette_scores, bins=20, edgecolor='black', alpha=0.7)
    plt.xlabel('Silhouette Score')
    plt.ylabel('Count')
    plt.title(f'Distribution (Mean: {np.mean(silhouette_scores):.3f})')
    plt.axvline(np.mean(silhouette_scores), color='red', 
                linestyle='--', label='Mean')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()


def demonstrate_silhouette_intuition():
    """
    Create three scenarios to build intuition for Silhouette scores.
    """
    print("=" * 60)
    print("LESSON 2: Understanding the Silhouette Coefficient")
    print("=" * 60)
    
    # Scenario 1: Perfect clustering
    print("\n📊 SCENARIO 1: Perfect Clustering")
    perfect_embeddings = np.array([
        [0, 0], [0.1, 0.1], [0, 0.2],      # Class 0: tight cluster at origin
        [5, 5], [5.1, 5.1], [5, 5.2],      # Class 1: tight cluster far away
    ])
    perfect_labels = np.array([0, 0, 0, 1, 1, 1])
    
    score = compute_dataset_silhouette(perfect_embeddings, perfect_labels)
    print(f"   Average Silhouette: {score:.3f}")
    print("   → Close to +1: excellent clustering!")
    
    # Scenario 2: Overlapping clusters
    print("\n📊 SCENARIO 2: Overlapping Clusters")
    overlap_embeddings = np.array([
        [0, 0], [0.5, 0.5], [1, 1],        # Class 0
        [1, 1], [1.5, 1.5], [2, 2],        # Class 1: overlaps with Class 0
    ])
    overlap_labels = np.array([0, 0, 0, 1, 1, 1])
    
    score = compute_dataset_silhouette(overlap_embeddings, overlap_labels)
    print(f"   Average Silhouette: {score:.3f}")
    print("   → Close to 0: clusters overlap, boundary is unclear")
    
    # Scenario 3: Misclassified sample
    print("\n📊 SCENARIO 3: Misclassified Sample")
    mixed_embeddings = np.array([
        [0, 0], [0.1, 0.1],                # Class 0
        [5, 5],                             # Class 0 but far from cluster (outlier)
        [5.1, 5.1], [5, 5.2],              # Class 1: near the outlier
    ])
    mixed_labels = np.array([0, 0, 0, 1, 1])
    
    # Check the outlier's Silhouette score
    outlier_score, a, b = compute_sample_silhouette(
        mixed_embeddings[2], mixed_embeddings, mixed_labels, 0
    )
    print(f"   Outlier sample Silhouette: {outlier_score:.3f}")
    print(f"   Distance to own cluster (a): {a:.3f}")
    print(f"   Distance to nearest other cluster (b): {b:.3f}")
    print("   → Negative score: closer to wrong cluster!")
    
    print("\n💡 KEY INSIGHTS:")
    print("   • Silhouette = (b - a) / max(a, b)")
    print("   • 'a' = avg distance to same cluster (want this small)")
    print("   • 'b' = avg distance to nearest other cluster (want this large)")
    print("   • Score close to +1 = well-clustered")
    print("   • Score close to 0 = on cluster boundary")
    print("   • Score close to -1 = probably wrong cluster")


def main():
    demonstrate_silhouette_intuition()
    
    # Create and visualize a realistic example
    print("\n" + "=" * 60)
    print("Visualizing Silhouette Scores on Synthetic Data")
    print("=" * 60)
    
    # Generate 3 clusters with varying quality
    np.random.seed(42)
    cluster1 = np.random.randn(30, 2) * 0.3 + np.array([0, 0])
    cluster2 = np.random.randn(30, 2) * 0.5 + np.array([3, 3])
    cluster3 = np.random.randn(30, 2) * 0.4 + np.array([0, 3])
    
    embeddings = np.vstack([cluster1, cluster2, cluster3])
    labels = np.array([0]*30 + [1]*30 + [2]*30)
    
    avg_silhouette = compute_dataset_silhouette(embeddings, labels)
    print(f"\nAverage Silhouette Score: {avg_silhouette:.3f}")
    
    visualize_silhouette_scores(embeddings, labels)
    plt.show()
    
    print("\n✅ Key Takeaway:")
    print("   The Silhouette coefficient gives us a single number that")
    print("   measures cluster quality. Next, we'll make it differentiable")
    print("   so we can use it as a loss function!")


if __name__ == "__main__":
    main()

# ─── CHALLENGE ──────────────────────────────────────
# Try: Create a dataset where one cluster has high Silhouette scores
#      and another has low scores. What does this tell you?
# Hint: Make one cluster tight and far from others, another overlapping
# Next: basics/03_first_real_program.py (make it differentiable!)
# ─────────────────────────────────────────────────────