# Lesson 1: Why Embedding Geometry Matters
# Topic: Silhouette Loss: Differentiable Global Structure Learning for Deep Representations
# Level: Basics
# What you'll learn:
#   - What embeddings are and why they matter in deep learning
#   - The difference between prediction accuracy and embedding quality
#   - How to visualize embedding spaces
#   - Why cross-entropy doesn't enforce geometric structure
# Run: python basics/01_hello_world.py
# Time: ~15 min

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List


def create_toy_embeddings(n_samples: int = 100, n_classes: int = 3, 
                          embedding_dim: int = 2, quality: str = "good") -> Tuple[np.ndarray, np.ndarray]:
    """
    Create synthetic embeddings to demonstrate good vs bad geometry.
    
    Args:
        n_samples: Total number of samples
        n_classes: Number of classes
        embedding_dim: Dimensionality of embeddings (2 for easy visualization)
        quality: "good" for clustered embeddings, "bad" for scattered
        
    Returns:
        embeddings: (n_samples, embedding_dim) array
        labels: (n_samples,) array of class labels
    """
    samples_per_class = n_samples // n_classes
    embeddings = []
    labels = []
    
    for class_id in range(n_classes):
        if quality == "good":
            # Good embeddings: tight clusters, well-separated
            # Each class has its own center in embedding space
            center = np.array([class_id * 3.0, class_id * 2.0])
            # Small variance = tight cluster
            class_embeddings = np.random.randn(samples_per_class, embedding_dim) * 0.3 + center
        else:
            # Bad embeddings: scattered, overlapping
            # All classes share similar centers
            center = np.array([0.0, 0.0])
            # Large variance = scattered points
            class_embeddings = np.random.randn(samples_per_class, embedding_dim) * 2.0 + center
        
        embeddings.append(class_embeddings)
        labels.extend([class_id] * samples_per_class)
    
    return np.vstack(embeddings), np.array(labels)


def compute_intra_class_distance(embeddings: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute average distance between samples of the SAME class.
    Lower is better (tight clusters).
    
    This measures compactness: how close together are samples from the same class?
    """
    total_distance = 0.0
    total_pairs = 0
    
    unique_labels = np.unique(labels)
    for label in unique_labels:
        # Get all embeddings for this class
        class_mask = labels == label
        class_embeddings = embeddings[class_mask]
        
        # Compute pairwise distances within this class
        n = len(class_embeddings)
        for i in range(n):
            for j in range(i + 1, n):
                distance = np.linalg.norm(class_embeddings[i] - class_embeddings[j])
                total_distance += distance
                total_pairs += 1
    
    return total_distance / total_pairs if total_pairs > 0 else 0.0


def compute_inter_class_distance(embeddings: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute average distance between samples of DIFFERENT classes.
    Higher is better (well-separated classes).
    
    This measures separation: how far apart are samples from different classes?
    """
    total_distance = 0.0
    total_pairs = 0
    
    n = len(embeddings)
    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] != labels[j]:
                distance = np.linalg.norm(embeddings[i] - embeddings[j])
                total_distance += distance
                total_pairs += 1
    
    return total_distance / total_pairs if total_pairs > 0 else 0.0


def visualize_embeddings(embeddings: np.ndarray, labels: np.ndarray, title: str):
    """
    Visualize 2D embeddings colored by class.
    
    This is the key insight: we want to SEE the geometry of our embedding space.
    Good embeddings form tight, separated clusters.
    """
    plt.figure(figsize=(8, 6))
    
    unique_labels = np.unique(labels)
    colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))
    
    for label, color in zip(unique_labels, colors):
        mask = labels == label
        plt.scatter(embeddings[mask, 0], embeddings[mask, 1], 
                   c=[color], label=f'Class {label}', alpha=0.6, s=50)
    
    plt.xlabel('Embedding Dimension 1')
    plt.ylabel('Embedding Dimension 2')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()


def main():
    """
    Demonstrate the difference between good and bad embedding geometry.
    
    KEY INSIGHT: Two models can have the same classification accuracy but
    very different embedding quality. Cross-entropy only cares about the
    final prediction, not how the embeddings are organized.
    """
    print("=" * 60)
    print("LESSON 1: Why Embedding Geometry Matters")
    print("=" * 60)
    
    # Create two sets of embeddings: good and bad
    good_embeddings, good_labels = create_toy_embeddings(quality="good")
    bad_embeddings, bad_labels = create_toy_embeddings(quality="bad")
    
    # Measure their geometric properties
    print("\n📊 GOOD EMBEDDINGS (what we want):")
    good_intra = compute_intra_class_distance(good_embeddings, good_labels)
    good_inter = compute_inter_class_distance(good_embeddings, good_labels)
    print(f"   Intra-class distance (compactness): {good_intra:.3f} ← Lower is better")
    print(f"   Inter-class distance (separation): {good_inter:.3f} ← Higher is better")
    print(f"   Separation/Compactness ratio: {good_inter/good_intra:.3f} ← Higher is better")
    
    print("\n📊 BAD EMBEDDINGS (what cross-entropy often gives us):")
    bad_intra = compute_intra_class_distance(bad_embeddings, bad_labels)
    bad_inter = compute_inter_class_distance(bad_embeddings, bad_labels)
    print(f"   Intra-class distance (compactness): {bad_intra:.3f}")
    print(f"   Inter-class distance (separation): {bad_inter:.3f}")
    print(f"   Separation/Compactness ratio: {bad_inter/bad_intra:.3f}")
    
    print("\n💡 THE PROBLEM:")
    print("   Cross-entropy loss only cares about classification accuracy.")
    print("   It doesn't enforce that same-class samples cluster together")
    print("   or that different-class samples separate.")
    print("\n   This matters for:")
    print("   • Few-shot learning (need good clusters with few examples)")
    print("   • Transfer learning (embeddings reused for new tasks)")
    print("   • Interpretability (want to understand what the model learned)")
    
    # Visualize both
    visualize_embeddings(good_embeddings, good_labels, 
                        "Good Embeddings: Tight Clusters, Well Separated")
    visualize_embeddings(bad_embeddings, bad_labels, 
                        "Bad Embeddings: Scattered, Overlapping")
    
    plt.show()
    
    print("\n✅ Key Takeaway:")
    print("   We need a loss function that explicitly optimizes for")
    print("   geometric structure: compact clusters + good separation.")
    print("   That's what Silhouette Loss does!")


if __name__ == "__main__":
    main()

# ─── CHALLENGE ──────────────────────────────────────
# Try: Modify create_toy_embeddings() to create 5 classes instead of 3.
#      What happens to the inter-class distance? Why?
# Hint: More classes in the same space = less room for separation
# Next: basics/02_core_concepts.py (learn the Silhouette coefficient)
# ─────────────────────────────────────────────────────