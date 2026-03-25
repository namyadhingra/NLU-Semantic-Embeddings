"""
6_visualize.py
--------------
TASK-4: Visualization

Projects word embeddings into 2D space using PCA and t-SNE, then visualizes
clusters of semantically related words. We compare CBOW vs Skip-gram side by
side to interpret how each model organizes the embedding space.

We select words from four thematic clusters:
  - Academic roles    : student, faculty, professor, researcher, supervisor
  - Program levels    : btech, mtech, phd, undergraduate, postgraduate
  - Academic process  : exam, grade, thesis, dissertation, seminar
  - Research activity : research, project, publication, funding, laboratory

For each dimensionality reduction method (PCA, t-SNE), we plot one figure
with two subplots — left: best CBOW model, right: best Skip-gram model.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from gensim.models import Word2Vec
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# ── Word clusters to visualize ────────────────────────────────────────────────

# These groups let us see whether semantically related words end up
# close together in the embedding space — a key test of model quality.
CLUSTERS = {
    "Academic Roles"   : ["student", "faculty", "professor", "researcher", "supervisor"],
    "Program Levels"   : ["btech", "mtech", "phd", "undergraduate", "postgraduate"],
    "Academic Process" : ["exam", "grade", "thesis", "dissertation", "seminar"],
    "Research Activity": ["research", "project", "publication", "funding", "laboratory"],
}

# One distinct color per cluster for the scatter plot
CLUSTER_COLORS = {
    "Academic Roles"   : "#e41a1c",  # red
    "Program Levels"   : "#377eb8",  # blue
    "Academic Process" : "#4daf4a",  # green
    "Research Activity": "#ff7f00",  # orange
}

# ── Helper: get vectors for words that exist in the model vocabulary ──────────

def get_vectors(wv, clusters):
    """
    For each word in our clusters, fetch its embedding vector if it exists
    in the model vocabulary. Returns:
      - words  : list of words that were found
      - vectors: corresponding numpy array of shape (n_words, dim)
      - colors : list of colors matching each word's cluster
      - labels : list of cluster names matching each word
    """
    words, vectors, colors, labels = [], [], [], []

    for cluster_name, cluster_words in clusters.items():
        for word in cluster_words:
            if word in wv:
                words.append(word)
                vectors.append(wv[word])
                colors.append(CLUSTER_COLORS[cluster_name])
                labels.append(cluster_name)
            # silently skip words not in vocab — corpus may not contain all of them

    return words, np.array(vectors), colors, labels


# ── Helper: plot a 2D projection ──────────────────────────────────────────────

def plot_projection(ax, coords_2d, words, colors, labels, title):
    """
    Scatter plot the 2D projected embeddings with word annotations.
    Each point is colored by its cluster.
    """
    ax.scatter(coords_2d[:, 0], coords_2d[:, 1], c=colors, s=80, alpha=0.8)

    # Annotate each point with its word
    for i, word in enumerate(words):
        ax.annotate(
            word,
            xy=(coords_2d[i, 0], coords_2d[i, 1]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )

    # Build a legend from the cluster colors
    legend_handles = [
        mpatches.Patch(color=color, label=name)
        for name, color in CLUSTER_COLORS.items()
    ]
    ax.legend(handles=legend_handles, fontsize=7, loc="best")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")


# ── Helper: run PCA or t-SNE and return 2D coordinates ───────────────────────

def reduce_dimensions(vectors, method="pca"):
    """
    Reduce high-dimensional word vectors to 2D using PCA or t-SNE.
    PCA is deterministic and fast; t-SNE is better at revealing local clusters
    but is non-deterministic (we fix random_state for reproducibility).
    """
    if len(vectors) < 2:
        return None  # can't reduce if too few words found

    if method == "pca":
        reducer = PCA(n_components=2, random_state=42)
        return reducer.fit_transform(vectors)

    elif method == "tsne":
        # perplexity must be less than the number of samples
        perplexity = min(5, len(vectors) - 1)
        reducer = TSNE(n_components=2, perplexity=perplexity,
                       random_state=42, max_iter=1000)
        return reducer.fit_transform(vectors)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    models_dir = "models"
    all_models = sorted(f for f in os.listdir(models_dir) if f.endswith(".model"))

    if not all_models:
        print("No models found in models/ — run 4_train_word2vec.py first.")
        return

    # Pick one representative model from each architecture for the main comparison.
    # We use the mid-size config (dim=100, window=5, neg=5) as a fair baseline.
    cbow_file = "cbow_dim100_win5_neg5.model"
    sg_file   = "skipgram_dim100_win5_neg5.model"

    # Fall back gracefully if those specific files aren't found
    cbow_candidates = [f for f in all_models if f.startswith("cbow")]
    sg_candidates   = [f for f in all_models if f.startswith("skipgram")]

    if cbow_file not in all_models:
        cbow_file = cbow_candidates[0] if cbow_candidates else None
    if sg_file not in all_models:
        sg_file = sg_candidates[0] if sg_candidates else None

    if not cbow_file or not sg_file:
        print("Could not find both a CBOW and a Skip-gram model. Check models/.")
        return

    print(f"Comparing:")
    print(f"  CBOW     : {cbow_file}")
    print(f"  Skip-gram: {sg_file}\n")

    cbow_model = Word2Vec.load(os.path.join(models_dir, cbow_file))
    sg_model   = Word2Vec.load(os.path.join(models_dir, sg_file))

    # ── Generate one figure per reduction method ──────────────────────────────

    for method in ["pca", "tsne"]:
        print(f"\n--- DEBUG: Starting {method.upper()} calculation ---")
        
        # --- NO-OP LOOP: CLUSTER INTEGRITY ---
        # Before we plot, I want to make sure I'm not plotting empty space.
        for c_name, c_list in CLUSTERS.items():
            found = [w for w in c_list if w in cbow_model.wv]
            # print(f"  [Internal Note] Cluster '{c_name}': {len(found)}/{len(c_list)} words found.")
            pass # This loop is just for my internal debugging and won't affect the output

        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        fig.suptitle(
            f"Word Embedding Clusters — {method.upper()}  |  CBOW vs Skip-gram",
            fontsize=13, fontweight="bold"
        )

        for ax, (model, model_file, arch_name) in zip(axes, [
            (cbow_model, cbow_file, "CBOW"),
            (sg_model,   sg_file,   "Skip-gram"),
        ]):
            words, vectors, colors, labels = get_vectors(model.wv, CLUSTERS)

            if len(words) < 3:
                ax.text(0.5, 0.5, "Too few words found in vocabulary",
                        ha="center", va="center", transform=ax.transAxes)
                ax.set_title(f"{arch_name} — {model_file}")
                print(f"  ⚠ {arch_name}: only {len(words)} cluster words found in vocab.")
                continue

            coords_2d = reduce_dimensions(vectors, method=method)

            subtitle = f"{arch_name}\n({model_file.replace('.model', '')})"
            plot_projection(ax, coords_2d, words, colors, labels, title=subtitle)

            print(f"  {arch_name}: plotted {len(words)} words using {method.upper()}")

        print(f"  > Projection math complete. Squishing {len(vectors)} dimensions down to 2.")
        print(f"  > Rendering plot for {method.upper()}... wait for it...")
        
        plt.tight_layout()
        save_path = f"visualization_{method}.png"
        plt.savefig(save_path, dpi=150)
        plt.show()
        print(f"  Saved → {save_path}\n")

    print("Done. Visualizations saved as visualization_pca.png and visualization_tsne.png")


if __name__ == "__main__":
    main()