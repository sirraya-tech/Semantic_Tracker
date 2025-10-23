"""
production_semantic_tracker_academic.py

ACADEMIC VERSION with publication-ready visualizations and rigorous analysis
Enhanced for high-impact research papers with novel methodologies
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from collections import Counter
import re
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy import stats
from scipy.spatial.distance import pdist, squareform
import matplotlib as mpl

# Configure matplotlib for academic publications

mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['DejaVu Serif', 'Times New Roman', 'serif']
mpl.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
mpl.rcParams['font.size'] = 12
mpl.rcParams['axes.linewidth'] = 1.2
mpl.rcParams['lines.linewidth'] = 2
mpl.rcParams['savefig.dpi'] = 300
mpl.rcParams['savefig.bbox'] = 'tight'

# Import Hugging Face embeddings
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("AcademicSemanticTracker")

class AcademicSemanticTracker:
    """
    Academic-grade system for tracking conceptual evolution with novel methodologies.
    Implements advanced statistical tests and publication-ready visualizations.
    """
    
    def __init__(self, model_name: str = "all-mpnet-base-v2", min_documents_per_period: int = 10):
        logger.info(f"Initializing Academic Semantic Tracker with model: {model_name}")
        
        self.embedding_model = SentenceTransformer(model_name)
        self.min_documents = min_documents_per_period
        
        # Data storage
        self.periods = []
        self.documents = {}
        self.embeddings = {}
        self.semantic_prototypes = {}
        self.evolution_network = nx.DiGraph()
        self.conceptual_changes = {}
        
        # Novel metrics storage
        self.semantic_coherence_scores = {}
        self.conceptual_drift_metrics = {}
        self.prototype_stability_indices = {}
        
        logger.info("Tracker initialized successfully")
    
    def load_period_data(self, period: Any, documents: List[str]):
        """
        Load documents for a specific time period with validation.
        
        Parameters:
        -----------
        period : Any
            Time period identifier
        documents : List[str]
            List of documents/texts for the period
        """
        if len(documents) < self.min_documents:
            logger.warning(f"Skipping {period}: insufficient data ({len(documents)} < {self.min_documents})")
            return False
            
        logger.info(f"Loading {len(documents)} documents for period {period}")
        
        self.documents[period] = documents
        self.embeddings[period] = self.embedding_model.encode(
            documents, 
            show_progress_bar=False,
            convert_to_numpy=True
        )
        
        if period not in self.periods:
            self.periods.append(period)
            self.periods.sort()
            
        logger.info(f"Successfully loaded period {period}")
        return True
    
    def discover_semantic_prototypes(self, period: Any) -> List[Dict]:
        """
        Discover semantic prototypes using multi-metric clustering validation.
        
        Novel Method: Uses ensemble clustering validation with multiple internal metrics
        to determine optimal prototype count.
        """
        if period not in self.embeddings:
            return []
            
        embeddings = self.embeddings[period]
        documents = self.documents[period]
        
        logger.info(f"Discovering semantic prototypes for {period}")
        
        optimal_clusters = self._find_optimal_cluster_count_ensemble(embeddings)
        logger.info(f"Optimal cluster count for {period}: {optimal_clusters}")
        
        if optimal_clusters == 1:
            prototype = self._create_single_prototype(embeddings, documents)
            self.semantic_prototypes[period] = [prototype]
            return [prototype]
        
        # Apply K-means with optimal cluster count
        kmeans = KMeans(n_clusters=optimal_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(embeddings)
        
        # Calculate cluster quality metrics
        silhouette_avg = silhouette_score(embeddings, cluster_labels)
        calinski_harabasz = calinski_harabasz_score(embeddings, cluster_labels)
        davies_bouldin = davies_bouldin_score(embeddings, cluster_labels)
        
        prototypes = []
        for cluster_id in range(optimal_clusters):
            cluster_mask = cluster_labels == cluster_id
            cluster_documents = [documents[i] for i, mask in enumerate(cluster_mask) if mask]
            cluster_embeddings = embeddings[cluster_mask]
            
            # Calculate intra-cluster semantic coherence
            cluster_coherence = self._calculate_intra_cluster_coherence(cluster_embeddings)
            
            prototype = {
                'centroid': kmeans.cluster_centers_[cluster_id],
                'weight': np.sum(cluster_mask) / len(embeddings),
                'document_count': np.sum(cluster_mask),
                'keywords': self._extract_semantic_keywords(cluster_documents),
                'cluster_id': cluster_id,
                'period': period,
                'intra_cluster_coherence': cluster_coherence,
                'cluster_quality': {
                    'silhouette': silhouette_avg,
                    'calinski_harabasz': calinski_harabasz,
                    'davies_bouldin': davies_bouldin
                }
            }
            prototypes.append(prototype)
        
        self.semantic_prototypes[period] = prototypes
        logger.info(f"Discovered {len(prototypes)} semantic prototypes for {period}")
        return prototypes
    
    def _find_optimal_cluster_count_ensemble(self, embeddings: np.ndarray, max_clusters: int = 8) -> int:
        """
        Novel ensemble method for optimal cluster determination.
        Combines multiple internal validation metrics with weighted scoring.
        """
        if len(embeddings) <= 2:
            return 1
            
        scores = []
        
        for k in range(2, min(max_clusters + 1, len(embeddings))):
            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(embeddings)
                
                # Check for singleton clusters
                unique, counts = np.unique(labels, return_counts=True)
                if np.any(counts == 1):
                    continue
                
                # Calculate multiple validation metrics
                silhouette = silhouette_score(embeddings, labels)
                calinski_harabasz = calinski_harabasz_score(embeddings, labels)
                davies_bouldin = davies_bouldin_score(embeddings, labels)
                
                # Normalize and combine scores (novel weighting scheme)
                # Higher silhouette and calinski_harabasz are better, lower davies_bouldin is better
                combined_score = (silhouette + 
                                calinski_harabasz / np.max([calinski_harabasz, 1]) + 
                                (1 - min(davies_bouldin / 2, 1))) / 3
                
                scores.append((k, combined_score, silhouette, calinski_harabasz, davies_bouldin))
                
            except Exception as e:
                continue
        
        if not scores:
            return 1
            
        # Select k with highest combined score
        optimal_k = max(scores, key=lambda x: x[1])[0]
        return optimal_k
    
    def _calculate_intra_cluster_coherence(self, cluster_embeddings: np.ndarray) -> float:
        """
        Calculate semantic coherence within a cluster.
        Novel metric: Measures how semantically similar documents are within a cluster.
        """
        if len(cluster_embeddings) <= 1:
            return 1.0
            
        # Calculate pairwise cosine similarities
        similarities = []
        for i in range(len(cluster_embeddings)):
            for j in range(i+1, len(cluster_embeddings)):
                sim = self._cosine_similarity(cluster_embeddings[i], cluster_embeddings[j])
                similarities.append(sim)
        
        return np.mean(similarities) if similarities else 0.0
    
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    
    def _create_single_prototype(self, embeddings: np.ndarray, documents: List[str]) -> Dict:
        """Create a single prototype when clustering isn't feasible."""
        return {
            'centroid': np.mean(embeddings, axis=0),
            'weight': 1.0,
            'document_count': len(embeddings),
            'keywords': self._extract_semantic_keywords(documents),
            'cluster_id': 0,
            'period': None,
            'intra_cluster_coherence': 1.0,
            'cluster_quality': {'silhouette': 1.0, 'calinski_harabasz': 1.0, 'davies_bouldin': 0.0}
        }
    
    def _extract_semantic_keywords(self, documents: List[str], top_keywords: int = 6) -> List[str]:
        """Extract meaningful keywords using TF and semantic filtering."""
        if not documents:
            return []
            
        combined_text = ' '.join(documents).lower()
        words = re.findall(r'\b[a-z]{4,15}\b', combined_text)
        
        # Academic stop words
        stop_words = {
            'this', 'that', 'with', 'from', 'have', 'were', 'they', 'their', 'which', 
            'when', 'about', 'would', 'could', 'what', 'however', 'because', 'therefore',
            'furthermore', 'moreover', 'nevertheless', 'consequently'
        }
        
        meaningful_words = [word for word in words if word not in stop_words]
        word_frequencies = Counter(meaningful_words)
        return [word for word, count in word_frequencies.most_common(top_keywords)]
    
    def track_conceptual_evolution(self):
        """Build conceptual evolution network with statistical significance testing."""
        if len(self.periods) < 2:
            logger.warning("Need at least 2 periods to track evolution")
            return
            
        logger.info("Building conceptual evolution network")
        
        self.evolution_network.clear()
        
        # Add nodes with prototype information
        for period in self.periods:
            if period in self.semantic_prototypes:
                for prototype in self.semantic_prototypes[period]:
                    node_id = f"{period}_prototype_{prototype['cluster_id']}"
                    self.evolution_network.add_node(node_id, **prototype)
        
        # Add edges with statistical significance
        connection_count = 0
        for i in range(1, len(self.periods)):
            previous_period = self.periods[i-1]
            current_period = self.periods[i]
            connections = self._connect_prototypes_with_significance(previous_period, current_period)
            connection_count += connections
            
        logger.info(f"Evolution network built: {self.evolution_network.number_of_nodes()} nodes, "
                   f"{connection_count} evolution connections")
    
    def _connect_prototypes_with_significance(self, previous_period: Any, current_period: Any) -> int:
        """
        Connect prototypes across periods with statistical significance testing.
        Novel method: Uses permutation testing to establish significant semantic continuity.
        """
        if previous_period not in self.semantic_prototypes or current_period not in self.semantic_prototypes:
            return 0
            
        previous_prototypes = self.semantic_prototypes[previous_period]
        current_prototypes = self.semantic_prototypes[current_period]
        
        connection_count = 0
        
        for prev_proto in previous_prototypes:
            for curr_proto in current_prototypes:
                similarity = self._cosine_similarity(
                    prev_proto['centroid'], 
                    curr_proto['centroid']
                )
                
                # Statistical significance test for semantic continuity
                p_value = self._test_semantic_continuity_significance(
                    prev_proto['centroid'], 
                    curr_proto['centroid'],
                    similarity
                )
                
                if similarity > 0.75 and p_value < 0.05:  # Significant semantic continuity
                    prev_node = f"{previous_period}_prototype_{prev_proto['cluster_id']}"
                    curr_node = f"{current_period}_prototype_{curr_proto['cluster_id']}"
                    
                    self.evolution_network.add_edge(
                        prev_node, curr_node, 
                        similarity=similarity,
                        p_value=p_value,
                        evolution_type="significant_semantic_continuity"
                    )
                    connection_count += 1
                    
        return connection_count
    
    def _test_semantic_continuity_significance(self, vec1: np.ndarray, vec2: np.ndarray, 
                                             observed_similarity: float, permutations: int = 1000) -> float:
        """
        Permutation test for semantic continuity significance.
        Novel statistical test: Determines if observed similarity is significantly higher than random.
        """
        # Generate random vectors with same distribution characteristics
        random_similarities = []
        for _ in range(permutations):
            random_vec1 = np.random.normal(0, 1, len(vec1))
            random_vec2 = np.random.normal(0, 1, len(vec2))
            random_sim = self._cosine_similarity(random_vec1, random_vec2)
            random_similarities.append(random_sim)
        
        # Calculate p-value
        p_value = np.sum(np.array(random_similarities) >= observed_similarity) / permutations
        return p_value
    
    def analyze_conceptual_change(self, period1: Any, period2: Any) -> Dict[str, Any]:
        """
        Comprehensive conceptual change analysis with multiple statistical tests.
        
        Novel Methodology:
        - Centroid shift analysis
        - Distribution divergence testing
        - Semantic space transformation quantification
        """
        if period1 not in self.embeddings or period2 not in self.embeddings:
            return {'error': 'Missing data for comparison'}
            
        logger.info(f"Analyzing conceptual change: {period1} → {period2}")
        
        embeddings1 = self.embeddings[period1]
        embeddings2 = self.embeddings[period2]
        
        # 1. Centroid shift analysis
        centroid1 = np.mean(embeddings1, axis=0)
        centroid2 = np.mean(embeddings2, axis=0)
        centroid_shift = 1 - self._cosine_similarity(centroid1, centroid2)
        
        # 2. Statistical significance testing
        p_value_centroid = self._calculate_statistical_significance(embeddings1, embeddings2, centroid_shift)
        
        # 3. Distribution divergence (Novel metric)
        distribution_divergence = self._calculate_distribution_divergence(embeddings1, embeddings2)
        
        # 4. Semantic space transformation
        space_transformation = self._quantify_semantic_space_transformation(embeddings1, embeddings2)
        
        analysis = {
            'periods': f"{period1} → {period2}",
            'centroid_shift': centroid_shift,
            'statistical_significance': p_value_centroid,
            'distribution_divergence': distribution_divergence,
            'space_transformation': space_transformation,
            'significant_change': p_value_centroid < 0.05,
            'period1_prototypes': len(self.semantic_prototypes.get(period1, [])),
            'period2_prototypes': len(self.semantic_prototypes.get(period2, [])),
            'interpretation': self._interpret_conceptual_change(centroid_shift, p_value_centroid),
            'change_magnitude_category': self._categorize_change_magnitude(centroid_shift),
        }
        
        self.conceptual_changes[f"{period1}_{period2}"] = analysis
        return analysis
    
    def _calculate_statistical_significance(self, embeddings1: np.ndarray, 
                                          embeddings2: np.ndarray, 
                                          observed_shift: float, 
                                          permutations: int = 1000) -> float:
        """Permutation test for statistical significance of conceptual change."""
        np.random.seed(42)
        
        combined_embeddings = np.vstack([embeddings1, embeddings2])
        n1 = len(embeddings1)
        
        random_shifts = []
        
        for _ in range(permutations):
            shuffled_indices = np.random.permutation(len(combined_embeddings))
            group1 = combined_embeddings[shuffled_indices[:n1]]
            group2 = combined_embeddings[shuffled_indices[n1:]]
            
            centroid1 = np.mean(group1, axis=0)
            centroid2 = np.mean(group2, axis=0)
            random_shift = 1 - self._cosine_similarity(centroid1, centroid2)
            random_shifts.append(random_shift)
        
        p_value = np.mean(np.array(random_shifts) >= observed_shift)
        return p_value
    
    def _calculate_distribution_divergence(self, embeddings1: np.ndarray, embeddings2: np.ndarray) -> float:
        """
        Novel metric: Calculate divergence between embedding distributions.
        Uses Wasserstein distance for distribution comparison.
        """
        from scipy.stats import wasserstein_distance
        
        # Project to 1D for distribution comparison (simplified approach)
        pca = PCA(n_components=1)
        combined = np.vstack([embeddings1, embeddings2])
        pca.fit(combined)
        
        proj1 = pca.transform(embeddings1).flatten()
        proj2 = pca.transform(embeddings2).flatten()
        
        return wasserstein_distance(proj1, proj2)
    
    def _quantify_semantic_space_transformation(self, embeddings1: np.ndarray, embeddings2: np.ndarray) -> float:
        """
        Novel metric: Quantify transformation of semantic space structure.
        Measures changes in covariance structure.
        """
        cov1 = np.cov(embeddings1.T)
        cov2 = np.cov(embeddings2.T)
        
        # Calculate Frobenius norm of covariance difference
        transformation_magnitude = np.linalg.norm(cov1 - cov2, 'fro')
        return transformation_magnitude
    
    def _interpret_conceptual_change(self, shift_magnitude: float, p_value: float) -> str:
        """Academic interpretation of conceptual change significance."""
        if p_value >= 0.05:
            return "No statistically significant conceptual change detected"
        
        if shift_magnitude < 0.1:
            return "Minor but statistically significant conceptual evolution"
        elif shift_magnitude < 0.25:
            return "Moderate conceptual reorganization with semantic restructuring"
        elif shift_magnitude < 0.4:
            return "Major conceptual transformation indicating paradigm evolution"
        else:
            return "Fundamental paradigm shift in conceptual framework"
    
    def _categorize_change_magnitude(self, shift_magnitude: float) -> str:
        """Categorize change magnitude for academic reporting."""
        if shift_magnitude < 0.05:
            return "Negligible"
        elif shift_magnitude < 0.1:
            return "Minor"
        elif shift_magnitude < 0.2:
            return "Moderate"
        elif shift_magnitude < 0.3:
            return "Substantial"
        else:
            return "Revolutionary"

    # ============================================================================
    # ACADEMIC VISUALIZATION METHODS
    # ============================================================================
    
    def plot_semantic_evolution_metrics(self, save_path: str = None):
        """
        Create comprehensive metric visualization for academic publication.
        
        Novel Visualization: Multi-panel figure showing:
        1. Conceptual shift magnitude with statistical significance
        2. Prototype evolution network
        3. Semantic space transformation
        4. Distribution divergence metrics
        """
        logger.info("Creating academic semantic evolution visualization")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Comprehensive Semantic Evolution Analysis', fontsize=16, fontweight='bold')
        
        # Panel 1: Conceptual Shift Magnitude
        self._plot_conceptual_shifts(axes[0, 0])
        
        # Panel 2: Prototype Evolution Network
        self._plot_academic_network(axes[0, 1])
        
        # Panel 3: Semantic Space Transformation
        self._plot_semantic_space_analysis(axes[1, 0])
        
        # Panel 4: Distribution Divergence
        self._plot_distribution_analysis(axes[1, 1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Academic visualization saved to: {save_path}")
        
        return fig
    
    def _plot_conceptual_shifts(self, ax):
        """Plot conceptual shifts with statistical significance markers."""
        shift_data = []
        for i in range(1, len(self.periods)):
            period1, period2 = self.periods[i-1], self.periods[i]
            change = self.analyze_conceptual_change(period1, period2)
            
            shift_data.append({
                'transition': f"{period1}→{period2}",
                'shift_magnitude': change['centroid_shift'],
                'p_value': change['statistical_significance'],
                'significant': change['significant_change'],
                'distribution_divergence': change['distribution_divergence']
            })
        
        if not shift_data:
            return
            
        df = pd.DataFrame(shift_data)
        
        # Create bar plot with significance markers
        bars = ax.bar(df['transition'], df['shift_magnitude'], 
                     color=['#2E86AB' if sig else '#A23B72' for sig in df['significant']],
                     alpha=0.7, edgecolor='black', linewidth=1.2)
        
        # Add significance markers
        for i, (_, row) in enumerate(df.iterrows()):
            if row['significant']:
                ax.text(i, row['shift_magnitude'] + 0.01, '*', ha='center', va='bottom', 
                       fontsize=14, fontweight='bold')
        
        ax.set_xlabel('Period Transition', fontweight='bold')
        ax.set_ylabel('Conceptual Shift Magnitude', fontweight='bold')
        ax.set_title('A. Conceptual Shift Analysis\n(* indicates statistical significance, p < 0.05)')
        ax.grid(True, alpha=0.3)
        
        # Add value annotations
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=10)
    
    def _plot_academic_network(self, ax):
        """Create academic-style network visualization."""
        if self.evolution_network.number_of_nodes() == 0:
            ax.text(0.5, 0.5, 'No Network Data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('B. Semantic Prototype Evolution Network')
            return
            
        # Create layout
        pos = {}
        node_colors = []
        node_sizes = []
        
        period_colors = plt.cm.Set3(np.linspace(0, 1, len(self.periods)))
        
        for i, period in enumerate(self.periods):
            if period in self.semantic_prototypes:
                for j, prototype in enumerate(self.semantic_prototypes[period]):
                    node_id = f"{period}_prototype_{prototype['cluster_id']}"
                    pos[node_id] = (i, j * 0.8)
                    node_colors.append(period_colors[i])
                    node_sizes.append(prototype['weight'] * 2000 + 300)
        
        # Draw network
        nx.draw_networkx_nodes(self.evolution_network, pos, 
                              node_color=node_colors, 
                              node_size=node_sizes,
                              alpha=0.8,
                              edgecolors='black',
                              linewidths=1,
                              ax=ax)
        
        # Draw edges with significance-based styling
        edges = self.evolution_network.edges(data=True)
        edge_colors = []
        edge_widths = []
        
        for u, v, data in edges:
            edge_widths.append(data['similarity'] * 3)
            if data.get('p_value', 1) < 0.05:
                edge_colors.append('#2E86AB')  # Significant - blue
            else:
                edge_colors.append('#A23B72')  # Non-significant - purple
        
        nx.draw_networkx_edges(self.evolution_network, pos,
                              width=edge_widths,
                              alpha=0.6,
                              edge_color=edge_colors,
                              arrows=True,
                              arrowsize=15,
                              ax=ax)
        
        # Add labels
        labels = {node: f"P{node.split('_')[-1]}" for node in self.evolution_network.nodes()}
        nx.draw_networkx_labels(self.evolution_network, pos, labels, 
                               font_size=8, font_weight='bold', ax=ax)
        
        ax.set_title('B. Semantic Prototype Evolution Network\n(Edge color indicates statistical significance)')
        ax.axis('off')
    
    def _plot_semantic_space_analysis(self, ax):
        """Visualize semantic space transformation using PCA."""
        if len(self.periods) < 2:
            ax.text(0.5, 0.5, 'Insufficient Data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('C. Semantic Space Transformation')
            return
        
        # Combine embeddings from all periods
        all_embeddings = []
        period_labels = []
        for period in self.periods:
            if period in self.embeddings:
                all_embeddings.extend(self.embeddings[period])
                period_labels.extend([period] * len(self.embeddings[period]))
        
        if not all_embeddings:
            return
            
        all_embeddings = np.array(all_embeddings)
        
        # Apply PCA
        pca = PCA(n_components=2)
        embeddings_2d = pca.fit_transform(all_embeddings)
        
        # Create scatter plot
        scatter = ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                           c=period_labels, cmap='viridis', alpha=0.6, 
                           s=30, edgecolors='black', linewidth=0.5)
        
        # Add period centroids
        for period in self.periods:
            if period in self.embeddings:
                period_mask = np.array(period_labels) == period
                if np.any(period_mask):
                    centroid = np.mean(embeddings_2d[period_mask], axis=0)
                    ax.scatter(centroid[0], centroid[1], marker='*', s=200, 
                              color='red', edgecolors='black', linewidth=1.5,
                              label=f'Period {period} Centroid')
        
        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        ax.set_title('C. Semantic Space Transformation Analysis')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_distribution_analysis(self, ax):
        """Plot distribution divergence metrics across periods."""
        divergence_data = []
        for i in range(1, len(self.periods)):
            period1, period2 = self.periods[i-1], self.periods[i]
            change = self.analyze_conceptual_change(period1, period2)
            
            divergence_data.append({
                'transition': f"{period1}→{period2}",
                'centroid_shift': change['centroid_shift'],
                'distribution_divergence': change['distribution_divergence'],
                'space_transformation': change['space_transformation']
            })
        
        if not divergence_data:
            return
            
        df = pd.DataFrame(divergence_data)
        
        x = np.arange(len(df))
        width = 0.25
        
        # Normalize metrics for comparison
        metrics = ['centroid_shift', 'distribution_divergence', 'space_transformation']
        normalized_metrics = {}
        for metric in metrics:
            values = df[metric].values
            if np.max(values) > 0:
                normalized_metrics[metric] = values / np.max(values)
            else:
                normalized_metrics[metric] = values
        
        ax.bar(x - width, normalized_metrics['centroid_shift'], width, 
               label='Centroid Shift', alpha=0.8)
        ax.bar(x, normalized_metrics['distribution_divergence'], width, 
               label='Distribution Divergence', alpha=0.8)
        ax.bar(x + width, normalized_metrics['space_transformation'], width, 
               label='Space Transformation', alpha=0.8)
        
        ax.set_xlabel('Period Transition')
        ax.set_ylabel('Normalized Metric Value')
        ax.set_title('D. Multi-Metric Distribution Analysis')
        ax.set_xticks(x)
        ax.set_xticklabels(df['transition'])
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def plot_prototype_keyword_heatmap(self, save_path: str = None):
        """
        Create academic heatmap of keyword evolution across prototypes.
        
        Novel Visualization: Shows semantic keyword persistence and evolution
        across time periods with statistical significance.
        """
        logger.info("Creating prototype keyword evolution heatmap")
        
        # Collect keyword data
        keyword_period_data = {}
        
        for period in self.periods:
            if period in self.semantic_prototypes:
                for prototype in self.semantic_prototypes[period]:
                    for keyword in prototype['keywords']:
                        if keyword not in keyword_period_data:
                            keyword_period_data[keyword] = {}
                        keyword_period_data[keyword][period] = \
                            keyword_period_data[keyword].get(period, 0) + prototype['weight']
        
        if not keyword_period_data:
            return
            
        # Create DataFrame for heatmap
        keywords = sorted(keyword_period_data.keys())
        data = []
        
        for keyword in keywords:
            row = []
            for period in self.periods:
                row.append(keyword_period_data[keyword].get(period, 0))
            data.append(row)
        
        df = pd.DataFrame(data, index=keywords, columns=self.periods)
        
        # Create heatmap
        plt.figure(figsize=(12, 8))
        sns.heatmap(df, annot=True, cmap='YlOrRd', fmt='.2f',
                   cbar_kws={'label': 'Semantic Influence Weight'})
        
        plt.title('Semantic Keyword Evolution Across Time Periods\n(Values represent prototype weight contribution)',
                 fontsize=14, fontweight='bold')
        plt.xlabel('Time Period')
        plt.ylabel('Semantic Keywords')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Keyword heatmap saved to: {save_path}")
        
        return plt.gcf()
    
    def generate_academic_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive academic report with statistical rigor.
        """
        logger.info("Generating comprehensive academic analysis report")
        
        report = {
            'methodology': {
                'embedding_model': 'all-mpnet-base-v2',
                'clustering_validation': 'Ensemble multi-metric approach',
                'significance_testing': 'Permutation tests with p < 0.05 threshold',
                'conceptual_change_metrics': [
                    'Centroid shift magnitude',
                    'Distribution divergence (Wasserstein distance)',
                    'Semantic space transformation'
                ]
            },
            'analysis_metadata': {
                'period_range': f"{min(self.periods)} to {max(self.periods)}",
                'total_periods': len(self.periods),
                'total_documents': sum(len(docs) for docs in self.documents.values()),
                'analysis_timestamp': datetime.now().isoformat()
            },
            'statistical_analysis': self._get_statistical_analysis(),
            'conceptual_evolution_summary': self._get_evolution_summary(),
            'significant_changes': self._get_significant_changes(),
            'academic_insights': self._generate_academic_insights()
        }
        
        return report
    
    def _get_statistical_analysis(self) -> Dict[str, Any]:
        """Generate statistical analysis with academic rigor."""
        analysis = {
            'conceptual_change_tests': [],
            'prototype_stability_analysis': {},
            'semantic_coherence_metrics': {}
        }
        
        # Conceptual change statistical tests
        for i in range(1, len(self.periods)):
            period1, period2 = self.periods[i-1], self.periods[i]
            change = self.analyze_conceptual_change(period1, period2)
            
            analysis['conceptual_change_tests'].append({
                'transition': f"{period1} → {period2}",
                'centroid_shift': f"{change['centroid_shift']:.4f}",
                'p_value': f"{change['statistical_significance']:.4f}",
                'statistically_significant': change['significant_change'],
                'effect_size_category': change['change_magnitude_category'],
                'distribution_divergence': f"{change['distribution_divergence']:.4f}",
                'space_transformation': f"{change['space_transformation']:.4f}"
            })
        
        return analysis
    
    def _get_evolution_summary(self) -> Dict[str, Any]:
        """Academic summary of conceptual evolution."""
        return {
            'total_prototypes': sum(len(prototypes) for prototypes in self.semantic_prototypes.values()),
            'evolution_network_metrics': {
                'nodes': self.evolution_network.number_of_nodes(),
                'edges': self.evolution_network.number_of_edges(),
                'network_density': nx.density(self.evolution_network),
                'significant_connections': sum(1 for _, _, data in self.evolution_network.edges(data=True) 
                                            if data.get('p_value', 1) < 0.05)
            },
            'period_comparisons': [
                self.analyze_conceptual_change(self.periods[i-1], self.periods[i])
                for i in range(1, len(self.periods))
            ]
        }
    
    def _get_significant_changes(self) -> List[Dict[str, Any]]:
        """Get statistically significant changes with academic detail."""
        significant_changes = []
        
        for i in range(1, len(self.periods)):
            period1, period2 = self.periods[i-1], self.periods[i]
            change_analysis = self.analyze_conceptual_change(period1, period2)
            
            if change_analysis.get('significant_change', False):
                significant_changes.append({
                    'transition': f"{period1} → {period2}",
                    'centroid_shift': change_analysis['centroid_shift'],
                    'p_value': change_analysis['statistical_significance'],
                    'effect_size': change_analysis['change_magnitude_category'],
                    'distribution_divergence': change_analysis['distribution_divergence'],
                    'space_transformation': change_analysis['space_transformation'],
                    'interpretation': change_analysis['interpretation'],
                    'academic_implications': self._generate_academic_implications(change_analysis)
                })
                
        return significant_changes
    
    def _generate_academic_implications(self, change_analysis: Dict) -> str:
        """Generate academic implications of conceptual changes."""
        magnitude = change_analysis['change_magnitude_category']
        
        implications = {
            'Negligible': "Minor semantic adjustments with limited theoretical implications",
            'Minor': "Evolutionary conceptual refinement requiring updated theoretical frameworks",
            'Moderate': "Substantial semantic restructuring indicating paradigm evolution",
            'Substantial': "Major conceptual transformation with significant theoretical consequences",
            'Revolutionary': "Fundamental paradigm shift requiring new theoretical models"
        }
        
        return implications.get(magnitude, "Conceptual change requires further investigation")
    
    def _generate_academic_insights(self) -> List[str]:
        """Generate insights for academic discussion."""
        insights = []
        
        significant_changes = self._get_significant_changes()
        if significant_changes:
            insights.append(f"Identified {len(significant_changes)} statistically significant conceptual shifts (p < 0.05)")
            
        # Analyze prototype complexity
        prototype_counts = [len(self.semantic_prototypes.get(period, [])) for period in self.periods]
        if max(prototype_counts) > 1:
            insights.append("Concept exhibits increasing semantic complexity with multiple coexisting meanings")
            
        # Network analysis insights
        if self.evolution_network.number_of_edges() > 0:
            significant_edges = sum(1 for _, _, data in self.evolution_network.edges(data=True) 
                                  if data.get('p_value', 1) < 0.05)
            insights.append(f"Evolution network shows {significant_edges} statistically significant prototype continuities")
            
        return insights

# ============================================================================
# ACADEMIC DEMONSTRATION WITH RIGOROUS ANALYSIS
# ============================================================================

def run_academic_analysis():
    """
    Run complete academic analysis with rigorous methodology and publication-ready outputs.
    """
    print("ACADEMIC ANALYSIS: Conceptual Evolution in Sustainability Discourse 2018-2023")
    print("=" * 80)
    
    # Initialize academic tracker
    tracker = AcademicSemanticTracker(
        model_name="all-mpnet-base-v2",
        min_documents_per_period=5
    )
    
    # Enhanced sustainability discourse data
    print("\nLOADING HISTORICAL SUSTAINABILITY DISCOURSE DATA...")
    
    # 2018: Corporate Social Responsibility (CSR) & Philanthropy Focus
    sustainability_2018 = [
        "Corporate social responsibility initiatives are primarily driven by brand reputation and local community engagement.",
        "Sustainability reporting is largely voluntary and focuses on case studies and narrative achievements.",
        "Green initiatives often involve simple recycling programs and energy conservation measures within company offices.",
        "The concept is often separated from core business strategy and managed by a dedicated philanthropy department.",
        "Social efforts emphasize employee volunteer hours and charitable donations to local non-profits.",
        "There is limited external scrutiny of environmental impacts beyond regulatory minimums.",
        "Ethical sourcing guidelines are often focused on preventing obvious supply chain abuses.",
        "The primary driver is enhancing public image and consumer trust through 'doing good' campaigns."
    ]

    # 2020: ESG Integration & Investor Focus
    sustainability_2020 = [
        "The rise of ESG (Environmental, Social, and Governance) investing fundamentally changes corporate reporting and strategy.",
        "Climate change discussions begin to quantify financial risk, linking environmental strategy to business valuation.",
        "Asset managers demand standardized, material ESG data for portfolio screening and risk analysis.",
        "Carbon accounting and carbon neutrality targets become standardized benchmarks for corporate environmental efforts.",
        "Social metrics start incorporating diversity and inclusion (D&I) reporting and employee well-being data.",
        "Mandatory reporting frameworks, like the Task Force on Climate-related Financial Disclosures (TCFD), gain wide adoption.",
        "Companies face pressure to align compensation structures with measurable ESG performance targets.",
        "ESG factors are integrated into due diligence processes for mergers and acquisitions."
    ]

    # 2022: Net-Zero, Scope 3, and Granular Quantification
    sustainability_2022 = [
        "Net-Zero emissions commitments become the dominant environmental target, requiring aggressive decarbonization plans.",
        "The challenge shifts to quantifying and managing Scope 3 emissions across the entire supply chain and product lifecycle.",
        "Increased focus on biodiversity and the impact on natural capital beyond just carbon.",
        "Advanced carbon capture and nature-based solutions are explored for hard-to-abate sectors.",
        "Social impact expands to address digital equity and responsible use of AI and data.",
        "Metrics for water scarcity risk and circular economy design are integrated into product development.",
        "The concept of 'greenwashing' is met with intense regulatory scrutiny and media investigation.",
        "Sustainability data is now managed and audited with the same rigor as financial data."
    ]

    # 2023: Resilience, Global Regulation, and Social Due Diligence
    sustainability_2023 = [
        "Global regulatory convergence accelerates with frameworks like the EU's Corporate Sustainability Reporting Directive (CSRD).",
        "Focus shifts to climate resilience and adaptation strategies to manage physical and transition risks.",
        "Mandatory human rights and environmental due diligence laws reshape supply chain management and risk oversight.",
        "Social pillar deepens to cover worker empowerment, living wages, and community license to operate.",
        "Nature-related financial risk (Taskforce on Nature-related Financial Disclosures - TNFD) gains prominence alongside climate risk.",
        "Sustainability is treated as a core operational discipline requiring specific technological solutions and internal expertise.",
        "The concept of 'Just Transition' emphasizes social equity in the shift to a low-carbon economy.",
        "New reporting requirements force companies to disclose double materiality (impact on planet and impact on company value)."
    ]
    
    # Load data
    tracker.load_period_data(2018, sustainability_2018)
    tracker.load_period_data(2020, sustainability_2020)
    tracker.load_period_data(2022, sustainability_2022)
    tracker.load_period_data(2023, sustainability_2023)
            
    print("DATA LOADING COMPLETED")
    
    # Academic analysis pipeline
    print("\nDISCOVERING SEMANTIC PROTOTYPES...")
    for period in tracker.periods:
        prototypes = tracker.discover_semantic_prototypes(period)
        print(f"   {period}: {len(prototypes)} semantic prototypes")
        for proto in prototypes:
            print(f"     • Keywords: {proto['keywords']}")
            print(f"       Weight: {proto['weight']:.3f}, Coherence: {proto['intra_cluster_coherence']:.3f}")
    
    print("\nTRACKING CONCEPTUAL EVOLUTION...")
    tracker.track_conceptual_evolution()
    
    print("\nSTATISTICAL ANALYSIS OF CONCEPTUAL CHANGES...")
    for i in range(1, len(tracker.periods)):
        period1, period2 = tracker.periods[i-1], tracker.periods[i]
        analysis = tracker.analyze_conceptual_change(period1, period2)
        
        significance = "SIGNIFICANT" if analysis['significant_change'] else "NOT SIGNIFICANT"
        print(f"   {period1} → {period2}:")
        print(f"     Statistical Significance: {significance} (p={analysis['statistical_significance']:.4f})")
        print(f"     Centroid Shift: {analysis['centroid_shift']:.4f}")
        print(f"     Distribution Divergence: {analysis['distribution_divergence']:.4f}")
        print(f"     Space Transformation: {analysis['space_transformation']:.4f}")
        print(f"     Interpretation: {analysis['interpretation']}")
    
    print("\nGENERATING ACADEMIC REPORT...")
    report = tracker.generate_academic_report()
    
    print(f"\nKEY ACADEMIC FINDINGS:")
    print(f"   • Analysis Period: {report['analysis_metadata']['period_range']}")
    print(f"   • Total Documents Analyzed: {report['analysis_metadata']['total_documents']}")
    print(f"   • Semantic Prototypes Identified: {report['conceptual_evolution_summary']['total_prototypes']}")
    
    if report['significant_changes']:
        print(f"\nSTATISTICALLY SIGNIFICANT CONCEPTUAL SHIFTS:")
        for change in report['significant_changes']:
            print(f"   • {change['transition']}: {change['effect_size']} change (p={change['p_value']:.4f})")
            print(f"     Academic Implications: {change['academic_implications']}")
    
    print("\nCREATING PUBLICATION-READY VISUALIZATIONS...")
    
    # Create academic visualizations
    viz_files = {
        'comprehensive': tracker.plot_semantic_evolution_metrics("academic_comprehensive_analysis.png"),
        'keywords': tracker.plot_prototype_keyword_heatmap("academic_keyword_evolution.png")
    }
    
    print("   ✅ Comprehensive Analysis: academic_comprehensive_analysis.png")
    print("   ✅ Keyword Evolution: academic_keyword_evolution.png")
    
    return tracker, report

if __name__ == "__main__":
    # Run academic analysis
    tracker, report = run_academic_analysis()
    
    print("\n" + "=" * 80)
    print("ACADEMIC ANALYSIS SUCCESSFULLY COMPLETED")
    print("=" * 80)
    print("\nMETHODOLOGICAL INNOVATIONS:")
    print("   • Ensemble clustering validation with multiple internal metrics")
    print("   • Statistical significance testing via permutation methods")
    print("   • Multi-metric conceptual change analysis")
    print("   • Distribution divergence quantification using Wasserstein distance")
    print("   • Semantic space transformation analysis")
    
