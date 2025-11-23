import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

class CustomerClustering:
    def __init__(self, output_dir="clustering_results"):
        self.output_dir = output_dir
        self.scaler = StandardScaler()
        self.kmeans_model = None
        self.optimal_k = None
        self.rfm_data = None
        self.rfm_scaled = None
        self.cluster_labels = None

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"✓ Directorio creado: {output_dir}")
    
    def prepare_rfm_features(self, rfm_spark_df):
        print("\n" + "=" * 80)
        print("PREPARANDO FEATURES RFM PARA CLUSTERING")
        print("=" * 80)
        
        self.rfm_data = rfm_spark_df.select(
            'customer_id', 'recency', 'frequency', 'monetary'
        ).toPandas()
        
        print(f"\n✓ Datos RFM cargados: {len(self.rfm_data):,} clientes")
        print(f"\nEstadísticas de Features:")
        print("-" * 80)
        print(self.rfm_data[['recency', 'frequency', 'monetary']].describe())
        
        nan_counts = self.rfm_data[['recency', 'frequency', 'monetary']].isna().sum()
        if nan_counts.sum() > 0:
            print(f"\n  Se encontraron valores NaN:")
            print(f"  - Recency: {nan_counts['recency']} NaN")
            print(f"  - Frequency: {nan_counts['frequency']} NaN")
            print(f"  - Monetary: {nan_counts['monetary']} NaN")
            
            initial_count = len(self.rfm_data)
            self.rfm_data = self.rfm_data.dropna(subset=['recency', 'frequency', 'monetary'])
            final_count = len(self.rfm_data)
            removed_count = initial_count - final_count
            
            print(f"✓ Eliminadas {removed_count} filas con valores NaN")
            print(f"✓ Datos finales: {final_count:,} clientes")
        
        inf_counts = np.isinf(self.rfm_data[['recency', 'frequency', 'monetary']]).sum()
        if inf_counts.sum() > 0:
            print(f"\n Se encontraron valores infinitos:")
            print(f"  - Recency: {inf_counts['recency']} inf")
            print(f"  - Frequency: {inf_counts['frequency']} inf")
            print(f"  - Monetary: {inf_counts['monetary']} inf")
            
            self.rfm_data = self.rfm_data.replace([np.inf, -np.inf], np.nan)
            self.rfm_data = self.rfm_data.dropna(subset=['recency', 'frequency', 'monetary'])
            print(f"✓ Valores infinitos convertidos a NaN y eliminados")
        
        return self.rfm_data
    
    def normalize_features(self, features=['recency', 'frequency', 'monetary']):
        print("\n📊 Normalizando features...")
        
        X = self.rfm_data[features].values
        
        if np.isnan(X).any():
            print(f"⚠️  Error: Aún hay valores NaN en los datos antes de normalizar")
            print(f"   NaN por columna: {np.isnan(X).sum(axis=0)}")
            raise ValueError("Los datos contienen valores NaN. Revisa el método prepare_rfm_features.")
        
        self.rfm_scaled = self.scaler.fit_transform(X)
        
        if np.isnan(self.rfm_scaled).any():
            print(f"⚠️  Error: La normalización generó valores NaN")
            raise ValueError("La normalización generó valores NaN. Revisa los datos de entrada.")
        
        print(f"✓ Features normalizadas: {self.rfm_scaled.shape}")
        print(f"  - Media: {self.rfm_scaled.mean(axis=0)}")
        print(f"  - Desviación estándar: {self.rfm_scaled.std(axis=0)}")
        
        return self.rfm_scaled
    
    def elbow_method(self, max_k=10, save_plot=True):
        print("\n" + "=" * 80)
        print("MÉTODO DEL CODO - DETERMINANDO K ÓPTIMO")
        print("=" * 80)
        
        inertias = []
        silhouette_scores_list = []
        davies_bouldin_scores = []
        calinski_harabasz_scores = []
        k_range = range(2, max_k + 1)
        
        print(f"\nProbando K desde 2 hasta {max_k}...")
        
        for k in k_range:
            print(f"  - Evaluando K={k}...", end=" ")
            
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
            labels = kmeans.fit_predict(self.rfm_scaled)
            inertia = kmeans.inertia_
            
            unique_labels = np.unique(labels)
            if len(unique_labels) < 2:
                silhouette = np.nan
                davies_bouldin = np.nan
                calinski_harabasz = np.nan
            else:
                cluster_sizes = [np.sum(labels == label) for label in unique_labels]
                min_cluster_size = min(cluster_sizes)
                
                if min_cluster_size < 2:
                    silhouette = np.nan
                    davies_bouldin = np.nan
                    calinski_harabasz = np.nan
                else:
                    try:
                        silhouette = silhouette_score(self.rfm_scaled, labels)
                        davies_bouldin = davies_bouldin_score(self.rfm_scaled, labels)
                        calinski_harabasz = calinski_harabasz_score(self.rfm_scaled, labels)
                    except:
                        silhouette = np.nan
                        davies_bouldin = np.nan
                        calinski_harabasz = np.nan
            
            inertias.append(inertia)
            silhouette_scores_list.append(silhouette)
            davies_bouldin_scores.append(davies_bouldin)
            calinski_harabasz_scores.append(calinski_harabasz)
            
            print(f"Silhouette={silhouette:.3f}")
        
        metrics = {
            'k': list(k_range),
            'inertia': inertias,
            'silhouette': silhouette_scores_list,
            'davies_bouldin': davies_bouldin_scores,
            'calinski_harabasz': calinski_harabasz_scores
        }
        
        self.optimal_k = k_range[np.nanargmax(silhouette_scores_list)]
        
        print(f"\n✓ K óptimo determinado: {self.optimal_k}")
        print(f"  - Mejor Silhouette Score: {np.nanmax(silhouette_scores_list):.3f}")
        
        if save_plot:
            self._plot_elbow_method(metrics)
        
        return metrics
    
    def _plot_elbow_method(self, metrics):
        print("\n📊 Generando gráficos del método del codo...")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Método del Codo - Selección de K Óptimo', fontsize=16, fontweight='bold')
        
        axes[0, 0].plot(metrics['k'], metrics['inertia'], 'bo-', linewidth=2, markersize=8)
        axes[0, 0].axvline(x=self.optimal_k, color='r', linestyle='--')
        axes[0, 0].set_xlabel('Número de Clusters (K)')
        axes[0, 0].set_ylabel('Inercia')
        axes[0, 0].set_title('Inercia vs K')
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(metrics['k'], metrics['silhouette'], 'go-', linewidth=2, markersize=8)
        axes[0, 1].axvline(x=self.optimal_k, color='r', linestyle='--')
        axes[0, 1].set_xlabel('Número de Clusters (K)')
        axes[0, 1].set_ylabel('Silhouette Score')
        axes[0, 1].set_title('Silhouette Score vs K')
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].plot(metrics['k'], metrics['davies_bouldin'], 'ro-', linewidth=2, markersize=8)
        axes[1, 0].axvline(x=self.optimal_k, color='g', linestyle='--')
        axes[1, 0].set_xlabel('Número de Clusters (K)')
        axes[1, 0].set_ylabel('Davies-Bouldin')
        axes[1, 0].set_title('Davies-Bouldin vs K')
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].plot(metrics['k'], metrics['calinski_harabasz'], 'mo-', linewidth=2, markersize=8)
        axes[1, 1].axvline(x=self.optimal_k, color='r', linestyle='--')
        axes[1, 1].set_xlabel('Número de Clusters (K)')
        axes[1, 1].set_ylabel('Calinski-Harabasz')
        axes[1, 1].set_title('Calinski-Harabasz vs K')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'elbow_method.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Inercia vs K', 'Silhouette Score vs K',
                            'Davies-Bouldin Index vs K', 'Calinski-Harabasz Index vs K')
        )
        
        fig.add_trace(go.Scatter(x=metrics['k'], y=metrics['inertia'],
                                mode='lines+markers'), row=1, col=1)
        fig.add_vline(x=self.optimal_k, line_dash="dash", row=1, col=1)
        
        fig.add_trace(go.Scatter(x=metrics['k'], y=metrics['silhouette'],
                                mode='lines+markers'), row=1, col=2)
        fig.add_vline(x=self.optimal_k, line_dash="dash", row=1, col=2)
        
        fig.add_trace(go.Scatter(x=metrics['k'], y=metrics['davies_bouldin'],
                                mode='lines+markers'), row=2, col=1)
        fig.add_vline(x=self.optimal_k, line_dash="dash", row=2, col=1)
        
        fig.add_trace(go.Scatter(x=metrics['k'], y=metrics['calinski_harabasz'],
                                mode='lines+markers'), row=2, col=2)
        fig.add_vline(x=self.optimal_k, line_dash="dash", row=2, col=2)
        
        fig.update_layout(title_text=f"Método del Codo - K Óptimo = {self.optimal_k}", showlegend=False, height=700)
        
        fig.write_html(os.path.join(self.output_dir, 'elbow_method.html'))

    def fit_kmeans(self, n_clusters=None):
        if n_clusters is None:
            n_clusters = self.optimal_k if self.optimal_k is not None else 5
        
        print("\n" + "=" * 80)
        print(f"ENTRENANDO K-MEANS CON K={n_clusters}")
        print("=" * 80)
        
        if self.rfm_scaled is None:
            raise ValueError("Debes llamar normalize_features() antes de fit_kmeans()")
        
        if np.isnan(self.rfm_scaled).any():
            raise ValueError("Los datos normalizados contienen valores NaN")
        
        self.kmeans_model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
        self.cluster_labels = self.kmeans_model.fit_predict(self.rfm_scaled)
        self.rfm_data['cluster'] = self.cluster_labels
        
        silhouette = silhouette_score(self.rfm_scaled, self.cluster_labels)
        davies_bouldin = davies_bouldin_score(self.rfm_scaled, self.cluster_labels)
        calinski_harabasz = calinski_harabasz_score(self.rfm_scaled, self.cluster_labels)
        
        print(f"\n✓ Modelo K-Means entrenado exitosamente")
        print(f"\n Métricas:")
        print("-" * 80)
        print(f"  • Silhouette Score: {silhouette:.4f}")
        print(f"  • Davies-Bouldin Index: {davies_bouldin:.4f}")
        print(f"  • Calinski-Harabasz Index: {calinski_harabasz:.2f}")
        
        return self.cluster_labels
    
    def analyze_clusters(self):
        print("\n" + "=" * 80)
        print("ANÁLISIS DE CLUSTERS")
        print("=" * 80)
        
        cluster_stats = self.rfm_data.groupby('cluster').agg({
            'customer_id': 'count',
            'recency': ['mean', 'median', 'std'],
            'frequency': ['mean', 'median', 'std'],
            'monetary': ['mean', 'median', 'std']
        }).round(2)
        
        cluster_stats.columns = ['_'.join(col).strip() for col in cluster_stats.columns.values]
        cluster_stats.rename(columns={'customer_id_count': 'num_customers'}, inplace=True)
        
        print(f"\n Resumen de Clusters:")
        print("-" * 120)
        print(cluster_stats)
        
        print(f"\n Distribución de Clientes:")
        print("-" * 80)
        total_customers = len(self.rfm_data)
        
        for cluster_id in sorted(self.rfm_data['cluster'].unique()):
            count = (self.rfm_data['cluster'] == cluster_id).sum()
            pct = (count / total_customers) * 100
            
            cluster_data = self.rfm_data[self.rfm_data['cluster'] == cluster_id]
            avg_recency = cluster_data['recency'].mean()
            avg_frequency = cluster_data['frequency'].mean()
            avg_monetary = cluster_data['monetary'].mean()
            
            print(f"  Cluster {cluster_id}: {count:,} clientes ({pct:.2f}%)")
            print(f"    - Recencia: {avg_recency:.1f} | Frecuencia: {avg_frequency:.1f} | Monetario: {avg_monetary:.1f}")
        
        self._assign_cluster_names()
        
        return cluster_stats
    
    def _assign_cluster_names(self):
        cluster_profiles = self.rfm_data.groupby('cluster')[['recency', 'frequency', 'monetary']].mean()
        cluster_profiles_norm = (cluster_profiles - cluster_profiles.min()) / (cluster_profiles.max() - cluster_profiles.min())
        
        cluster_names = {}
        
        for cluster_id in cluster_profiles_norm.index:
            r = cluster_profiles_norm.loc[cluster_id, 'recency']
            f = cluster_profiles_norm.loc[cluster_id, 'frequency']
            m = cluster_profiles_norm.loc[cluster_id, 'monetary']
            
            if r < 0.3 and f > 0.7 and m > 0.7:
                name = "Champions (Mejores Clientes)"
            elif r < 0.3 and f > 0.5:
                name = "Leales (Compran frecuentemente)"
            elif r > 0.7 and f > 0.5:
                name = "En Riesgo"
            elif r > 0.7:
                name = "Dormidos"
            elif f < 0.3:
                name = "Nuevos/Ocasionales"
            else:
                name = f"Cluster {cluster_id}"
            
            cluster_names[cluster_id] = name
        
        self.rfm_data['cluster_name'] = self.rfm_data['cluster'].map(cluster_names)
        
        print(f"\n  Nombres de Clusters Asignados:")
        print("-" * 80)
        for cluster_id, name in cluster_names.items():
            print(f"  Cluster {cluster_id}: {name}")
