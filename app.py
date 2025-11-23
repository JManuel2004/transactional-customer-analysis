

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import seaborn as sns
import matplotlib.pyplot as plt
import os
import sys
import json


st.set_page_config(
    page_title="TuCarrito.com Analytics",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: bold;
        color: #1f77b4;
    }
    .kpi-label {
        font-size: 1rem;
        color: #666;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


sys.path.append(os.path.dirname(__file__))

@st.cache_resource
def get_spark_session():
    
    from spark_config import get_spark_session
    return get_spark_session()

@st.cache_resource
def load_data():
   
    spark = get_spark_session()
    from data_loader import load_all_data
    return load_all_data(spark)

@st.cache_data
def get_basic_stats(_transactions_df):
    
    from pyspark.sql.functions import col, split, explode
    
    
    products_expanded = _transactions_df.withColumn('product_code', explode(split(col('products'), ',')))
    
    stats = {
        'total_transacciones': _transactions_df.count(),
        'total_clientes': _transactions_df.select('customer_id').distinct().count(),
        'total_productos': products_expanded.select('product_code').distinct().count(),
        'fecha_inicio': _transactions_df.select('date').agg({'date': 'min'}).collect()[0][0],
        'fecha_fin': _transactions_df.select('date').agg({'date': 'max'}).collect()[0][0],
        'tiendas': sorted([row[0] for row in _transactions_df.select('store_id').distinct().collect()])
    }
    return stats

def show_home_page(transactions_df, stats):
    
    st.markdown('<div class="main-header">🛒 TuCarrito.com - Analytics Dashboard</div>', unsafe_allow_html=True)
    
    st.markdown("## 📊 Resumen Ejecutivo")
    

    from pyspark.sql.functions import col, split, explode, size
    
    
    products_expanded = transactions_df.withColumn('product_list', split(col('products'), ' '))
    products_expanded = products_expanded.withColumn('num_products', size(col('product_list')))
    total_ventas = products_expanded.agg({'num_products': 'sum'}).collect()[0][0]
    
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            label="Total Ventas",
            value=f"{total_ventas:,}",
            delta="Unidades vendidas",
            help="Suma total de productos vendidos"
        )
    
    with col2:
        st.metric(
            label="Transacciones",
            value=f"{stats['total_transacciones']:,}",
            delta="Histórico completo",
            help="Número total de transacciones registradas"
        )
    
    with col3:
        st.metric(
            label="Clientes",
            value=f"{stats['total_clientes']:,}",
            delta="Base activa",
            help="Clientes únicos en el sistema"
        )
    
    with col4:
        st.metric(
            label="Productos",
            value=f"{stats['total_productos']:,}",
            delta="Catálogo",
            help="Productos diferentes disponibles"
        )
    
    with col5:
        st.metric(
            label="Tiendas",
            value=len(stats['tiendas']),
            delta=f"{', '.join(map(str, stats['tiendas']))}",
            help="Tiendas activas en el sistema"
        )
    
    st.markdown("---")
    
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("###  Top 10 Productos Más Vendidos")
        
        
        products_detail = transactions_df.withColumn('product_code', explode(split(col('products'), ' ')))
        top_products = products_detail.groupBy('product_code').count() \
            .orderBy(col('count').desc()).limit(10).toPandas()
        
        fig = px.bar(
            top_products,
            y='product_code',
            x='count',
            orientation='h',
            title='Top 10 Productos por Volumen',
            labels={'product_code': 'Código Producto', 'count': 'Unidades Vendidas'},
            color='count',
            color_continuous_scale='Blues'
        )
        fig.update_layout(height=400, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, width='stretch')
    
    with col2:
        st.markdown("### 👥 Top 10 Clientes Frecuentes")
        
        top_customers = transactions_df.groupBy('customer_id').count() \
            .orderBy(col('count').desc()).limit(10).toPandas()
        
        # Convertir customer_id a string para mejor visualización
        top_customers['customer_id'] = top_customers['customer_id'].astype(str)
        
        # Mostrar como tabla en lugar de gráfico
        top_customers.index = range(1, len(top_customers) + 1)  # Enumerar desde 1
        
        st.dataframe(
            top_customers,
            column_config={
                "customer_id": "ID Cliente",
                "count": st.column_config.NumberColumn("Número de Compras", format="%d")
            },
            width='stretch',
            hide_index=False
        )
    
    st.markdown("---")
    
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("###  Días Pico de Compra")
        
        daily_data = transactions_df.groupBy('date').count().toPandas()
        daily_data = daily_data.sort_values('count', ascending=False).head(10)
        daily_data = daily_data.sort_values('date')
        
        fig = px.bar(
            daily_data,
            x='date',
            y='count',
            title='Top 10 Días con Mayor Actividad',
            labels={'date': 'Fecha', 'count': 'Transacciones'},
            color='count',
            color_continuous_scale='Reds'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, width='stretch')
    
    with col2:
        st.markdown("###  Categorías Más Populares")
        
        
        data = load_data()
        categories_df = data['categories']
        product_category_df = data['product_category']
        
        
        products_with_cat = products_detail.join(
            product_category_df,
            products_detail.product_code == product_category_df.product_code,
            'left'
        ).join(
            categories_df,
            product_category_df.category_id == categories_df.category_id,
            'left'
        )
        
        top_categories = products_with_cat.groupBy('category_name').count() \
            .orderBy(col('count').desc()).limit(10).toPandas()
        
        
        top_categories = top_categories[top_categories['category_name'].notna()]
        
        fig = px.pie(
            top_categories,
            names='category_name',
            values='count',
            title='Top 10 Categorías por Volumen',
            hole=0.4
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, width='stretch')
    
    st.markdown("---")
    
    
    st.markdown("###  Serie de Tiempo - Evolución de Transacciones")
    
    daily_full = transactions_df.groupBy('date').count().toPandas()
    daily_full = daily_full.sort_values('date')
    
    fig = px.line(
        daily_full,
        x='date',
        y='count',
        title='Transacciones Diarias (Tendencia Completa)',
        labels={'date': 'Fecha', 'count': 'Transacciones'}
    )
    fig.update_traces(line_color='#1f77b4', line_width=2)
    fig.update_layout(height=400, hovermode='x unified')
    st.plotly_chart(fig, width='stretch')
    
    st.markdown("---")
    
    # Información del período
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info(f" **Período**: {stats['fecha_inicio']} a {stats['fecha_fin']}")
    with col2:
        dias = (stats['fecha_fin'] - stats['fecha_inicio']).days
        st.info(f"⏱ **Duración**: {dias} días de datos")
    with col3:
        promedio_diario = total_ventas / dias if dias > 0 else 0
        st.info(f" **Promedio diario**: {promedio_diario:,.0f} unidades")

def show_temporal_analysis(transactions_df, stats):
    
    st.markdown("## 📅 Análisis Temporal")
    
    
    st.sidebar.markdown("### Filtros")
    
    
    tiendas_disponibles = ['Todas'] + [str(t) for t in stats['tiendas']]
    tienda_seleccionada = st.sidebar.selectbox("Seleccionar Tienda", tiendas_disponibles)
    
    
    fecha_min = stats['fecha_inicio']
    fecha_max = stats['fecha_fin']
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        fecha_inicio = st.date_input("Desde", value=fecha_min, min_value=fecha_min, max_value=fecha_max)
    with col2:
        fecha_fin = st.date_input("Hasta", value=fecha_max, min_value=fecha_min, max_value=fecha_max)
    
   
    filtered_df = transactions_df
    
    if tienda_seleccionada != 'Todas':
        filtered_df = filtered_df.filter(filtered_df.store_id == int(tienda_seleccionada))
    
    from pyspark.sql.functions import col
    filtered_df = filtered_df.filter(
        (col('date') >= pd.to_datetime(fecha_inicio)) & 
        (col('date') <= pd.to_datetime(fecha_fin))
    )
    
    # Estadísticas del período filtrado
    total_filtered = filtered_df.count()
    
    st.info(f"📊 Mostrando {total_filtered:,} transacciones del período seleccionado")
    
    # Análisis diario
    st.markdown("### Transacciones por Día")
    daily = filtered_df.groupBy('date').count().toPandas().sort_values('date')
    
    fig = px.line(
        daily,
        x='date',
        y='count',
        title=f'Transacciones Diarias - {tienda_seleccionada}',
        labels={'date': 'Fecha', 'count': 'Transacciones'}
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, width='stretch')
    
    # Análisis por día de la semana
    st.markdown("### Distribución por Día de la Semana")
    
    from pyspark.sql.functions import dayofweek
    dow_df = filtered_df.withColumn('day_of_week', dayofweek('date'))
    dow_data = dow_df.groupBy('day_of_week').count().toPandas()
    
    dias_semana = {1: 'Domingo', 2: 'Lunes', 3: 'Martes', 4: 'Miércoles', 
                   5: 'Jueves', 6: 'Viernes', 7: 'Sábado'}
    dow_data['dia'] = dow_data['day_of_week'].map(dias_semana)
    dow_data = dow_data.sort_values('day_of_week')
    
    fig = px.bar(
        dow_data,
        x='dia',
        y='count',
        title='Transacciones por Día de la Semana',
        labels={'dia': 'Día', 'count': 'Transacciones'},
        color='count',
        color_continuous_scale='Viridis'
    )
    st.plotly_chart(fig, width='stretch')

def get_recommender_model():
    """Entrena modelo de recomendaciones una sola vez y lo guarda en disco"""
    from recommender_system import RecommenderSystem
    
    spark = get_spark_session()
    data = load_data()
    
    print(" Preparando modelo de recomendaciones...")
    recommender = RecommenderSystem(
        spark,
        data['transactions'],
        data['categories'],
        data['product_category']
    )
    
    # Entrenar modelo (si no está guardado, se entrena; si está guardado, se carga)
    recommender.train_fpgrowth(min_support=0.02, min_confidence=0.3, sample_fraction=0.2)
    
    return recommender

def show_recommendations_page(recommender):
    """Página de recomendaciones de productos"""
    st.markdown("##  Sistema de Recomendaciones")
    
    st.info(" Este sistema utiliza FP-Growth para generar recomendaciones basadas en patrones de compra")
    
    # Modelo ya está entrenado y listo
    st.markdown("###  Estado del Modelo")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.success(" Modelo entrenado y listo para usar")
    
        with col2:
            st.metric("Reglas generadas", "~45K", help="Reglas de asociación FP-Growth")    
    with st.expander(" Detalles del Modelo"):
            st.markdown(f"""
            - **Algoritmo**: FP-Growth (Market Basket Analysis)
            - **Soporte mínimo**: 2% (productos que aparecen en al menos 2% de transacciones)
            - **Confianza mínima**: 30% (probabilidad mínima de asociación)
            - **Total transacciones analizadas**: 221,797 (20% de muestra)
            - **Clientes únicos**: ~26,000 (estimado)
            - **Productos únicos**: 449
            """)
    
    st.markdown("---")
    
    # Selector de tipo de recomendación
    tipo = st.radio(
        "Tipo de Recomendación",
        ["Por Cliente", "Por Producto"],
        horizontal=True
    )
    
    if tipo == "Por Cliente":
        st.markdown("###  Recomendaciones para Cliente")
        
        customer_id = st.number_input(
            "Ingrese ID del Cliente",
            min_value=1,
            value=530,
            step=1,
            help="Ejemplo: 530"
        )
        
        top_n = st.slider("Número de recomendaciones", min_value=3, max_value=10, value=5)
        
        if st.button(" Generar Recomendaciones", type="primary"):
            with st.spinner("Generando recomendaciones..."):
                try:
                    # Usar modelo ya entrenado (instantáneo)
                    recommendations = recommender.recommend_for_customer(customer_id, top_n=top_n)
                    
                    if not recommendations.empty:
                        st.success(f" Se encontraron {len(recommendations)} recomendaciones")
                        
                        # Mostrar en tabla
                        df_recs = pd.DataFrame(recommendations)
                        df_recs.index = range(1, len(df_recs) + 1)
                        
                        st.dataframe(
                            df_recs,
                            column_config={
                                "product_id": "Código Producto",
                                "recommendation_score": st.column_config.NumberColumn("Score", format="%.0f"),
                                "num_rules": "Reglas",
                                "max_confidence": st.column_config.NumberColumn("Confianza Máx", format="%.2f"),
                                "max_lift": st.column_config.NumberColumn("Lift Máx", format="%.2f")
                            },
                            width='stretch'
                        )
                        
                        # Gráfico de scores
                        fig = px.bar(
                            df_recs,
                            x='product_id',
                            y='recommendation_score',
                            title=f'Top {top_n} Productos Recomendados',
                            labels={'product_id': 'Producto', 'recommendation_score': 'Score'},
                            color='recommendation_score',
                            color_continuous_scale='Blues'
                        )
                        st.plotly_chart(fig, width='stretch')
                    else:
                        st.warning(" No se encontraron recomendaciones para este cliente")
                        
                except Exception as e:
                    st.error(f" Error al generar recomendaciones: {str(e)}")
    
    else:  # Por Producto
        st.markdown("###  Productos Complementarios")
        
        product_id = st.number_input(
            "Ingrese ID del Producto",
            min_value=1,
            value=5,
            step=1,
            help="Ejemplo: 5"
        )
        
        top_n = st.slider("Número de productos complementarios", min_value=3, max_value=10, value=5)
        
        if st.button(" Buscar Complementarios", type="primary"):
            with st.spinner("Buscando productos complementarios..."):
                try:
                    # Usar modelo ya entrenado (instantáneo)
                    recommendations = recommender.recommend_for_product(product_id, top_n=top_n)
                    
                    if not recommendations.empty:
                        st.success(f" Se encontraron {len(recommendations)} productos complementarios")
                        
                        df_recs = pd.DataFrame(recommendations)
                        df_recs.index = range(1, len(df_recs) + 1)
                        
                        st.dataframe(
                            df_recs,
                            column_config={
                                "complementary_product": "Producto Complementario",
                                "score": st.column_config.NumberColumn("Score", format="%.0f"),
                                "num_rules": "Número de Reglas",
                                "avg_confidence": st.column_config.NumberColumn("Confianza Promedio", format="%.2f"),
                                "avg_lift": st.column_config.NumberColumn("Lift Promedio", format="%.2f")
                            },
                            width='stretch'
                        )
                        
                        # Gráfico de scores
                        fig = px.bar(
                            df_recs,
                            x='complementary_product',
                            y='score',
                            title=f'Top {top_n} Productos Complementarios',
                            labels={'complementary_product': 'Producto', 'score': 'Score'},
                            color='avg_lift',
                            color_continuous_scale='Viridis'
                        )
                        st.plotly_chart(fig, width='stretch')
                    else:
                        st.warning(" No se encontraron productos complementarios")
                        
                except Exception as e:
                    st.error(f" Error: {str(e)}")

def show_clustering_page():
    """Página de segmentación de clientes con K-Means"""
    st.markdown("##  Segmentación de Clientes (K-Means)")
    
    st.info(" Segmentación basada en variables RFM (Recency, Frequency, Monetary)")
    
    tab1, tab2, tab3 = st.tabs([" Análisis de Clusters", " Visualizaciones", "📋 Características"])
    
    with tab1:
        st.markdown("### Ejecutar Análisis de Clustering")
        
        col1, col2 = st.columns(2)
        with col1:
            n_clusters = st.slider("Número de Clusters (K)", min_value=2, max_value=6, value=2)
        with col2:
            auto_k = st.checkbox("Determinar K automáticamente (Método del Codo)", value=False)
        
        if st.button(" Ejecutar Clustering", type="primary"):
            with st.spinner("Ejecutando análisis de clustering..."):
                try:
                    from clustering_kmeans import CustomerClustering
                    spark = get_spark_session()
                    data = load_data()
                    
                    # Preparar análisis RFM
                    from customer_analysis import CustomerAnalysis
                    customer_analysis = CustomerAnalysis(spark, data['transactions'])
                    rfm_df = customer_analysis.rfm_segmentation()
                    
                    # Ejecutar clustering
                    clustering = CustomerClustering()
                    rfm_pandas = clustering.prepare_rfm_features(rfm_df)
                    clustering.normalize_features()
                    
                    if auto_k:
                        st.info(" Ejecutando método del codo para determinar K óptimo...")
                        metrics_df = clustering.elbow_method(max_k=6)
                        
                        # Mostrar métricas
                        st.dataframe(metrics_df, width='stretch')
                        
                        # Gráfico del método del codo
                        fig = px.line(
                            metrics_df,
                            x='K',
                            y='silhouette_score',
                            title='Método del Codo - Silhouette Score',
                            markers=True
                        )
                        st.plotly_chart(fig, width='stretch')
                        
                        # Sugerencia de K óptimo
                        best_k = metrics_df.loc[metrics_df['silhouette_score'].idxmax(), 'K']
                        st.success(f" K óptimo sugerido: {int(best_k)} (Silhouette Score máximo)")
                        n_clusters = int(best_k)
                    
                    
                    st.info(f" Entrenando modelo con K={n_clusters}...")
                    model = clustering.fit_kmeans(n_clusters=n_clusters)
                    
                    # Analizar clusters
                    cluster_stats = clustering.analyze_clusters()
                    
                    st.success(f" Clustering completado con {n_clusters} segmentos")
                    
                    # Mostrar distribución
                    st.markdown("###  Distribución de Clientes por Cluster")
                    
                    # Crear DataFrame con distribución correcta
                    total_customers = len(clustering.rfm_data)
                    cluster_dist = clustering.rfm_data.groupby(['cluster', 'cluster_name']).size().reset_index(name='count')
                    cluster_dist['percentage'] = (cluster_dist['count'] / total_customers * 100).round(2)
                    
                    fig = px.pie(
                        cluster_dist,
                        names='cluster_name',
                        values='count',
                        title='Distribución de Clientes por Segmento',
                        hole=0.4
                    )
                    st.plotly_chart(fig, width='stretch')
                    
                    # Tabla de características
                    st.markdown("###  Características de cada Segmento")
                    
                    # Agregar nombres de clusters a las estadísticas
                    cluster_names = clustering.rfm_data.groupby('cluster')['cluster_name'].first()
                    cluster_stats_display = cluster_stats.copy()
                    cluster_stats_display['cluster_name'] = cluster_stats_display.index.map(cluster_names)
                    cluster_stats_display = cluster_stats_display.reset_index().set_index('cluster_name')
                    
                    st.dataframe(cluster_stats_display, width='stretch')
                    
                except Exception as e:
                    st.error(f" Error en clustering: {str(e)}")
    
    with tab2:
        st.markdown("###  Visualizaciones de Clusters")
        st.info("Las visualizaciones se generan en la carpeta 'clustering_results/'")
        
        # Listar archivos de visualización
        viz_dir = "clustering_results"
        if os.path.exists(viz_dir):
            files = [f for f in os.listdir(viz_dir) if f.endswith('.png') or f.endswith('.html')]
            
            if files:
                st.success(f" {len(files)} visualizaciones disponibles")
                
                for file in sorted(files):
                    st.markdown(f"- `{file}`")
            else:
                st.warning(" No hay visualizaciones generadas. Ejecuta el clustering primero.")
        else:
            st.warning(" Carpeta de resultados no encontrada")
    
    with tab3:
        st.markdown("###  Información de Segmentos")
        
        st.markdown("""
        #### Variables RFM Utilizadas:
        - **Recency (R)**: Días desde la última compra
        - **Frequency (F)**: Número total de compras
        - **Monetary (M)**: Valor total de compras
        
        #### Posibles Segmentos:
        1. **Champions**: Clientes frecuentes con compras recientes (R bajo, F alto, M alto)
        2. **Leales**: Clientes con compras regulares (R medio, F alto, M medio-alto)
        3. **En Riesgo**: Clientes valiosos que no han comprado recientemente (R alto, F alto, M alto)
        4. **Dormidos**: Clientes inactivos (R muy alto, F bajo, M bajo)
        5. **Nuevos/Ocasionales**: Pocos datos o compras esporádicas (F bajo)
        """)

def show_analytics_visualizations():
    """Página de visualizaciones analíticas avanzadas"""
    st.markdown("##  Visualizaciones Analíticas")
    
    st.info("Visualizaciones para explorar la estructura y comportamiento de los datos")
    
    spark = get_spark_session()
    data = load_data()
    transactions_df = data['transactions']
    
    # Preparar datos para análisis
    from pyspark.sql.functions import col, split, explode, size, count as spark_count, countDistinct
    
    st.markdown("---")
    
    # BOXPLOT: Distribución de compras por cliente
    st.markdown("###  Boxplot - Distribución por Cliente")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Frecuencia de Compras por Cliente")
        
        customer_freq = transactions_df.groupBy('customer_id').count().toPandas()
        
        fig = px.box(
            customer_freq,
            y='count',
            title='Distribución de Número de Compras por Cliente',
            labels={'count': 'Número de Compras'},
            points='outliers'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, width='stretch')
        
        # Estadísticas
        st.markdown(f"""
        **Estadísticas:**
        - Media: {customer_freq['count'].mean():.2f} compras
        - Mediana: {customer_freq['count'].median():.0f} compras
        - Máximo: {customer_freq['count'].max():.0f} compras
        - Outliers detectados: Clientes con >Q3+1.5*IQR compras
        """)
    
    with col2:
        st.markdown("#### Productos por Transacción")
        
        products_per_transaction = transactions_df.withColumn(
            'num_products', 
            size(split(col('products'), ' '))
        ).select('num_products').toPandas()
        
        fig = px.box(
            products_per_transaction,
            y='num_products',
            title='Distribución de Productos por Transacción',
            labels={'num_products': 'Número de Productos'},
            points='outliers'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, width='stretch')
        
        st.markdown(f"""
        **Estadísticas:**
        - Media: {products_per_transaction['num_products'].mean():.2f} productos
        - Mediana: {products_per_transaction['num_products'].median():.0f} productos
        - Máximo: {products_per_transaction['num_products'].max():.0f} productos
        - Outliers: Compras con canasta inusualmente grande
        """)
    
    st.markdown("---")
    
    # HEATMAP: Correlación entre variables
    st.markdown("###  Heatmap - Correlación entre Variables")
    
    st.markdown("#### Matriz de Correlación de Variables Numéricas")
    
    # Crear DataFrame con variables para análisis
    customer_metrics = transactions_df.groupBy('customer_id').agg(
        spark_count('*').alias('frequency'),
        countDistinct('date').alias('num_days_active'),
        countDistinct('store_id').alias('num_stores_visited')
    )
    
    # Agregar productos por cliente
    products_expanded = transactions_df.withColumn('product_code', explode(split(col('products'), ' ')))
    products_per_customer = products_expanded.groupBy('customer_id').agg(
        spark_count('*').alias('total_products'),
        countDistinct('product_code').alias('unique_products')
    )
    
  
    analysis_df = customer_metrics.join(products_per_customer, 'customer_id', 'inner').toPandas()
    
 
    
    
    corr_matrix = analysis_df[['frequency', 'num_days_active', 'num_stores_visited', 
                                 'total_products', 'unique_products']].corr()
    
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        center=0,
        square=True,
        linewidths=1,
        cbar_kws={"shrink": 0.8},
        ax=ax
    )
    ax.set_title('Correlación entre Variables de Comportamiento del Cliente', fontsize=14, pad=20)
    st.pyplot(fig)
    
    with st.expander(" Interpretación de Correlaciones"):
        st.markdown("""
        **Variables analizadas:**
        - **frequency**: Número total de compras del cliente
        - **num_days_active**: Días diferentes en que el cliente compró
        - **num_stores_visited**: Tiendas diferentes visitadas
        - **total_products**: Total de productos comprados
        - **unique_products**: Variedad de productos diferentes
        
        **Cómo leer el heatmap:**
        - **Valores cercanos a 1** (rojo): Correlación positiva fuerte (cuando una sube, la otra también)
        - **Valores cercanos a -1** (azul): Correlación negativa fuerte (cuando una sube, la otra baja)
        - **Valores cercanos a 0** (blanco): Sin correlación significativa
        
        **Insights esperados:**
        - Alta correlación entre `frequency` y `total_products`: Clientes frecuentes compran más
        - Correlación positiva entre `frequency` y `unique_products`: Mayor diversidad en clientes activos
        - Correlación entre `num_days_active` y `frequency`: Más días activos = más compras
        """)
    
    st.markdown("---")
    
    
    st.markdown("###  Distribución por Categoría")
    
    categories_df = data['categories']
    product_category_df = data['product_category']
    
    
    products_with_cat = products_expanded.join(
        product_category_df,
        products_expanded.product_code == product_category_df.product_code,
        'left'
    ).join(
        categories_df,
        product_category_df.category_id == categories_df.category_id,
        'left'
    )
    
    category_sales = products_with_cat.groupBy('category_name').count().toPandas()
    category_sales = category_sales[category_sales['category_name'].notna()]
    category_sales = category_sales.sort_values('count', ascending=False).head(15)
    
    fig = px.box(
        category_sales,
        x='category_name',
        y='count',
        title='Distribución de Ventas por Top 15 Categorías',
        labels={'category_name': 'Categoría', 'count': 'Volumen de Ventas'}
    )
    fig.update_layout(height=400, xaxis={'tickangle': 45})
    st.plotly_chart(fig, width='stretch')

def show_incremental_reports():

    st.markdown("##  Pipeline Incremental")
    
    st.info(" Sistema de procesamiento automático de nuevos archivos de transacciones")
    

    registry_path = "processing_registry.json"
    
    if os.path.exists(registry_path):
        with open(registry_path, 'r') as f:
            registry = json.load(f)
        
        st.success(f" Registro encontrado: {len(registry)} archivos procesados")
        
        
        st.markdown("###  Archivos Procesados")
        
        registry_df = pd.DataFrame.from_dict(registry, orient='index')
        registry_df.index.name = 'archivo'
        registry_df = registry_df.reset_index()
        
        st.dataframe(
            registry_df,
            column_config={
                "archivo": "Archivo",
                "store_id": "Tienda ID",
                "processed_date": "Fecha Procesado",
                "record_count": st.column_config.NumberColumn("Registros", format="%d")
            },
            width='stretch'
        )
    else:
        st.warning(" No se encontró registro de procesamiento")
        registry = {}
    
    st.markdown("---")
    
    
    st.markdown("###  Ejecutar Pipeline")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button(" Procesar Nuevos Archivos", type="primary", key="process_new_files"):
            with st.spinner("Ejecutando pipeline incremental..."):
                try:
                    from incremental_pipeline import IncrementalPipeline
                    
                   
                    pipeline = IncrementalPipeline()
                    
                    
                    new_files = pipeline.detect_new_files()
                    
                    if new_files:
                        st.info(f" Detectados {len(new_files)} archivos nuevos: {', '.join(new_files)}")
                        
                
                        pipeline.run(auto_process=True, export_report=True)
                        
                        st.success(" Pipeline ejecutado exitosamente")
                        st.rerun()
                    else:
                        st.info(" No hay archivos nuevos para procesar")
                        
                except Exception as e:
                    st.error(f" Error al ejecutar pipeline: {str(e)}")
    
    with col2:
        if st.button(" Limpiar Registro", key="clear_registry"):
            if os.path.exists(registry_path):
                os.remove(registry_path)
                st.success(" Registro limpiado")
                st.rerun()
            else:
                st.warning(" No hay registro que limpiar")
    
    
    st.markdown("---")
    st.markdown("###  Reportes Generados")
    
    reports_dir = "incremental_reports"
    if os.path.exists(reports_dir):
        report_files = [f for f in os.listdir(reports_dir) if f.endswith('.csv')]
        
        if report_files:
            st.success(f" {len(report_files)} reportes disponibles")
            
            
            timestamps = {}
            for file in report_files:
                timestamp = '_'.join(file.split('_')[:2])
                if timestamp not in timestamps:
                    timestamps[timestamp] = []
                timestamps[timestamp].append(file)
            
            for timestamp, files in sorted(timestamps.items(), reverse=True):
                with st.expander(f" {timestamp}"):
                    for file in sorted(files):
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.text(f" {file}")
                        with col2:
                            file_path = os.path.join(reports_dir, file)
                            with open(file_path, 'rb') as f:
                                st.download_button(
                                    label="⬇️",
                                    data=f,
                                    file_name=file,
                                    mime="text/csv"
                                )
        else:
            st.info(" No hay reportes generados aún")
    else:
        st.info(" Carpeta de reportes no encontrada")

def main():
   
    st.sidebar.markdown("# 🛒 TuCarrito.com")
    st.sidebar.markdown("### Analytics Dashboard")
    st.sidebar.markdown("---")
    
    
    page = st.sidebar.radio(
        "Navegación",
        [
            " Inicio",
            " Análisis Temporal",
            " Visualizaciones Analíticas",
            " Recomendaciones",
            " Segmentación",
            "Pipeline Incremental"
        ]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("###  Información")
    st.sidebar.info(
        "Dashboard interactivo para análisis "
        
    )
    
   
    try:
        with st.spinner("Cargando datos..."):
            data = load_data()
            transactions_df = data['transactions']
            stats = get_basic_stats(transactions_df)
        
    
        with st.spinner(" Preparando modelo de recomendaciones..."):
            recommender = get_recommender_model()
        
        
        if page == "Inicio":
            show_home_page(transactions_df, stats)
        
        elif page == "Análisis Temporal":
            show_temporal_analysis(transactions_df, stats)
        
        elif page == " Visualizaciones Analíticas":
            show_analytics_visualizations()
        
        elif page == " Recomendaciones":
            show_recommendations_page(recommender)
        
        elif page == " Segmentación":
            show_clustering_page()
        
        elif page == " Pipeline Incremental":
            show_incremental_reports()
            
    except Exception as e:
        st.error(f" Error al cargar datos: {str(e)}")
        st.exception(e)

if __name__ == "__main__":
    main()
