

from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import (
    col, count, sum as spark_sum, avg, min as spark_min, max as spark_max,
    datediff, lag, first, last, countDistinct, when, lit, dense_rank,
    round as spark_round, stddev, percentile_approx
)
from pyspark.sql.types import IntegerType
import pandas as pd
import numpy as np

class CustomerAnalysis:
    
    
    def __init__(self, spark, transactions_df):
       
        self.spark = spark
        self.transactions = transactions_df
        
        
        self._prepare_data()
    
    def _prepare_data(self):
     
        print("\nPreparando datos de clientes...")
        
        # Asegurar que tenemos num_products
        if "num_products" not in self.transactions.columns:
            from pyspark.sql.functions import size, split
            self.transactions = self.transactions.withColumn(
                "num_products", 
                size(split(col("products"), " "))
            )
        
        # Cachear para mejor performance
        self.transactions.cache()
        
        total = self.transactions.count()
        unique_customers = self.transactions.select(countDistinct("customer_id")).first()[0]
        
        print(f"Datos preparados:")
        print(f"  - Total transacciones: {total:,}")
        print(f"  - Clientes únicos: {unique_customers:,}")
    
    def purchase_frequency_analysis(self):
        """
        Análisis de frecuencia de compra por cliente
        
        Returns:
            DataFrame: Estadísticas de frecuencia de compra
        """
        print("\n" + "=" * 80)
        print("ANÁLISIS DE FRECUENCIA DE COMPRA")
        print("=" * 80)
        
        # Calcular frecuencia de compra por cliente
        customer_freq = self.transactions.groupBy("customer_id") \
            .agg(
                count("*").alias("num_purchases"),
                countDistinct("date").alias("unique_days"),
                spark_sum("num_products").alias("total_products"),
                avg("num_products").alias("avg_products_per_purchase")
            )
        
        # Estadísticas generales
        freq_stats = customer_freq.select(
            avg("num_purchases").alias("avg_purchases_per_customer"),
            spark_min("num_purchases").alias("min_purchases"),
            spark_max("num_purchases").alias("max_purchases"),
            stddev("num_purchases").alias("std_purchases"),
            percentile_approx("num_purchases", 0.25).alias("p25_purchases"),
            percentile_approx("num_purchases", 0.50).alias("p50_purchases"),
            percentile_approx("num_purchases", 0.75).alias("p75_purchases"),
            percentile_approx("num_purchases", 0.90).alias("p90_purchases"),
            percentile_approx("num_purchases", 0.95).alias("p95_purchases")
        ).collect()[0]
        
        print("\n📊 Estadísticas de Frecuencia de Compra:")
        print("-" * 80)
        print(f"  • Compras promedio por cliente: {freq_stats['avg_purchases_per_customer']:.2f}")
        print(f"  • Desviación estándar: {freq_stats['std_purchases']:.2f}")
        print(f"  • Mínimo de compras: {freq_stats['min_purchases']}")
        print(f"  • Máximo de compras: {freq_stats['max_purchases']}")
        print(f"\n  Percentiles:")
        print(f"  • P25: {freq_stats['p25_purchases']}")
        print(f"  • P50 (Mediana): {freq_stats['p50_purchases']}")
        print(f"  • P75: {freq_stats['p75_purchases']}")
        print(f"  • P90: {freq_stats['p90_purchases']}")
        print(f"  • P95: {freq_stats['p95_purchases']}")
        
        # Distribución de frecuencia
        freq_distribution = customer_freq.groupBy("num_purchases") \
            .agg(count("*").alias("num_customers")) \
            .orderBy("num_purchases")
        
        print("\n📈 Distribución de Frecuencia (Top 15):")
        print("-" * 80)
        print(f"{'Compras':<12} {'Clientes':>12} {'%':>8}")
        print("-" * 80)
        
        freq_dist_pd = freq_distribution.limit(15).toPandas()
        total_customers = freq_dist_pd['num_customers'].sum()
        
        for _, row in freq_dist_pd.iterrows():
            pct = (row['num_customers'] / total_customers * 100)
            print(f"{row['num_purchases']:<12} {row['num_customers']:>12,} {pct:>7.2f}%")
        
        # Clasificar clientes por frecuencia
        customer_freq_classified = customer_freq.withColumn(
            "frequency_segment",
            when(col("num_purchases") == 1, "Un solo compra")
            .when((col("num_purchases") >= 2) & (col("num_purchases") <= 5), "Ocasional (2-5)")
            .when((col("num_purchases") >= 6) & (col("num_purchases") <= 10), "Regular (6-10)")
            .when(col("num_purchases") > 10, "Frecuente (>10)")
        )
        
        segment_summary = customer_freq_classified.groupBy("frequency_segment") \
            .agg(
                count("*").alias("num_customers"),
                avg("total_products").alias("avg_total_products")
            ) \
            .orderBy(col("num_customers").desc())
        
        print("\n👥 Segmentación por Frecuencia:")
        print("-" * 80)
        segment_pd = segment_summary.toPandas()
        total_customers = segment_pd['num_customers'].sum()
        
        for _, row in segment_pd.iterrows():
            pct = (row['num_customers'] / total_customers * 100)
            print(f"  • {row['frequency_segment']:<20} {row['num_customers']:>8,} clientes ({pct:>5.2f}%) - "
                  f"Promedio {row['avg_total_products']:>7.2f} productos")
        
        return customer_freq_classified
    
    def time_between_purchases_analysis(self):
        """
        Análisis del tiempo promedio entre compras
        
        Returns:
            DataFrame: Estadísticas de tiempo entre compras
        """
        print("\n" + "=" * 80)
        print("ANÁLISIS DE TIEMPO ENTRE COMPRAS")
        print("=" * 80)
        
        # Ordenar transacciones por cliente y fecha
        window_spec = Window.partitionBy("customer_id").orderBy("date")
        
        # Calcular fecha de compra anterior
        transactions_with_prev = self.transactions.withColumn(
            "prev_purchase_date",
            lag("date", 1).over(window_spec)
        )
        
        # Calcular días entre compras
        transactions_with_interval = transactions_with_prev.withColumn(
            "days_since_last_purchase",
            when(col("prev_purchase_date").isNotNull(),
                 datediff(col("date"), col("prev_purchase_date")))
            .otherwise(None)
        ).filter(col("days_since_last_purchase").isNotNull())
        
        # Estadísticas generales
        interval_stats = transactions_with_interval.select(
            avg("days_since_last_purchase").alias("avg_days"),
            spark_min("days_since_last_purchase").alias("min_days"),
            spark_max("days_since_last_purchase").alias("max_days"),
            stddev("days_since_last_purchase").alias("std_days"),
            percentile_approx("days_since_last_purchase", 0.25).alias("p25_days"),
            percentile_approx("days_since_last_purchase", 0.50).alias("p50_days"),
            percentile_approx("days_since_last_purchase", 0.75).alias("p75_days"),
            percentile_approx("days_since_last_purchase", 0.90).alias("p90_days")
        ).collect()[0]
        
        print("\n⏱️  Estadísticas de Tiempo Entre Compras:")
        print("-" * 80)
        print(f"  • Promedio: {interval_stats['avg_days']:.2f} días")
        print(f"  • Desviación estándar: {interval_stats['std_days']:.2f} días")
        print(f"  • Mínimo: {interval_stats['min_days']} días")
        print(f"  • Máximo: {interval_stats['max_days']} días")
        print(f"\n  Percentiles:")
        print(f"  • P25: {interval_stats['p25_days']} días")
        print(f"  • P50 (Mediana): {interval_stats['p50_days']} días")
        print(f"  • P75: {interval_stats['p75_days']} días")
        print(f"  • P90: {interval_stats['p90_days']} días")
        
        # Promedio de días entre compras por cliente
        customer_intervals = transactions_with_interval.groupBy("customer_id") \
            .agg(
                avg("days_since_last_purchase").alias("avg_days_between_purchases"),
                spark_min("days_since_last_purchase").alias("min_interval"),
                spark_max("days_since_last_purchase").alias("max_interval"),
                count("*").alias("num_repeat_purchases")
            )
        
        # Clasificar por velocidad de recompra
        customer_intervals_classified = customer_intervals.withColumn(
            "repurchase_speed",
            when(col("avg_days_between_purchases") <= 7, "Muy rápido (≤7 días)")
            .when((col("avg_days_between_purchases") > 7) & (col("avg_days_between_purchases") <= 30), "Rápido (8-30 días)")
            .when((col("avg_days_between_purchases") > 30) & (col("avg_days_between_purchases") <= 60), "Moderado (31-60 días)")
            .when(col("avg_days_between_purchases") > 60, "Lento (>60 días)")
        )
        
        speed_summary = customer_intervals_classified.groupBy("repurchase_speed") \
            .agg(
                count("*").alias("num_customers"),
                avg("avg_days_between_purchases").alias("avg_interval")
            ) \
            .orderBy(col("avg_interval"))
        
        print("\n🔄 Segmentación por Velocidad de Recompra:")
        print("-" * 80)
        speed_pd = speed_summary.toPandas()
        total_customers = speed_pd['num_customers'].sum()
        
        for _, row in speed_pd.iterrows():
            pct = (row['num_customers'] / total_customers * 100)
            print(f"  • {row['repurchase_speed']:<25} {row['num_customers']:>8,} clientes ({pct:>5.2f}%) - "
                  f"Promedio {row['avg_interval']:>6.2f} días")
        
        return customer_intervals_classified
    
    def rfm_segmentation(self):
        """
        Segmentación RFM (Recency, Frequency, Monetary)
        
        Returns:
            DataFrame: Clientes con scores RFM
        """
        print("\n" + "=" * 80)
        print("SEGMENTACIÓN RFM (Recency, Frequency, Monetary)")
        print("=" * 80)
        
        # Obtener fecha máxima del dataset
        max_date = self.transactions.select(spark_max("date")).first()[0]
        
        # Calcular RFM por cliente
        rfm = self.transactions.groupBy("customer_id") \
            .agg(
                datediff(lit(max_date), spark_max("date")).alias("recency"),
                count("*").alias("frequency"),
                spark_sum("num_products").alias("monetary")
            )
        
        # Calcular quartiles para scoring
        recency_quartiles = rfm.approxQuantile("recency", [0.25, 0.5, 0.75], 0.01)
        frequency_quartiles = rfm.approxQuantile("frequency", [0.25, 0.5, 0.75], 0.01)
        monetary_quartiles = rfm.approxQuantile("monetary", [0.25, 0.5, 0.75], 0.01)
        
        # Asignar scores (1-4, donde 4 es mejor)
        rfm_scored = rfm.withColumn(
            "r_score",
            when(col("recency") <= recency_quartiles[0], 4)
            .when(col("recency") <= recency_quartiles[1], 3)
            .when(col("recency") <= recency_quartiles[2], 2)
            .otherwise(1)
        ).withColumn(
            "f_score",
            when(col("frequency") >= frequency_quartiles[2], 4)
            .when(col("frequency") >= frequency_quartiles[1], 3)
            .when(col("frequency") >= frequency_quartiles[0], 2)
            .otherwise(1)
        ).withColumn(
            "m_score",
            when(col("monetary") >= monetary_quartiles[2], 4)
            .when(col("monetary") >= monetary_quartiles[1], 3)
            .when(col("monetary") >= monetary_quartiles[0], 2)
            .otherwise(1)
        )
        
        # Calcular RFM total
        rfm_scored = rfm_scored.withColumn(
            "rfm_score",
            col("r_score") + col("f_score") + col("m_score")
        )
        
        # Clasificar en segmentos
        rfm_segmented = rfm_scored.withColumn(
            "customer_segment",
            when((col("r_score") >= 3) & (col("f_score") >= 3) & (col("m_score") >= 3), "🌟 Champions")
            .when((col("r_score") >= 3) & (col("f_score") >= 2), "💎 Loyal Customers")
            .when((col("r_score") >= 3) & (col("f_score") == 1), "🆕 Potential Loyalists")
            .when((col("r_score") == 2) & (col("f_score") >= 3), "⚠️ At Risk")
            .when((col("r_score") == 1) & (col("f_score") >= 3), "😴 Can't Lose Them")
            .when((col("r_score") <= 2) & (col("f_score") <= 2), "💤 Hibernating")
            .when((col("r_score") >= 3) & (col("m_score") >= 3), "🔥 Big Spenders")
            .otherwise("📊 Others")
        )
        
        # Resumen por segmento
        segment_summary = rfm_segmented.groupBy("customer_segment") \
            .agg(
                count("*").alias("num_customers"),
                avg("recency").alias("avg_recency"),
                avg("frequency").alias("avg_frequency"),
                avg("monetary").alias("avg_monetary"),
                spark_sum("monetary").alias("total_monetary")
            ) \
            .orderBy(col("num_customers").desc())
        
        print("\n🎯 Segmentos de Clientes:")
        print("-" * 100)
        print(f"{'Segmento':<25} {'Clientes':>10} {'%':>8} {'Recencia':>10} {'Frecuencia':>12} {'Valor':>12}")
        print("-" * 100)
        
        segment_pd = segment_summary.toPandas()
        total_customers = segment_pd['num_customers'].sum()
        
        for _, row in segment_pd.iterrows():
            pct = (row['num_customers'] / total_customers * 100)
            print(f"{row['customer_segment']:<25} {row['num_customers']:>10,} {pct:>7.2f}% "
                  f"{row['avg_recency']:>9.1f}d {row['avg_frequency']:>11.2f} {row['avg_monetary']:>11.2f}")
        
        # Estadísticas RFM generales
        print("\n📊 Estadísticas RFM Generales:")
        print("-" * 80)
        rfm_stats = rfm.select(
            avg("recency").alias("avg_recency"),
            avg("frequency").alias("avg_frequency"),
            avg("monetary").alias("avg_monetary")
        ).collect()[0]
        
        print(f"  • Recencia promedio: {rfm_stats['avg_recency']:.2f} días desde última compra")
        print(f"  • Frecuencia promedio: {rfm_stats['avg_frequency']:.2f} compras por cliente")
        print(f"  • Valor monetario promedio: {rfm_stats['avg_monetary']:.2f} productos por cliente")
        
        return rfm_segmented
    
    def run_complete_analysis(self):
        
        print("\n" + "=" * 80)
        print("INICIANDO ANÁLISIS COMPLETO DE CLIENTES CON PYSPARK")
        print("=" * 80)
        
        
        frequency_data = self.purchase_frequency_analysis()
        interval_data = self.time_between_purchases_analysis()
        rfm_data = self.rfm_segmentation()
        
        print("\n" + "=" * 80)
        print("✓ ANÁLISIS DE CLIENTES COMPLETADO")
        print("=" * 80)
        
        return {
            'frequency': frequency_data,
            'intervals': interval_data,
            'rfm': rfm_data
        }
