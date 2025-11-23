
from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import (
    col, collect_list, array, size, explode, count, 
    countDistinct, array_contains, lit, when, row_number, avg
)
from pyspark.ml.fpm import FPGrowth
import pandas as pd
import os
import pickle

class RecommenderSystem:

    def __init__(self, spark, transactions_df, categories_df, product_category_df):
       
        self.spark = spark
        self.transactions = transactions_df
        self.categories = categories_df
        self.product_category = product_category_df
        self.model = None
        self.freq_itemsets = None
        self.association_rules = None
        
        
        self._prepare_data()
        
        
        self.model_path = "recommender_model.pkl"
        self._load_model_if_exists()
    
    def _load_model_if_exists(self):
        
        if os.path.exists(self.model_path):
            try:
                print(f" Cargando modelo guardado desde {self.model_path}...")
                with open(self.model_path, 'rb') as f:
                    saved_data = pickle.load(f)
                
               
                if saved_data['freq_itemsets'] is not None:
                    self.freq_itemsets = self.spark.createDataFrame(saved_data['freq_itemsets'])
                    self.freq_itemsets = self.freq_itemsets.repartition(8).cache()
                
                if saved_data['association_rules'] is not None:
                    self.association_rules = self.spark.createDataFrame(saved_data['association_rules'])
                    self.association_rules = self.association_rules.repartition(8).cache()
                
                print(" Modelo cargado exitosamente desde disco")
                return True
            except Exception as e:
                print(f" Error al cargar modelo guardado: {e}")
                print(" Se entrenará un nuevo modelo")
                return False
        return False
    
    def _save_model(self):
    
        try:
            print(f"💾 Guardando modelo en {self.model_path}...")
            
      
            freq_itemsets_pd = self.freq_itemsets.toPandas() if self.freq_itemsets else None
            association_rules_pd = self.association_rules.toPandas() if self.association_rules else None
            
            saved_data = {
                'freq_itemsets': freq_itemsets_pd,
                'association_rules': association_rules_pd
            }
            with open(self.model_path, 'wb') as f:
                pickle.dump(saved_data, f)
            print(" Modelo guardado exitosamente")
        except Exception as e:
            print(f" Error al guardar modelo: {e}")
    
    def _prepare_data(self):

        print("\n Preparando datos para sistema de recomendación...")
        
        from pyspark.sql.functions import split, array_distinct, array_sort
        

        self.baskets = self.transactions.select(
            col("customer_id"),
            col("date"),
            col("store_id"),
            array_sort(
                array_distinct(
                    split(col("products"), " ").cast("array<int>")
                )
            ).alias("items")
        ).filter(size(col("items")) > 0)
        
      
        self.baskets = self.baskets.repartition(16)
        

        self.baskets.cache()
        
        total_baskets = self.baskets.count()
        
        print(f"✓ Datos preparados: {total_baskets:,} canastas")
    
    def train_fpgrowth(self, min_support=0.015, min_confidence=0.3, sample_fraction=None):
     
        
        if self.freq_itemsets is not None and self.association_rules is not None:
            print(" Modelo ya cargado desde disco - omitiendo entrenamiento")
            return {
                'frequent_itemsets': self.freq_itemsets,
                'association_rules': self.association_rules
            }
        
        print("\n" + "=" * 80)
        print("ENTRENANDO MODELO FP-GROWTH")
        print("=" * 80)
        
        print(f"\nParámetros:")
        print(f"  • Soporte mínimo: {min_support} ({min_support*100}%)")
        print(f"  • Confianza mínima: {min_confidence} ({min_confidence*100}%)")
        
      
        data_to_use = self.baskets
        if sample_fraction:
            print(f"  • Usando muestra: {sample_fraction*100}% de los datos")
            data_to_use = self.baskets.sample(withReplacement=False, fraction=sample_fraction, seed=42)
            data_to_use = data_to_use.repartition(16)
            data_to_use.cache()
        
        
        fpGrowth = FPGrowth(
            itemsCol="items",
            minSupport=min_support,
            minConfidence=min_confidence,
            numPartitions=16  
        )
        
        print("\n Entrenando modelo... (~2-3 minutos)")
        self.model = fpGrowth.fit(data_to_use)
        
        
        print(" Extrayendo patrones frecuentes...")
        self.freq_itemsets = self.model.freqItemsets
        self.freq_itemsets = self.freq_itemsets.repartition(8)
        self.freq_itemsets.cache()
        
       
        print(" Generando reglas de asociación...")
        self.association_rules = self.model.associationRules
        self.association_rules = self.association_rules.repartition(8)
        self.association_rules.cache()
        
        
        num_itemsets = self.freq_itemsets.count()
        num_rules = self.association_rules.count()
        
        print(f"\n✓ Modelo entrenado exitosamente:")
        print(f"  • Itemsets frecuentes encontrados: {num_itemsets:,}")
        print(f"  • Reglas de asociación generadas: {num_rules:,}")
        
        
        self._save_model()
        
        return {
            'frequent_itemsets': self.freq_itemsets,
            'association_rules': self.association_rules
        }
    
    def show_top_patterns(self, top_n=20):
       
        print("\n" + "=" * 80)
        print(f"TOP {top_n} PATRONES DE COMPRA MÁS FRECUENTES")
        print("=" * 80)
        
        if self.freq_itemsets is None:
            print("  Primero debes entrenar el modelo con train_fpgrowth()")
            return
        
       
        top_patterns = self.freq_itemsets.filter(size(col("items")) >= 2) \
            .orderBy(col("freq").desc()) \
            .limit(top_n)
        
        print(f"\nPatrones (combinaciones de productos que se compran juntos):")
        print("-" * 80)
        print(f"{'#':<4} {'Productos':<40} {'Frecuencia':>12} {'Tamaño':>8}")
        print("-" * 80)
        
        patterns_pd = top_patterns.toPandas()
        
        for idx, row in patterns_pd.iterrows():
            products_str = str(row['items'])[:38]
            print(f"{idx+1:<4} {products_str:<40} {row['freq']:>12,} {len(row['items']):>8}")
        
        
        total_2_items = self.freq_itemsets.filter(size(col("items")) == 2).count()
        total_3_items = self.freq_itemsets.filter(size(col("items")) == 3).count()
        total_4plus_items = self.freq_itemsets.filter(size(col("items")) >= 4).count()
        
        print(f"\n Distribución de patrones:")
        print(f"  • Pares de productos (2 items): {total_2_items:,}")
        print(f"  • Tríos de productos (3 items): {total_3_items:,}")
        print(f"  • Grupos de 4+ productos: {total_4plus_items:,}")
    
    def show_association_rules(self, top_n=20, min_lift=1.0):
      
        print("\n" + "=" * 80)
        print(f"TOP {top_n} REGLAS DE ASOCIACIÓN (RECOMENDACIONES)")
        print("=" * 80)
        
        if self.association_rules is None:
            print("⚠️  Primero debes entrenar el modelo con train_fpgrowth()")
            return
        
        
        top_rules = self.association_rules.filter(col("lift") >= min_lift) \
            .orderBy(col("confidence").desc(), col("lift").desc()) \
            .limit(top_n)
        
        print(f"\nReglas (Si compra X → probablemente comprará Y):")
        print("-" * 100)
        print(f"{'#':<4} {'Si compra':<25} {'→ Recomendar':<25} {'Confianza':>12} {'Lift':>10}")
        print("-" * 100)
        
        rules_pd = top_rules.toPandas()
        
        for idx, row in rules_pd.iterrows():
            antecedent = str(row['antecedent'])[:23]
            consequent = str(row['consequent'])[:23]
            confidence_pct = row['confidence'] * 100
            print(f"{idx+1:<4} {antecedent:<25} → {consequent:<25} "
                  f"{confidence_pct:>11.1f}% {row['lift']:>10.2f}")
        
        print(f"\n📖 Interpretación:")
        print(f"  • Confianza: Probabilidad de comprar Y dado que compró X")
        print(f"  • Lift > 1: Los productos se compran juntos más de lo esperado")
        print(f"  • Lift = 1: No hay correlación")
        print(f"  • Lift < 1: Los productos se evitan mutuamente")
    
    def recommend_for_customer(self, customer_id, top_n=10):
        
        print("\n" + "=" * 80)
        print(f"RECOMENDACIONES PARA CLIENTE {customer_id}")
        print("=" * 80)
        
        if self.association_rules is None:
            print(" Primero debes entrenar el modelo con train_fpgrowth()")
            return None
        
        
        customer_products = self.baskets.filter(col("customer_id") == customer_id) \
            .select(explode(col("items")).alias("product")) \
            .distinct() \
            .rdd.map(lambda r: r.product).collect()
        
        if not customer_products:
            print(f"  Cliente {customer_id} no encontrado en el dataset")
            return None
        
        print(f"\n Productos que ha comprado: {len(customer_products)}")
        print(f"   Ejemplos: {customer_products[:10]}")
        
        
        recommendations = {}
        
        for product in customer_products:
           
            matching_rules = self.association_rules.filter(
                array_contains(col("antecedent"), product)
            ).select(
                explode(col("consequent")).alias("recommended_product"),
                col("confidence"),
                col("lift")
            )
            
            rules_list = matching_rules.collect()
            
            for rule in rules_list:
                rec_product = rule.recommended_product
                if rec_product not in customer_products:  
                    if rec_product not in recommendations:
                        recommendations[rec_product] = {
                            'score': 0,
                            'count': 0,
                            'max_confidence': 0,
                            'max_lift': 0
                        }
                    recommendations[rec_product]['score'] += rule.confidence * rule.lift
                    recommendations[rec_product]['count'] += 1
                    recommendations[rec_product]['max_confidence'] = max(
                        recommendations[rec_product]['max_confidence'], 
                        rule.confidence
                    )
                    recommendations[rec_product]['max_lift'] = max(
                        recommendations[rec_product]['max_lift'], 
                        rule.lift
                    )
        
        if not recommendations:
            print(f"  No se encontraron recomendaciones para este cliente")
            return None
        
        
        recs_list = [
            {
                'product_id': prod_id,
                'recommendation_score': data['score'],
                'num_rules': data['count'],
                'max_confidence': data['max_confidence'],
                'max_lift': data['max_lift']
            }
            for prod_id, data in recommendations.items()
        ]
        
        recs_df = pd.DataFrame(recs_list).sort_values(
            'recommendation_score', 
            ascending=False
        ).head(top_n)
        
        print(f"\n Top {top_n} Productos Recomendados:")
        print("-" * 90)
        print(f"{'#':<4} {'Producto':<12} {'Score':>12} {'Reglas':>8} {'Confianza':>12} {'Lift':>10}")
        print("-" * 90)
        
        for idx, row in recs_df.iterrows():
            print(f"{idx+1:<4} {row['product_id']:<12} {row['recommendation_score']:>12.3f} "
                  f"{row['num_rules']:>8} {row['max_confidence']:>11.1%} "
                  f"{row['max_lift']:>10.2f}")
        
        return recs_df
    
    def recommend_for_product(self, product_id, top_n=10):
        
        print("\n" + "=" * 80)
        print(f"PRODUCTOS COMPLEMENTARIOS PARA PRODUCTO {product_id}")
        print("=" * 80)
        
        if self.association_rules is None:
            print("⚠️  Primero debes entrenar el modelo con train_fpgrowth()")
            return None
        
        
        complementary = self.association_rules.filter(
            array_contains(col("antecedent"), product_id)
        ).select(
            explode(col("consequent")).alias("complementary_product"),
            col("confidence"),
            col("lift")
        ).filter(
            col("complementary_product") != product_id
        ).groupBy("complementary_product").agg(
            count("*").alias("num_rules"),
            (avg(col("confidence")) * avg(col("lift"))).alias("score"),
            avg(col("confidence")).alias("avg_confidence"),
            avg(col("lift")).alias("avg_lift")
        ).orderBy(
            col("score").desc()
        ).limit(top_n)
        
        comp_pd = complementary.toPandas()
        
        if len(comp_pd) == 0:
            print(f" No se encontraron productos complementarios para el producto {product_id}")
            return None
        
        print(f"\n Top {top_n} Productos Complementarios:")
        print("-" * 100)
        print(f"{'#':<4} {'Producto':<15} {'Score':>15} {'# Reglas':>12} {'Confianza':>12} {'Lift':>12}")
        print("-" * 100)
        
        for idx, row in comp_pd.iterrows():
            print(f"{idx+1:<4} {row['complementary_product']:<15.0f} "
                  f"{row['score']:>15.3f} {row['num_rules']:>12} "
                  f"{row['avg_confidence']:>11.1%} {row['avg_lift']:>12.2f}")
        
        return comp_pd
    
    def get_recommendations_batch(self, customer_ids, top_n=5):
        
        print(f"\n Generando recomendaciones para {len(customer_ids)} clientes...")
        
        all_recommendations = {}
        
        for i, customer_id in enumerate(customer_ids, 1):
            if i % 10 == 0:
                print(f"   Procesando cliente {i}/{len(customer_ids)}...")
            
            recs = self.recommend_for_customer(customer_id, top_n)
            if recs is not None:
                all_recommendations[customer_id] = recs
        
        print(f"\n✓ Recomendaciones generadas para {len(all_recommendations)} clientes")
        
        return all_recommendations
    
    def run_complete_analysis(self):
        
        print("\n" + "=" * 80)
        print("ANÁLISIS COMPLETO DEL SISTEMA DE RECOMENDACIÓN")
        print("=" * 80)
        
        
        results = self.train_fpgrowth(min_support=0.001, min_confidence=0.1)
        
        
        self.show_top_patterns(top_n=20)
        
        
        self.show_association_rules(top_n=20, min_lift=1.0)
        
        
        print("\n" + "=" * 80)
        print("EJEMPLOS DE RECOMENDACIONES")
        print("=" * 80)
        
        
        sample_customers = self.baskets.select("customer_id") \
            .distinct() \
            .limit(3) \
            .rdd.map(lambda r: r.customer_id).collect()
        
        for customer_id in sample_customers:
            self.recommend_for_customer(customer_id, top_n=5)
        
        
        sample_products = self.baskets.select(explode(col("items")).alias("product")) \
            .distinct() \
            .limit(3) \
            .rdd.map(lambda r: r.product).collect()
        
        for product_id in sample_products:
            self.recommend_for_product(product_id, top_n=5)
        
        print("\n" + "=" * 80)
        print("✓ ANÁLISIS DE RECOMENDACIÓN COMPLETADO")
        print("=" * 80)
        
        return results
