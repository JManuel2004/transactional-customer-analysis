

import os
import json
from datetime import datetime
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lit
from spark_config import create_spark_session
from data_loader import DataLoader
from customer_analysis import CustomerAnalysis

class IncrementalPipeline:
 
    
    def __init__(self, base_path=None, registry_file="processing_registry.json"):
        
        self.base_path = base_path or os.path.dirname(os.path.abspath(__file__))
        self.transactions_dir = os.path.join(self.base_path, "Transactions")
        self.registry_file = os.path.join(self.base_path, registry_file)
        self.processed_files = self._load_registry()
        
        print(f"✓ Pipeline incremental inicializado")
        print(f"  - Base path: {self.base_path}")
        print(f"  - Transactions dir: {self.transactions_dir}")
        print(f"  - Registry: {self.registry_file}")
    
    def _load_registry(self):
        
        if os.path.exists(self.registry_file):
            with open(self.registry_file, 'r') as f:
                registry = json.load(f)
                print(f"\n✓ Registro cargado: {len(registry)} archivos procesados previamente")
                return registry
        else:
            print(f"\n⚠️  No existe registro previo. Creando nuevo registro.")
            return {}
    
    def _save_registry(self):
       
        with open(self.registry_file, 'w') as f:
            json.dump(self.processed_files, f, indent=2)
        print(f"✓ Registro actualizado: {len(self.processed_files)} archivos")
    
    def detect_new_files(self):
       
        print("\n" + "=" * 80)
        print("DETECTANDO NUEVOS ARCHIVOS")
        print("=" * 80)
        
        if not os.path.exists(self.transactions_dir):
            print(f"⚠️  Directorio de transacciones no encontrado: {self.transactions_dir}")
            return []
        
        
        all_files = [f for f in os.listdir(self.transactions_dir) 
                     if f.endswith('_Tran.csv')]
        
      
        new_files = []
        for filename in all_files:
            filepath = os.path.join(self.transactions_dir, filename)
            file_stats = os.stat(filepath)
            
           
            if filename not in self.processed_files:
                new_files.append(filename)
                print(f"   Nuevo: {filename}")
            elif file_stats.st_mtime > self.processed_files[filename].get('last_modified', 0):
                new_files.append(filename)
                print(f"   Modificado: {filename}")
        
        if not new_files:
            print(f"\n✓ No hay archivos nuevos. Total archivos: {len(all_files)}")
        else:
            print(f"\n✓ Archivos nuevos detectados: {len(new_files)}")
        
        return new_files
    
    def get_store_id_from_filename(self, filename):
        
        return int(filename.split('_')[0])
    
    def process_new_file(self, spark, filename):
        
        print(f"\n Procesando archivo: {filename}")
        
        filepath = os.path.join(self.transactions_dir, filename)
        store_id = self.get_store_id_from_filename(filename)
        
        
        from pyspark.sql.types import StructType, StructField, StringType, IntegerType
        schema = StructType([
            StructField("date", StringType(), True),
            StructField("store_id", IntegerType(), True),
            StructField("customer_id", IntegerType(), True),
            StructField("products", StringType(), True)
        ])
        
        
        df = spark.read \
            .option("delimiter", "|") \
            .option("header", "false") \
            .schema(schema) \
            .csv(filepath)
        
       
        from pyspark.sql.functions import to_date
        df = df.withColumn("date", to_date(col("date"), "yyyy-MM-dd"))
        
        count = df.count()
        print(f"  ✓ {count:,} transacciones cargadas de tienda {store_id}")
        
      
        self.processed_files[filename] = {
            'store_id': store_id,
            'processed_date': datetime.now().isoformat(),
            'last_modified': os.stat(filepath).st_mtime,
            'record_count': count
        }
        
        return df
    
    def run_incremental_analysis(self, new_transactions_df, categories_df, product_category_df):
       
        print("\n" + "=" * 80)
        print("ANÁLISIS INCREMENTAL SIMPLIFICADO")
        print("=" * 80)

        results = {}

        
        print("\n[1/3] Estadísticas Diarias...")
        try:
            daily_stats = new_transactions_df.groupBy('date').agg({
                'customer_id': 'count',
                'quantity': 'sum',
                'price': 'sum'
            }).withColumnRenamed('count(customer_id)', 'num_transactions') \
             .withColumnRenamed('sum(quantity)', 'total_products') \
             .withColumnRenamed('sum(price)', 'total_revenue')

            results['daily_stats'] = daily_stats.toPandas()
            print(f"   ✓ {len(results['daily_stats'])} días analizados")
        except Exception as e:
            print(f"    Error en estadísticas diarias: {e}")
            results['daily_stats'] = None

        
        print("\n[2/3] Análisis de Clientes...")
        try:
            customer = CustomerAnalysis(new_transactions_df.sql_ctx.sparkSession, new_transactions_df)
            freq_stats = customer.purchase_frequency_analysis()
            results['customer_frequency'] = freq_stats
            print("   ✓ Análisis de frecuencia completado")
        except Exception as e:
            print(f"    Error en análisis de clientes: {e}")
            results['customer_frequency'] = None

       
        print("\n[3/3] Top Productos...")
        try:
            top_products = new_transactions_df.groupBy('product_id').agg({
                'quantity': 'sum',
                'price': 'sum'
            }).withColumnRenamed('sum(quantity)', 'total_quantity') \
             .withColumnRenamed('sum(price)', 'total_revenue') \
             .orderBy('total_quantity', ascending=False) \
             .limit(10)

            results['top_products'] = top_products.toPandas()
            print(f"   ✓ Top {len(results['top_products'])} productos identificados")
        except Exception as e:
            print(f"   ⚠️ Error en top productos: {e}")
            results['top_products'] = None

        
        try:
            
            transactions_with_categories = new_transactions_df.join(
                product_category_df, 'product_id', 'left'
            ).join(
                categories_df, 'category_id', 'left'
            )

            top_categories = transactions_with_categories.groupBy('category_id', 'category_name').agg({
                'quantity': 'sum',
                'price': 'sum'
            }).withColumnRenamed('sum(quantity)', 'total_quantity') \
             .withColumnRenamed('sum(price)', 'total_revenue') \
             .orderBy('total_quantity', ascending=False) \
             .limit(10)

            results['top_categories'] = top_categories.toPandas()
            print(f"   ✓ Top {len(results['top_categories'])} categorías identificadas")
        except Exception as e:
            print(f"    Error en top categorías: {e}")
            results['top_categories'] = None

        print("\n✓ Análisis incremental simplificado completado")

        return results
    
    def merge_with_historical(self, spark, new_files):
       
        print("\n" + "=" * 80)
        print("COMBINANDO DATOS NUEVOS CON HISTÓRICOS")
        print("=" * 80)
        
        
        loader = DataLoader(spark)
        all_transactions = loader.load_transactions()
        
        historical_count = all_transactions.count()
        print(f"\n✓ Transacciones históricas: {historical_count:,}")
        
        
        new_dfs = []
        total_new = 0
        
        for filename in new_files:
            df = self.process_new_file(spark, filename)
            new_dfs.append(df)
            total_new += df.count()
        
        
        if new_dfs:
            combined_df = all_transactions
            for df in new_dfs:
                combined_df = combined_df.union(df)
            
            print(f"\n✓ Nuevas transacciones: {total_new:,}")
            print(f"✓ Total transacciones: {combined_df.count():,}")
            
            return combined_df
        else:
            print(f"\n⚠️  No hay nuevos datos para combinar")
            return all_transactions
    
    def export_incremental_report(self, results, output_dir="incremental_reports"):
        
        print(f"\n📊 Exportando reporte incremental...")
        
        
        report_dir = os.path.join(self.base_path, output_dir)
        if not os.path.exists(report_dir):
            os.makedirs(report_dir)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        
        for key, df in results.items():
            if df is not None:
                filename = f"{timestamp}_{key}.csv"
                filepath = os.path.join(report_dir, filename)
                df.toPandas().to_csv(filepath, index=False)
                print(f"  ✓ {filename}")
        
        print(f"\n✓ Reporte exportado a: {report_dir}")
    
    def run(self, auto_process=True, export_report=True):
        
        print("\n" + "=" * 80)
        print("PIPELINE INCREMENTAL - TUCARRITO.COM")
        print("=" * 80)
        print(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
       
        new_files = self.detect_new_files()
        
        if not new_files:
            print("\n✓ No hay archivos nuevos que procesar")
            return None
        
        if not auto_process:
            response = input(f"\n¿Procesar {len(new_files)} archivo(s) nuevo(s)? (s/n): ")
            if response.lower() != 's':
                print("Procesamiento cancelado")
                return None
        
       
        spark = create_spark_session("Incremental_Pipeline")
        
        try:
            
            loader = DataLoader(spark)
            categories = loader.load_categories()
            product_category = loader.load_product_category()
            
           
            new_transactions = None
            for filename in new_files:
                df = self.process_new_file(spark, filename)
                if new_transactions is None:
                    new_transactions = df
                else:
                    new_transactions = new_transactions.union(df)
            
           
            results = self.run_incremental_analysis(
                new_transactions, 
                categories, 
                product_category
            )
            
           
            self._save_registry()
            
           
            if export_report:
                self.export_incremental_report(results)
            
            print("\n" + "=" * 80)
            print("✓ PIPELINE INCREMENTAL COMPLETADO")
            print("=" * 80)
            
            return results
            
        finally:
            spark.stop()
            print("\nSpark Session finalizada")


def watch_directory(base_path=None, interval=60):
    
    import time
    
    pipeline = IncrementalPipeline(base_path)
    
    print("\n" + "=" * 80)
    print("MODO WATCH - MONITOREO CONTINUO")
    print("=" * 80)
    print(f"Intervalo de verificación: {interval} segundos")
    print("Presiona Ctrl+C para detener")
    print("=" * 80)
    
    try:
        while True:
            print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Verificando nuevos archivos...")
            
            new_files = pipeline.detect_new_files()
            
            if new_files:
                print(f"\n🔔 Nuevos archivos detectados! Iniciando procesamiento...")
                pipeline.run(auto_process=True, export_report=True)
            else:
                print("✓ Sin cambios")
            
            print(f"\nPróxima verificación en {interval} segundos...")
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print("\n\n Monitoreo detenido por el usuario")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--watch":
        
        interval = int(sys.argv[2]) if len(sys.argv) > 2 else 60
        watch_directory(interval=interval)
    else:
        
        pipeline = IncrementalPipeline()
        pipeline.run(auto_process=True, export_report=True)
