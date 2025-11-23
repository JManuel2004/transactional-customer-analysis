
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType
from pyspark.sql.functions import col, split, explode, to_date
import os

class DataLoader:
   
    
    def __init__(self, spark):
       
        self.spark = spark
        self.base_path = os.path.dirname(os.path.abspath(__file__))
        
    def load_categories(self):
        
        schema = StructType([
            StructField("category_id", IntegerType(), True),
            StructField("category_name", StringType(), True)
        ])
        
        path = os.path.join(self.base_path, "Products", "Categories.csv")
        
        df = self.spark.read \
            .option("delimiter", "|") \
            .option("header", "false") \
            .schema(schema) \
            .csv(path)
        
     
        df = df.filter(col("category_id").isNotNull())
        
        print(f"✓ Categorías cargadas: {df.count()} registros")
        return df
    
    def load_product_category(self):
       
        schema = StructType([
            StructField("product_code", StringType(), True),
            StructField("category_id", StringType(), True)
        ])
        
        path = os.path.join(self.base_path, "Products", "ProductCategory.csv")
        
        df = self.spark.read \
            .option("delimiter", "|") \
            .option("header", "false") \
            .schema(schema) \
            .csv(path)
        
        # Filtrar header y convertir tipos
        df = df.filter((col("product_code") != "v.Code_pr") & 
                       (col("category_id") != "v.code"))
        
        df = df.withColumn("product_code", col("product_code").cast(IntegerType())) \
               .withColumn("category_id", col("category_id").cast(IntegerType())) \
               .filter(col("product_code").isNotNull() & col("category_id").isNotNull())
        
        print(f"✓ Producto-Categoría cargado: {df.count()} registros")
        return df
    
    def load_transactions(self, store_ids=None):
        
        if store_ids is None:
            store_ids = [102, 103, 107, 110]
        
        schema = StructType([
            StructField("date", StringType(), True),
            StructField("store_id", IntegerType(), True),
            StructField("customer_id", IntegerType(), True),
            StructField("products", StringType(), True)
        ])
        
        all_transactions = []
        
        for store_id in store_ids:
            path = os.path.join(self.base_path, "Transactions", f"{store_id}_Tran.csv")
            
            if os.path.exists(path):
                df = self.spark.read \
                    .option("delimiter", "|") \
                    .option("header", "false") \
                    .schema(schema) \
                    .csv(path)
                
                all_transactions.append(df)
                print(f"  - Transacciones tienda {store_id} cargadas: {df.count()} registros")
        
        
        if all_transactions:
            transactions_df = all_transactions[0]
            for df in all_transactions[1:]:
                transactions_df = transactions_df.union(df)
            
            
            transactions_df = transactions_df.withColumn(
                "date", 
                to_date(col("date"), "yyyy-MM-dd")
            )
            
            print(f"\n✓ Total transacciones cargadas: {transactions_df.count()} registros")
            return transactions_df
        else:
            raise FileNotFoundError("No se encontraron archivos de transacciones")
    
    def load_all_data(self):
        
        print("=" * 80)
        print("CARGANDO DATASETS CON PYSPARK")
        print("=" * 80)
        
        categories = self.load_categories()
        product_category = self.load_product_category()
        transactions = self.load_transactions()
        
        print("\n" + "=" * 80)
        print("✓ TODOS LOS DATOS CARGADOS EXITOSAMENTE")
        print("=" * 80)
        
        return categories, product_category, transactions

def load_all_data(spark):
    
    loader = DataLoader(spark)
    categories, product_category, transactions = loader.load_all_data()
    
    return {
        'transactions': transactions,
        'categories': categories,
        'product_category': product_category
    }

