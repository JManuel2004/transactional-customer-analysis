# Análisis y Modelado Analítico de Transacciones de Supermercado

## Resumen Ejecutivo

El presente proyecto implementa una solución tecnológica integral para el análisis de transacciones de supermercado, desarrollada mediante una aplicación web interactiva utilizando Streamlit y PySpark. La solución procesa un conjunto de datos que incluye 1,108,987 transacciones, permitiendo la extracción de insights valiosos sobre el comportamiento de compra de 131,186 clientes únicos.

### Indicadores Principales

| Indicador | Descripción | Valor Actual |
|-----------|-------------|--------------|
| Total de ventas | Suma total de unidades vendidas | 10,591,793 unidades |
| Número de transacciones | Conteo total de transacciones registradas | 1,108,987 transacciones |
| Número de clientes únicos | Clientes identificados en el sistema | 131,186 clientes |
| Número de productos | Productos únicos en catálogo | 449 productos |
| Número de categorías | Categorías de productos disponibles | 50 categorías |
| Número de tiendas | Puntos de venta operativos | 4 tiendas (102, 103, 107, 110) |

### Métricas Clave por Indicador

#### Total de Ventas
- **Visualización**: Indicador numérico principal en el dashboard
- **Interpretación**: Representa el volumen total de productos comercializados, equivalente a 10.6 millones de unidades vendidas
- **Relevancia**: Base para análisis de demanda y capacidad operativa

#### Número de Transacciones
- **Visualización**: Indicador numérico complementario
- **Interpretación**: Cada registro representa una transacción individual con al menos un producto
- **Relevancia**: Métrica fundamental para análisis de frecuencia de compra

#### Top 10 Productos
- **Visualización**: Gráfico de barras horizontales
- **Metodología**: Ordenamiento por volumen total vendido (suma de cantidades)
- **Productos destacados**:
  - Producto 5: 300,526 unidades
  - Producto 10: 290,313 unidades
  - Producto 3: 269,855 unidades
  - Producto 4: 260,418 unidades
  - Producto 6: 254,644 unidades

#### Top 10 Clientes
- **Visualización**: Gráfico de barras horizontales
- **Metodología**: Ordenamiento por frecuencia de compra (número de transacciones)
- **Clientes destacados**:
  - Cliente 336296: 535 compras
  - Cliente 440157: 163 compras
  - Cliente 806377: 159 compras
  - Cliente 576930: 157 compras
  - Cliente 525328: 149 compras

#### Días Pico de Compra
- **Visualización**: Serie temporal diaria
- **Patrón identificado**: Fluctuaciones regulares con picos en días específicos
- **Período analizado**: Datos históricos completos disponibles
- **Tendencia**: Variabilidad consistente en el volumen diario

#### Categorías Más Rentables
- **Visualización**: Gráfico de pastel y barras
- **Metodología**: Inferencia basada en volumen relativo de ventas
- **Categorías principales**: Análisis basado en los productos más vendidos por categoría

## Visualizaciones Analíticas

### Serie de Tiempo
**Objetivo**: Identificar tendencias y estacionalidad en las ventas diarias.

- **Implementación**: Gráfico de líneas utilizando Plotly
- **Variables**: Fecha vs. número de transacciones diarias
- **Hallazgos**:
  - Patrón consistente de variabilidad semanal
  - Identificación de días de mayor actividad comercial
  - Base para planificación operativa y de inventario

### Boxplot
**Objetivo**: Detectar outliers y comportamientos atípicos en la distribución de compras.

- **Implementación**: Diagramas de caja para distribución de frecuencias por cliente
- **Variables**: Frecuencia de compra por cliente segmentado
- **Hallazgos**:
  - Distribución asimétrica con presencia de clientes de alto valor
  - Identificación de outliers representando clientes VIP
  - Base para estrategias de retención y segmentación premium

### Heatmap de Correlación
**Objetivo**: Explorar relaciones entre variables numéricas clave.

- **Implementación**: Mapa de calor para matriz de correlación
- **Variables analizadas**: Frecuencia, volumen promedio, diversidad de productos
- **Hallazgos**:
  - Correlaciones moderadas entre frecuencia y volumen
  - Relaciones débiles con diversidad de categorías
  - Insights para optimización de estrategias de cross-selling

## Análisis Avanzado

### A. Segmentación de Clientes

**Metodología**: Implementación de algoritmo K-Means para clustering no supervisado.

**Variables utilizadas**:
- Recency (R): Días desde la última compra
- Frequency (F): Número total de transacciones
- Monetary (M): Volumen total de productos comprados

**Proceso de implementación**:
1. **Preprocesamiento**: Normalización de variables mediante StandardScaler
2. **Determinación óptima de K**: Método del codo aplicado sobre suma de errores cuadráticos
3. **Clustering**: Aplicación de K-Means con K óptimo determinado automáticamente
4. **Validación**: Análisis de silueta y estabilidad de clusters

**Resultados de segmentación**:
- **K óptimo**: Determinado mediante método del codo y análisis de silueta
- **Métricas de validación**: Silhouette Score calculado para evaluación de calidad
- **Clusters identificados**: Grupos de clientes con comportamientos similares

**Visualizaciones**:
- Gráficos 2D y 3D de clusters en espacio RFM
- Método del codo para validación de K óptimo
- Distribución de clientes por segmento

### B. Recomendador de Productos

**Metodología**: Sistema híbrido basado en filtrado colaborativo y reglas de asociación.

**Implementación**:
1. **Análisis de co-ocurrencia**: Matriz de productos comprados conjuntamente
2. **Filtrado colaborativo**: Basado en patrones de compra similares
3. **Sistema de puntuación**: Combinación de frecuencia y confianza

**Funcionalidades**:
- **Recomendación por cliente**: Sugerencia de productos basada en historial de compras
- **Recomendación por producto**: Productos complementarios identificados
- **Métricas de evaluación**: Sistema implementado con capacidad de evaluación

**Resultados**:
- Cobertura del catálogo de productos para recomendaciones
- Sistema funcional de sugerencias basado en patrones históricos
- Base para optimización de disposición de productos en tienda

### C. Generación de Nuevos Resultados

**Metodología**: Pipeline incremental automatizado para procesamiento de nuevos datos.

**Arquitectura**:
1. **Detección automática**: Monitoreo de nuevos archivos en directorio Transactions/
2. **Procesamiento incremental**: Integración de nuevos datos con históricos
3. **Generación de reportes**: Análisis automático y exportación de resultados
4. **Registro de procesamiento**: Sistema de control para evitar reprocesamiento

**Funcionalidades implementadas**:
- Detección de archivos nuevos con patrón `*_Tran.csv`
- Procesamiento automático con PySpark
- Generación de reportes CSV: frecuencia de clientes, estadísticas diarias, top productos/categorías
- Actualización automática del registro de archivos procesados

**Beneficios**:
- Escalabilidad para grandes volúmenes de datos
- Actualización automática de análisis
- Mantenimiento de consistencia en métricas históricas



## Conclusiones y Aplicaciones Empresariales

La solución implementada proporciona una base sólida para la toma de decisiones estratégicas en el supermercado, permitiendo:

1. **Optimización de inventario**: Identificación de productos de alta rotación
2. **Segmentación de clientes**: Estrategias personalizadas por grupo de valor
3. **Mejora de recomendaciones**: Aumento de cross-selling y up-selling
4. **Análisis predictivo**: Base para modelos de forecasting de demanda
5. **Escalabilidad**: Capacidad para procesar nuevos datos automáticamente

La arquitectura modular y el uso de tecnologías escalables (PySpark, Streamlit) garantizan la mantenibilidad y extensibilidad del sistema para futuras implementaciones.
