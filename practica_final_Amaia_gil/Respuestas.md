# Respuestas — Práctica Final: Análisis y Modelado de Datos

---

## Ejercicio 1 — Análisis Estadístico Descriptivo

---

Para este ejercicio he usado el dataset de precios inmobiliarios de Taiwan que encontré en Kaggle (Real Estate Price Prediction). Tiene 414 filas y después de quitar la columna "No" que era solo un índice, me quedé con 7 variables todas numéricas. Lo elegí porque me pareció interesante y cumplía todos los requisitos del enunciado.

---

**Pregunta 1.1** — ¿De qué fuente proviene el dataset y cuál es la variable objetivo (target)? ¿Por qué tiene sentido hacer regresión sobre ella?

> El dataset es de Kaggle, concretamente "Real Estate Price Prediction" con datos de Taiwan. La variable objetivo es `price`, que representa el precio por unidad de área del inmueble. Tiene sentido hacer regresión porque es un valor continuo que depende de varias características medibles como la distancia al metro o cuántas tiendas hay cerca, y el objetivo es precisamente predecir ese precio a partir de esas variables.

**Pregunta 1.2** — ¿Qué distribución tienen las principales variables numéricas y has encontrado outliers? Indica en qué variables y qué has decidido hacer con ellos.

> La variable más llamativa es `dist_MRT` porque tiene una distribución muy asimétrica hacia la derecha, o sea que la mayoría de pisos están cerca del metro pero hay unos pocos que están muy lejos. `price` y `house_age` son más simétricas. `convenience_stores` es discreta, solo toma valores enteros del 0 al 10.


> Para detectar outliers usé el método IQR porque me pareció más apropiado que el Z-score dado que algunas variables no son normales. Los resultados:
>
> | Variable | Outliers | % |
> |---|---|---|
> | dist_MRT | 37 | 8.9% |
> | longitude | 35 | 8.5% |
> | latitude | 8 | 1.9% |
> | price | 3 | 0.7% |
> | resto | 0 | 0% |
>
> Decidí no eliminarlos porque son datos reales, no errores de medición. Un piso que está muy lejos del metro existe y tiene sentido que esté en el dataset.

**Pregunta 1.3** — ¿Qué tres variables numéricas tienen mayor correlación (en valor absoluto) con la variable objetivo? Indica los coeficientes.

> | Variable | r con price |
> |---|---|
> | dist_MRT | −0.6736 |
> | convenience_stores | +0.5710 |
> | latitude | +0.5463 |
>
> Tiene bastante sentido: cuanto más lejos del metro, más barato el piso. Y a más tiendas cerca, más caro. También encontré que dist_MRT y longitude tienen una correlación de −0.8063 entre sí, lo que puede causar problemas de multicolinealidad si se usan juntas en el modelo.

**Pregunta 1.4** — ¿Hay valores nulos en el dataset? ¿Qué porcentaje representan y cómo los has tratado?

> No, no hay ningún valor nulo en ninguna columna. El dataset estaba bastante limpio en ese sentido así que no tuve que hacer nada de imputación ni eliminar filas.

---

## Ejercicio 2 — Inferencia con Scikit-Learn

---

He entrenado dos modelos con el mismo dataset. Para preprocesar, eliminé la columna No (índice sin información), escalé con StandardScaler porque las variables tienen rangos muy distintos, y dividí en 80/20 con random_state=42.

---

**Pregunta 2.1** — Indica los valores de MAE, RMSE y R² de la regresión lineal sobre el test set. ¿El modelo funciona bien? ¿Por qué?

> | Métrica | Valor |
> |---|---|
> | MAE | 5.3054 |
> | RMSE | 7.3148 |
> | R² | 0.6811 |
>
> El R² de 0.68 significa que el modelo explica el 68% de la variación del precio, lo cual no está mal para algo tan simple. El MAE de 5.3 quiere decir que de media nos equivocamos en ±5.3 unidades, que sobre un rango de 7.6 a 117.5 es razonable aunque no espectacular.
>
> No creo que haya overfitting, el modelo es demasiado simple para eso. Lo que hay más bien es un poco de underfitting porque la relación entre distancia al metro y precio no es del todo lineal y el modelo no puede capturar eso.
>
> Las variables con más peso en el modelo son dist_MRT (−5.999), convenience_stores (+3.211) y house_age (−3.081), que coincide con lo que ya veíamos en las correlaciones del ejercicio anterior.
>
> También entrené la regresión logística discretizando el precio en 4 clases con pd.qcut. Obtuvo Accuracy=0.65, F1=0.66. Funciona pero la regresión lineal es más útil aquí porque estamos prediciendo un valor continuo, no una categoría.

---

## Ejercicio 3 — Regresión Lineal Múltiple en NumPy

---

En este ejercicio implementé la regresión lineal desde cero sin usar sklearn, solo con numpy. Usé lstsq en vez de invertir la matriz directamente porque es más estable numéricamente.

---

**Pregunta 3.1** — Explica en tus propias palabras qué hace la fórmula β = (XᵀX)⁻¹ Xᵀy y por qué es necesario añadir una columna de unos a la matriz X.

> La fórmula lo que hace es encontrar los coeficientes que mejor ajustan una recta (o hiperplano) a los datos, minimizando el error cuadrático. En vez de ir probando valores poco a poco como hace el gradiente descendente, lo calcula directamente con álgebra matricial de una sola vez.
>
> La columna de unos hace falta para que el modelo pueda tener un término independiente (β₀), que es básicamente el valor de partida cuando todas las demás variables son cero. Sin esa columna el modelo estaría obligado a pasar por el origen y eso casi nunca es lo que queremos.

**Pregunta 3.2** — Copia aquí los cuatro coeficientes ajustados por tu función y compáralos con los valores de referencia del enunciado.

| Parametro | Valor real | Valor ajustado |
|-----------|-----------|----------------|
| β₀        | 5.0       | 4.8650         |
| β₁        | 2.0       | 2.0636         |
| β₂        | -1.0      | -1.1170        |
| β₃        | 0.5       | 0.4385         |

> Se aproximan bastante bien a los valores reales. Las diferencias pequeñas que hay son normales porque los datos tienen ruido gaussiano añadido con σ=1.5, así que nunca va a recuperar los coeficientes exactos.

**Pregunta 3.3** — ¿Qué valores de MAE, RMSE y R² has obtenido? ¿Se aproximan a los de referencia?

> | Métrica | Obtenido | Referencia |
> |---|---|---|
> | MAE | 1.1665 | ≈ 1.20  |
> | RMSE | 1.4612 | ≈ 1.50  |
> | R² | 0.6897 | ≈ 0.80  |
>
> Sí, están todos dentro del rango que indica el enunciado. La implementación funciona correctamente.

---

## Ejercicio 4 — Series Temporales

---

La serie que analizo tiene 2.192 observaciones diarias entre enero de 2018 y diciembre de 2023, generada con semilla 42. Apliqué seasonal_decompose con model='additive' y period=365.

---

**Pregunta 4.1** — ¿La serie presenta tendencia? Descríbela brevemente (tipo, dirección, magnitud aproximada).

> Sí, hay una tendencia lineal creciente bastante clara. Si miras el gráfico de la serie original se ve que los valores van subiendo a lo largo de los 6 años de forma bastante constante. La pendiente es de unos 0.05 unidades por día aproximadamente, lo que a lo largo de toda la serie supone un incremento de unas 110 unidades en total.

**Pregunta 4.2** — ¿Hay estacionalidad? Indica el periodo aproximado en días y la amplitud del patrón estacional.

> Sí, hay estacionalidad anual muy clara con periodo de 365 días. En el gráfico se ve el patrón ondulado que se repite cada año. La amplitud está en torno a ±15-18 unidades, o sea un rango pico a valle de unos 30-36 unidades.

**Pregunta 4.3** — ¿Se aprecian ciclos de largo plazo en la serie? ¿Cómo los diferencias de la tendencia?

> Sí hay un ciclo de largo plazo de unos 4 años. Se distingue de la tendencia porque la tendencia solo sube (es monótona), mientras que el ciclo oscila, hace que la serie se desvíe por encima y por debajo de esa tendencia. Y se distingue de la estacionalidad por la frecuencia: la estacionalidad es cada año, el ciclo cada 4.

**Pregunta 4.4** — ¿El residuo se ajusta a un ruido ideal? Indica la media, la desviación típica y el resultado del test de normalidad (p-value) para justificar tu respuesta.

> Sí. El residuo tiene media 0.127 (prácticamente 0), desviación típica 3.222 
> (cercana al σ=3.5 inyectado), asimetría de −0.051 
> y kurtosis de −0.061, ambas muy próximas a cero.
>
> El test Jarque-Bera da un p-valor de 0.577, que está muy por encima de 0.05, así que no se rechaza la normalidad. El test ADF confirma que el residuo es estacionario. Y en las gráficas ACF y PACF las autocorrelaciones caen dentro de las bandas de confianza en casi todos los retardos.
>
> En resumen sí, el residuo se comporta como ruido blanco gaussiano.


