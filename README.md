# Predicción de Default Crediticio

Flujo de Machine Learning supervisado para predecir el incumplimiento de pago en tarjetas de crédito (`default payment next month`) sobre un conjunto de datos desbalanceado (**22,1%** de clase positiva). Se entrenaron, validaron (5-fold Stratified K-Fold) y optimizaron seis algoritmos de clasificación con el objetivo de maximizar el **F1-score** y la detección de casos de default (**Recall**).

## Modelo Ganador

**HistGradientBoosting (ajustado)** obtuvo el mejor equilibrio global entre detección de verdaderos positivos y capacidad de generalización:
* **Test Recall:** `0,616` (818 / 1.327 casos de default detectados).
* **Test F1-Score:** `0,540` (con una brecha mínima de sobreajuste Train–Test de solo `0,026`: `0,566` vs `0,540`).

**Mención destacada (Segundo lugar):** **Random Forest (aj# Predicción de Default Crediticio

Flujo de Machine Learning supervisado para predecir el incumplimiento de pago en tarjetas de crédito (`default payment next month`) sobre un conjunto de datos desbalanceado (**22,1%** de clase positiva). Se entrenaron, validaron (5-fold Stratified K-Fold) y optimizaron seis algoritmos de clasificación con el objetivo de maximizar el **F1-score** y la detección de casos de default (**Recall**).

## Modelo Ganador

**HistGradientBoosting (ajustado)** obtuvo el mejor equilibrio global entre detección de verdaderos positivos y capacidad de generalización:
- **Test Recall:** `0,616` (818 / 1.327 casos de default detectados).
- **Test F1-Score:** `0,540` (con una brecha mínima de sobreajuste Train–Test de solo `0,026`: `0,566` vs `0,540`).

**Mención destacada (Segundo lugar):** **Random Forest (ajustado)** logró el **F1-Score más alto en test (`0,542`)**, mejor **Precision (`0,504`)** y mayor **CV F1 ajustado (`0,5449`)**, aunque con una brecha Train–Test más amplia (`0,063`: `0,605` vs `0,542`).

## Comparación de Modelos

| Modelo | Ajuste Principal | Test Precision | Test Recall | Test F1-Score | CV F1 (Ajustado) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** *(Ganador)* | `RandomizedSearchCV` (`class_weight`, `l2_regularization`) | `0,481` | **`0,616`** | `0,540` | `0,5419` |
| **Random Forest** *(2.º lugar)* | `RandomizedSearchCV` (`class_weight`, `max_depth`) | **`0,504`** | `0,587` | **`0,542`** | **`0,5449`** |
| **SVM (RBF)** | `GridSearchCV` (submuestra estratificada de 8.000 filas) | 0.485 | 0.562 | 0.521 | `0,5367` |
| **Logistic Regression (Ajustado)** | `TunedThresholdClassifierCV` (umbral `0,29`) | 0.538 | 0.466 | 0.886 | `0,5137` |
| **Logistic Regression (Base)** | Umbral por defecto (`0,50`) | 0.692 | `0,244` | `0,361` | 0.3653 |
| **Gaussian Naive Bayes** | `GridSearchCV` (`var_smoothing`, `priors`) | `0,468` | `0,527` | `0,496` | 0.4798 |
| **KNN** | `GridSearchCV` (`n_neighbors`, `weights`, `p`) | `0,638` | `0,332` | `0,437` | 0.4273 |

### Matriz de Confusión — HistGradientBoosting (Test)

| | Predicted 0 | Predicted 1 |
| :--- | :---: | :---: |
| **Actual 0** | `3.790` | `883` |
| **Actual 1** | `509` | `818` |

## Resumen del Pipeline

1. **EDA y Limpieza:** Revisión de distribuciones, duplicados, valores nulos, *outliers* y correlaciones; estandarización de categorías inválidas en variables demográficas (`54` en estado civil y `345` en educación).
2. **Preprocesamiento:** `ColumnTransformer` con `OneHotEncoder(handle_unknown="ignore")` para variables categóricas (`SEX`, `EDUCATION`, `MARRIAGE`) y `StandardScaler` para variables numéricas dentro de `Pipeline`s de `scikit-learn` para evitar fuga de datos (*data leakage*).
3. **Validación y Optimización:** División estratificada 80/20 (*train/test*), validación cruzada estratificada de 5 pliegues (`StratifiedKFold`) y búsqueda de hiperparámetros optimizando `f1`.

## Tecnologías

- **Python**, **scikit-learn**, **pandas**, **NumPy**, **Matplotlib**, **openpyxl**

## Ejecución

```bash
pip install pandas numpy scikit-learn openpyxl matplotlib
python main.py
