import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# Carga de datos
df = pd.read_csv('insurance.csv')

# Preparación de datos
X = df.drop('charges', axis=1)
y = df['charges']

categories = ['sex', 'smoker', 'region']
numerical = ['age', 'bmi', 'children']

# Crear pipelines de preprocesamiento
num_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Combinar transformadores de preprocesamiento
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, numerical),
        ('cat', cat_transformer, categories)
    ],
    remainder='passthrough'
)

# División de datos en conjuntos de entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=25)

# Crear y entrenar el modelo
aplhas_to_test = np.arange(15, 35, 1)

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('poly_features', PolynomialFeatures(degree=2, include_bias=False)),
    ('regressor', RidgeCV(alphas=aplhas_to_test))
])

model.fit(X_train, y_train)

# Predicciones
y_pred = model.predict(X_test)

# Cálculo del error del modelo (MSE)
mse = mean_squared_error(y_test, y_pred)

print(f"Valor del Error Cuadrático Medio MSE: {mse}")

# Verificar si modelo cumple con el requisito de error menor a 19,000,000
if mse <= 19000000:
    print("El modelo cumplé con el requisito de pérdida")
else:
    print("El modelo NO cumple con el requisito")

# Creación del reporte
results_df = pd.DataFrame({'Actual_Charges': y_test, 'Predicted_Charges': y_pred})
results_df.to_csv('prediction_report.csv', index=False)

print("\nReporte final 'prediction_report.csv' generado con el modelo optimizado.")