from pathlib import Path
import json
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
MODELOS = ROOT / 'modelos'
CATEGORICAS = ['entidad', 'tipo_evento']
NUMERICAS = ['mes_seno', 'mes_coseno', 'rezago_1', 'rezago_2',
             'rezago_3', 'promedio_3']
VARIABLES = CATEGORICAS + NUMERICAS


def crear_variables(base):
    df = base.copy()
    df['fecha'] = pd.to_datetime(dict(year=df.anio, month=df.mes, day=1))
    df = df.sort_values(CATEGORICAS + ['fecha']).reset_index(drop=True)
    if df.duplicated(CATEGORICAS + ['fecha']).any():
        raise ValueError('Existen registros duplicados.')
    if not df['eventos'].ge(0).all():
        raise ValueError('Hay valores de eventos invalidos.')
    fechas = pd.date_range(df.fecha.min(), df.fecha.max(), freq='MS')
    for _, grupo in df.groupby(CATEGORICAS):
        if not pd.DatetimeIndex(grupo.fecha).equals(fechas):
            raise ValueError('Hay meses faltantes en una serie.')
    grupos = df.groupby(CATEGORICAS)['eventos']
    for n in (1, 2, 3):
        df[f'rezago_{n}'] = grupos.shift(n)
    df['promedio_3'] = df[['rezago_1', 'rezago_2', 'rezago_3']].mean(axis=1)
    df['mes_seno'] = np.sin(2 * np.pi * (df.mes - 1) / 12)
    df['mes_coseno'] = np.cos(2 * np.pi * (df.mes - 1) / 12)
    return df.dropna(subset=VARIABLES).reset_index(drop=True)


def crear_modelo(nombre):
    pre = ColumnTransformer([
        ('categorias', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAS),
        ('numericas', StandardScaler(), NUMERICAS)
    ])
    if nombre == 'Random Forest':
        regresor = RandomForestRegressor(n_estimators=200, min_samples_leaf=4,
                                        random_state=42, n_jobs=2)
    elif nombre == 'Ridge':
        regresor = Ridge(alpha=10.0)
    else:
        raise ValueError('Modelo desconocido')
    # Logaritmo para reducir el efecto de valores extremos.
    return Pipeline([
        ('preprocesamiento', pre),
        ('regresor', TransformedTargetRegressor(regressor=regresor,
                                                func=np.log1p, inverse_func=np.expm1))
    ])


def predecir(modelo, X):
    return np.maximum(0, modelo.predict(X))


def metricas(y, pred):
    return {'MAE': float(mean_absolute_error(y, pred)),
            'RMSE': float(np.sqrt(mean_squared_error(y, pred))),
            'R2': float(r2_score(y, pred))}


def mostrar(nombre, resultado):
    print(f"{nombre:<22} MAE: {resultado['MAE']:9.2f}  "
          f"RMSE: {resultado['RMSE']:9.2f}  R2: {resultado['R2']:8.4f}")


def main():
    print('MIGRAPREDICT MX - ENTRENAMIENTO PREDICTIVO')
    base = pd.read_csv(DATA / 'migracion_historica.csv', encoding='utf-8-sig')
    df = crear_variables(base)
    train = df[df.anio <= 2024]
    val = df[df.anio == 2025]
    test = df[df.anio == 2026]
    if any(len(x) == 0 for x in [train, val, test]):
        raise ValueError('Faltan datos en uno de los periodos de evaluacion.')
    print(f'Filas entrenamiento: {len(train):,}')
    print(f'Filas validacion: {len(val):,}')
    print(f'Filas prueba: {len(test):,}')

    print('\nVALIDACION 2025 - pronosticos de un mes')
    resultados = {}
    referencia_val = metricas(val.eventos, val.rezago_1)
    mostrar('Referencia: ultimo mes', referencia_val)
    for nombre in ['Random Forest', 'Ridge']:
        modelo = crear_modelo(nombre)
        modelo.fit(train[VARIABLES], train.eventos)
        resultados[nombre] = metricas(val.eventos, predecir(modelo, val[VARIABLES]))
        mostrar(nombre, resultados[nombre])
    elegido = min(resultados, key=lambda n: resultados[n]['MAE'])
    print(f'\nModelo seleccionado por MAE de validacion: {elegido}')

    # Reentrenamiento hasta diciembre de 2025. El modelo no ve las
    # etiquetas de 2026 durante el ajuste. Los rezagos usan datos reales
    # de meses anteriores: prueba de un paso con historial actualizado.
    train_val = df[df.anio <= 2025]
    modelo = crear_modelo(elegido)
    modelo.fit(train_val[VARIABLES], train_val.eventos)
    pred = predecir(modelo, test[VARIABLES])
    prueba = metricas(test.eventos, pred)
    referencia = metricas(test.eventos, test.rezago_1)
    print('\nPRUEBA 2026 - pronosticos de un mes')
    mostrar(elegido, prueba)
    mostrar('Referencia: ultimo mes', referencia)
    if prueba['MAE'] >= referencia['MAE']:
        print('AVISO: el modelo no supera la referencia simple en MAE de prueba.')

    MODELOS.mkdir(exist_ok=True)
    comparacion = test[['anio', 'mes', 'entidad', 'tipo_evento', 'eventos']].copy()
    comparacion['prediccion'] = pred
    comparacion['referencia_ultimo_mes'] = test.rezago_1.to_numpy()
    comparacion.to_csv(DATA / 'predicciones_prueba.csv', index=False, encoding='utf-8-sig')

    # Modelo de uso final: ajustado con todos los meses ya observados.
    # Las metricas guardadas pertenecen a la prueba anterior, no a este ajuste.
    final = crear_modelo(elegido)
    final.fit(df[VARIABLES], df.eventos)
    joblib.dump({'modelo': final, 'nombre': elegido, 'variables': VARIABLES,
                 'ultimo_mes': df.fecha.max().strftime('%Y-%m'),
                 'sklearn_version': sklearn.__version__}, MODELOS / 'modelo_migracion.joblib')
    info = {'modelo': elegido, 'validacion': resultados,
            'referencia_validacion': referencia_val, 'prueba': prueba,
            'referencia_prueba': referencia, 'ultimo_mes': df.fecha.max().strftime('%Y-%m'),
            'filas_entrenamiento': len(train), 'filas_validacion': len(val),
            'filas_prueba': len(test), 'evaluacion': 'Un mes adelante con historial real actualizado'}
    (MODELOS / 'metricas.json').write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\nArchivos generados:')
    print('modelos/modelo_migracion.joblib')
    print('modelos/metricas.json')
    print('data/predicciones_prueba.csv')
    print('Entrenamiento finalizado correctamente.')


if __name__ == '__main__':
    main()

                                