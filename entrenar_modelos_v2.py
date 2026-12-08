"""MigraPredict MX 2.0: comparacion temporal e intervalos predictivos.
Ejecutar desde el proyecto original. No modifica los artefactos de v1.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from entrenar_modelo import crear_variables, crear_modelo, metricas, VARIABLES, CATEGORICAS, NUMERICAS

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'modelos_v2'
NOMBRES = ['Ultimo mes', 'Random Forest', 'Ridge', 'Gradient Boosting']
CUANTILES = (0.10, 0.50, 0.90)


def boosting(cuantil=None):
    """Aprende sobre log(1+eventos); los cuantiles conservan su orden teorico."""
    pre = ColumnTransformer([
        ('categorias', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAS),
        ('numericas', 'passthrough', NUMERICAS)
    ])
    opciones = dict(n_estimators=150, learning_rate=0.05, max_depth=3,
                    min_samples_leaf=8, random_state=42)
    if cuantil is None:
        modelo = GradientBoostingRegressor(loss='squared_error', **opciones)
    else:
        modelo = GradientBoostingRegressor(loss='quantile', alpha=cuantil, **opciones)
    return Pipeline([('preprocesamiento', pre), ('regresor',
        TransformedTargetRegressor(regressor=modelo, func=np.log1p, inverse_func=np.expm1))])


def ajustar(nombre, train):
    if nombre == 'Ultimo mes':
        return None
    modelo = boosting() if nombre == 'Gradient Boosting' else crear_modelo(nombre)
    return modelo.fit(train[VARIABLES], train.eventos)


def predecir(modelo, tabla):
    if modelo is None:
        return tabla.rezago_1.to_numpy(dtype=float)
    return np.maximum(0, modelo.predict(tabla[VARIABLES]))


def ajustar_cuantiles(train):
    return {str(q): boosting(q).fit(train[VARIABLES], train.eventos) for q in CUANTILES}


def predecir_cuantiles(modelos, tabla):
    valores = np.column_stack([predecir(modelos[str(q)], tabla) for q in CUANTILES])
    cruces = int(np.sum(np.any(np.diff(valores, axis=1) < 0, axis=1)))
    # Reordenar si las regresiones independientes producen cruces.
    return np.sort(valores, axis=1), cruces


def evaluar_intervalo(y, valores, cruces):
    y = np.asarray(y)
    bajo, mediana, alto = valores.T
    return {'cobertura_nominal': 0.8,
            'cobertura_observada': float(np.mean((y >= bajo) & (y <= alto))),
            'ancho_medio': float(np.mean(alto - bajo)),
            'MAE_mediana': float(np.mean(np.abs(y - mediana))),
            'cruces_corregidos': cruces,
            'filas': len(y)}


def mostrar(nombre, m):
    print(f"{nombre:<20} MAE: {m['MAE']:9.2f}  RMSE: {m['RMSE']:9.2f}  R2: {m['R2']:8.4f}")


def main():
    print('MIGRAPREDICT MX 2.0 - MACHINE LEARNING AVANZADO', flush=True)
    base = pd.read_csv(DATA / 'migracion_historica.csv', encoding='utf-8-sig')
    df = crear_variables(base)
    validacion = []
    # Ventanas expansivas: cada trimestre de 2025 se pronostica con
    # modelos ajustados solo con meses anteriores. Los rezagos son reales.
    for mes in (1, 4, 7, 10):
        inicio = pd.Timestamp(2025, mes, 1)
        fin = inicio + pd.DateOffset(months=3)
        train = df[df.fecha < inicio]
        val = df[(df.fecha >= inicio) & (df.fecha < fin)]
        if train.empty or val.empty:
            raise ValueError('Faltan datos en la ventana de validacion.')
        bloque = val[['fecha', 'anio', 'mes', 'entidad', 'tipo_evento', 'eventos']].copy()
        print(f'Validando {inicio:%Y-%m} a {fin - pd.offsets.MonthBegin(1):%Y-%m}...', flush=True)
        for nombre in NOMBRES:
            bloque[nombre] = predecir(ajustar(nombre, train), val)
        validacion.append(bloque)
    val = pd.concat(validacion, ignore_index=True)
    resultados = {n: metricas(val.eventos, val[n]) for n in NOMBRES}
    print('\nVALIDACION TEMPORAL 2025')
    for nombre, m in resultados.items():
        mostrar(nombre, m)
    elegido = min(NOMBRES, key=lambda n: resultados[n]['MAE'])
    mejor_ml = min(NOMBRES[1:], key=lambda n: resultados[n]['MAE'])
    print(f'\nMejor alternativa por MAE de validacion: {elegido}')
    print(f'Mejor modelo de ML por MAE de validacion: {mejor_ml}')

    train = df[df.anio <= 2025]
    test = df[df.anio == 2026]
    if test.empty:
        raise ValueError('No hay datos para la evaluacion 2026.')
    prueba = test[['fecha', 'anio', 'mes', 'entidad', 'tipo_evento', 'eventos']].copy()
    print('\nEVALUACION RETROSPECTIVA 2026')
    for nombre in NOMBRES:
        prueba[nombre] = predecir(ajustar(nombre, train), test)
    resultados_test = {n: metricas(test.eventos, prueba[n]) for n in NOMBRES}
    for nombre, m in resultados_test.items():
        mostrar(nombre, m)
    print('\nEntrenando cuantiles P10, P50 y P90...', flush=True)
    cuantiles, cruces = predecir_cuantiles(ajustar_cuantiles(train), test)
    prueba[['p10', 'p50', 'p90']] = cuantiles
    intervalo = evaluar_intervalo(test.eventos, cuantiles, cruces)
    print(f"Cobertura nominal: {intervalo['cobertura_nominal']:.0%}")
    print(f"Cobertura observada: {intervalo['cobertura_observada']:.2%}")
    print(f"Ancho medio: {intervalo['ancho_medio']:.2f} eventos")
    print(f"Cruces de cuantiles corregidos: {cruces}")
    print('Nota: 2026 ya se estudio en v1; esta no es una prueba independiente nueva.')

    OUT.mkdir(exist_ok=True)
    val.to_csv(DATA / 'validacion_v2.csv', index=False, encoding='utf-8-sig')
    prueba.to_csv(DATA / 'predicciones_prueba_v2.csv', index=False, encoding='utf-8-sig')
    # Ajuste final para el mes posterior al ultimo dato observado.
    print('\nGuardando modelos finales...', flush=True)
    paquete = {'modelo': ajustar(mejor_ml, df), 'nombre': mejor_ml,
               'alternativa_seleccionada': elegido, 'cuantiles': ajustar_cuantiles(df),
               'variables': VARIABLES, 'ultimo_mes': df.fecha.max().strftime('%Y-%m'),
               'sklearn_version': sklearn.__version__}
    joblib.dump(paquete, OUT / 'modelo_migracion_v2.joblib', compress=3)
    info = {'modelo_ml': mejor_ml, 'alternativa_seleccionada': elegido,
            'validacion': resultados, 'prueba': resultados_test, 'intervalo': intervalo,
            'ultimo_mes': paquete['ultimo_mes'], 'filas_validacion': len(val),
            'filas_prueba': len(test), 'sklearn_version': sklearn.__version__,
            'evaluacion': 'Un mes adelante con rezagos reales; 2025 ventanas trimestrales expansivas; 2026 retrospectiva'}
    (OUT / 'metricas_v2.json').write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\nArchivos generados:')
    for p in [OUT/'modelo_migracion_v2.joblib', OUT/'metricas_v2.json', DATA/'validacion_v2.csv', DATA/'predicciones_prueba_v2.csv']:
        print(p.relative_to(ROOT))
    print('Entrenamiento v2 finalizado correctamente. Los archivos de v1 se conservaron.')


if __name__ == '__main__':
    main()