from pathlib import Path
import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn

ROOT = Path(__file__).resolve().parent
MESES = ['Enero', 'Febrero', 'Marzo', 'Abril', 'Mayo', 'Junio',
         'Julio', 'Agosto', 'Septiembre', 'Octubre', 'Noviembre', 'Diciembre']


def cargar_datos(root=ROOT):
    base = pd.read_csv(root / 'data' / 'migracion_historica.csv')
    validacion = pd.read_csv(root / 'data' / 'validacion_v2.csv')
    prueba = pd.read_csv(root / 'data' / 'predicciones_prueba_v2.csv')
    info = json.loads((root / 'modelos_v2' / 'metricas_v2.json').read_text(encoding='utf-8'))
    if info['sklearn_version'] != sklearn.__version__:
        raise ValueError('La version de Scikit-learn no coincide con la del entrenamiento V2.')
    paquete = joblib.load(root / 'modelos_v2' / 'modelo_migracion_v2.joblib')
    for tabla in (base, validacion, prueba):
        tabla['fecha'] = pd.to_datetime(dict(year=tabla.anio, month=tabla.mes, day=1))
    if base.fecha.max().strftime('%Y-%m') != paquete['ultimo_mes']:
        raise ValueError('La base historica no coincide con el periodo del modelo V2.')
    return base, validacion, prueba, info, paquete


def pronosticar(base, paquete, entidad, tipo):
    serie = base[(base.entidad == entidad) & (base.tipo_evento == tipo)].sort_values('fecha')
    ultimos = serie.tail(3)
    if len(ultimos) != 3 or not pd.DatetimeIndex(ultimos.fecha).equals(
        pd.date_range(end=base.fecha.max(), periods=3, freq='MS')
    ):
        raise ValueError('No hay tres meses consecutivos de historial actualizado.')
    siguiente = base.fecha.max() + pd.offsets.MonthBegin(1)
    r3, r2, r1 = map(float, ultimos.eventos)
    angulo = 2 * np.pi * (siguiente.month - 1) / 12
    entrada = pd.DataFrame([dict(entidad=entidad, tipo_evento=tipo,
        mes_seno=np.sin(angulo), mes_coseno=np.cos(angulo), rezago_1=r1,
        rezago_2=r2, rezago_3=r3, promedio_3=(r1+r2+r3)/3)])
    X = entrada[paquete['variables']]
    pred = float(np.maximum(0, paquete['modelo'].predict(X)[0]))
    bruto = np.array([float(np.maximum(0, paquete['cuantiles'][str(q)].predict(X)[0]))
                      for q in (0.1, 0.5, 0.9)])
    bajo, central, alto = np.sort(bruto)
    return siguiente, pred, r1, float(bajo), float(central), float(alto)


def grafica_pronostico(serie, fecha, pred, bajo, central, alto):
    historia = serie.tail(12)
    fig = go.Figure()
    fig.add_scatter(x=historia.fecha, y=historia.eventos, mode='lines+markers',
                    name='Historico observado', line=dict(color='#16796D'))
    fig.add_scatter(x=[fecha], y=[central], mode='markers', name='Mediana P50',
                    marker=dict(color='#9C681D', size=10),
                    error_y=dict(type='data', symmetric=False, array=[alto-central],
                                 arrayminus=[central-bajo], color='#9C681D', thickness=2, width=9))
    fig.add_scatter(x=[fecha], y=[pred], mode='markers', name='Modelo ML puntual',
                    marker=dict(color='#426B9C', symbol='diamond', size=10))
    fig.update_layout(xaxis_title='Mes', yaxis_title='Eventos')
    return estilo_grafica(fig)


def grafica_intervalo(tabla):
    fig = go.Figure()
    fig.add_scatter(x=tabla.fecha, y=tabla.p10, mode='lines', line=dict(width=0),
                    showlegend=False, hoverinfo='skip')
    fig.add_scatter(x=tabla.fecha, y=tabla.p90, mode='lines', line=dict(width=0),
                    fill='tonexty', fillcolor='rgba(184,139,58,0.20)', name='P10–P90')
    fig.add_scatter(x=tabla.fecha, y=tabla.p50, mode='lines+markers', name='P50',
                    line=dict(color='#9C681D'))
    fig.add_scatter(x=tabla.fecha, y=tabla.eventos, mode='lines+markers', name='Observado',
                    line=dict(color='#16796D'))
    fig.update_layout(xaxis_title='Mes', yaxis_title='Eventos')
    return estilo_grafica(fig)


GROQ_MODEL = 'openai/gpt-oss-20b'

ESTILO = """
<style>
.block-container {max-width: 1450px; padding-top: 2.5rem; padding-bottom: 2rem;}
.migra-hero {
    background: linear-gradient(115deg, #123D35 0%, #18584B 65%, #226D5E 100%);
    border: 1px solid #285C50; border-left: 6px solid #D5AF69;
    border-radius: 16px; padding: 28px 30px; margin-bottom: 12px;
    color: #FFFFFF; box-shadow: 0 5px 16px rgba(18,61,53,.09);
}
.migra-hero h1 {font-size: clamp(2rem, 4vw, 3rem); color: #FFFFFF; margin: 5px 0; padding: 0;}
.migra-hero p {color: #E4F0EA; margin: 8px 0 0; font-size: 1rem;}
.migra-kicker {color: #F0D29A; font-size: .78rem; font-weight: 700; letter-spacing: .14em;}
[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #D5E1D9;
    border-top: 3px solid #21867A; border-radius: 12px; padding: 16px 18px;
    color: #20312D; box-shadow: 0 3px 10px rgba(18,61,53,.05);}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums; color: #123D35;}
[data-testid="stSidebar"] {border-right: 1px solid #D5E1D9;}
.stButton button, .stDownloadButton button {border-radius: 9px; font-weight: 600;}
</style>
"""


def estilo_grafica(fig):
    fig.update_layout(height=410, margin=dict(l=15,r=15,t=30,b=15),
                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      hovermode='x unified', legend=dict(orientation='h', y=-0.23),
                      font=dict(color='#20312D'), template='plotly_white')
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(rangemode='tozero', gridcolor='rgba(32,49,45,0.12)')
    fig.update_traces(line=dict(width=2.5), marker=dict(size=6))
    return fig



def interpretar_con_ia(api_key, contexto):
    from groq import Groq
    cliente = Groq(api_key=api_key, timeout=30.0, max_retries=1)
    respuesta = cliente.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {'role': 'system', 'content': (
                'Eres un asistente académico de análisis estadístico. Responde en español, '
                'en tres apartados breves: Resultado, Comparación y Limitaciones. '
                'Usa solo los datos agregados proporcionados. Distingue datos observados '
                'de estimaciones experimentales; no inventes cifras, causas ni certezas. '
                'Explica que R2 no es exactitud y que el MAE global no es un intervalo '
                'de predicción. Si el modelo no supera la referencia simple, indícalo. '
                'Distingue la predicción puntual de la mediana P50 y explica que P10–P90 '
                'es un intervalo nominal del 80%, no una garantía. La cobertura retrospectiva '
                'no es exactitud y puede indicar intervalos demasiado amplios. '
                'Los eventos no equivalen a personas únicas. No hagas recomendaciones '
                'de vigilancia, control migratorio ni decisiones sobre individuos.')},
            {'role': 'user', 'content': json.dumps(contexto, ensure_ascii=False)}
        ],
        max_completion_tokens=1600,
        temperature=0.3,
        reasoning_effort='low',
    )
    texto = respuesta.choices[0].message.content
    if not texto or not texto.strip():
        raise ValueError('Respuesta vacía')
    return texto.strip()



def detectar_anomalias(base):
    """Auditoria retrospectiva de estadisticas nacionales, sin perfiles individuales."""
    from sklearn.ensemble import IsolationForest
    mensual = (base.groupby('fecha', as_index=False)['eventos'].sum()
               .sort_values('fecha').reset_index(drop=True))
    mensual['log_total'] = np.log1p(mensual['eventos'])
    mensual['cambio_log'] = mensual['log_total'].diff()
    mensual = mensual.dropna().copy()
    variables = ['log_total', 'cambio_log']
    referencia = mensual[mensual.fecha < pd.Timestamp('2025-01-01')]
    if len(referencia) < 12:
        raise ValueError('Se necesitan al menos 12 meses de referencia.')
    modelo = IsolationForest(n_estimators=200, contamination=0.10,
                             random_state=42, n_jobs=1)
    modelo.fit(referencia[variables])
    mensual['puntaje'] = -modelo.decision_function(mensual[variables])
    mensual['revision'] = modelo.predict(mensual[variables]) == -1
    mensual['periodo'] = np.where(mensual.fecha < pd.Timestamp('2025-01-01'),
                                  'Referencia', 'Evaluacion retrospectiva')
    return mensual


def calcular_capacidad(solicitudes, personal, horas, minutos):
    if solicitudes < 0 or personal < 1 or horas <= 0 or minutos <= 0:
        raise ValueError('Revisa los valores de capacidad.')
    import math
    capacidad = math.floor(personal * horas * 60 / minutos)
    requeridas = solicitudes * minutos / 60
    return dict(capacidad=capacidad, horas_requeridas=requeridas,
                faltantes=max(0, solicitudes-capacidad),
                personal_requerido=math.ceil(requeridas/horas),
                utilizacion=solicitudes/capacidad*100 if capacidad else None)


def mostrar_anomalias(st, base):
    st.subheader('Auditoría estadística con Isolation Forest')
    st.caption('Aprendizaje no supervisado · Totales nacionales históricos · No utiliza los filtros laterales.')
    st.write('Identifica meses atípicos para revisar la consistencia de las cifras y documentar cambios históricos.')
    tabla = detectar_anomalias(base)
    evaluacion = tabla[tabla.periodo == 'Evaluacion retrospectiva']
    a,b,c = st.columns(3)
    a.metric('Meses evaluados (2025–2026)', len(evaluacion))
    b.metric('Meses sugeridos para revisión', int(evaluacion.revision.sum()))
    c.metric('Referencia de entrenamiento', '2021–2024')
    fig = go.Figure()
    fig.add_scatter(x=tabla.fecha, y=tabla.eventos, mode='lines+markers',
                    name='Total nacional observado', line=dict(color='#16796D'))
    alertas = evaluacion[evaluacion.revision]
    fig.add_scatter(x=alertas.fecha, y=alertas.eventos, mode='markers',
                    name='Revisión estadística', marker=dict(color='#9C681D', symbol='diamond'))
    fig.update_layout(xaxis_title='Mes', yaxis_title='Eventos registrados')
    st.plotly_chart(estilo_grafica(fig), width='stretch', theme=None)
    salida = evaluacion[['fecha','eventos','puntaje','revision']].copy()
    salida['fecha'] = salida.fecha.dt.strftime('%Y-%m')
    salida['puntaje'] = salida.puntaje.round(4)
    salida['revision'] = salida.revision.map({True:'Revisar', False:'Sin marca'})
    salida = salida.rename(columns={'fecha':'Mes','eventos':'Eventos nacionales',
                                    'puntaje':'Puntaje de anomalía','revision':'Estado'})
    st.dataframe(salida, hide_index=True, width='stretch')
    st.download_button('Descargar auditoría histórica', salida.to_csv(index=False).encode('utf-8-sig'),
                       file_name='auditoria_estadistica.csv', mime='text/csv')
    st.info('El modelo aprende de 2021–2024 usando el total mensual y su cambio logarítmico. '
            'El parámetro contamination=0.10 fija un umbral aproximado en la referencia; '
            'no significa que el 10 % de los datos posteriores sean erróneos. Enero de 2021 '
            'se excluye por no contar con un mes previo. No hay etiquetas reales de anomalías.')
    st.warning('Una marca no demuestra un error ni identifica personas. Revisa los boletines, '
               'cambios de definición y cobertura antes de sacar conclusiones. '
               'No está destinado a vigilancia ni control migratorio.')


def mostrar_capacidad(st):
    st.subheader('Simulador de capacidad de atención')
    st.caption('Escenarios hipotéticos de servicios de orientación y asistencia. Independiente de los filtros laterales.')
    st.info('Introduce la demanda mensual de servicios a partir de tus propios datos o supuestos. '
            'Los eventos administrativos migratorios no equivalen a solicitudes de atención. '
            'Este simulador no convierte el pronóstico migratorio en demanda de servicios.')
    a,b = st.columns(2)
    solicitudes = a.number_input('Solicitudes de atención mensuales (supuesto)', min_value=0,
                                  max_value=1000000, value=200, step=10, key='cap_solicitudes')
    personal = b.number_input('Trabajadores disponibles', min_value=1, max_value=10000,
                               value=2, step=1, key='cap_personal')
    horas = a.number_input('Horas mensuales efectivas de atención por trabajador', min_value=1,
                            max_value=744, value=20, step=1, key='cap_horas')
    minutos = b.number_input('Duración media de una atención (minutos)', min_value=1,
                              max_value=480, value=15, step=1, key='cap_minutos')
    r = calcular_capacidad(solicitudes, personal, horas, minutos)
    st.markdown('**Resultados del escenario**')
    c1,c2,c3,c4 = st.columns(4)
    c1.metric('Capacidad mensual', f"{r['capacidad']:,}")
    c2.metric('Horas requeridas', f"{r['horas_requeridas']:,.1f}")
    c3.metric('Atenciones faltantes', f"{r['faltantes']:,}")
    c4.metric('Personal requerido', f"{r['personal_requerido']:,}")
    fig = go.Figure(go.Bar(x=['Demanda supuesta','Capacidad estimada'],
                           y=[solicitudes, r['capacidad']],
                           marker_color=['#9C681D','#16796D']))
    fig.update_layout(height=310, yaxis_title='Atenciones', paper_bgcolor='rgba(0,0,0,0)',
                      plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#20312D'), template='plotly_white')
    fig.update_yaxes(gridcolor='rgba(32,49,45,0.12)')
    st.plotly_chart(fig, width='stretch', theme=None)
    if r['faltantes']:
        st.warning('La capacidad calculada es insuficiente para este escenario hipotético. '
                   'Revisa horarios efectivos y recursos de atención disponibles.')
    else:
        st.success('La capacidad calculada cubre la demanda supuesta.')
    st.caption('Cálculo determinista, no Machine Learning. Supone tiempos uniformes y horas efectivas; '
               'no considera llegadas simultáneas, pausas, casos complejos ni otros recursos.')
    registro = pd.DataFrame([dict(solicitudes=solicitudes, personal=personal, horas_por_trabajador=horas,
                                 minutos_por_atencion=minutos, **r)])
    st.download_button('Descargar escenario de atención', registro.to_csv(index=False).encode('utf-8-sig'),
                       file_name='escenario_atencion.csv', mime='text/csv')


def calcular_importancia(base, nombre, repeticiones=8):
    """Importancia por permutación agrupada sobre una evaluación temporal."""
    from entrenar_modelo import crear_variables, VARIABLES
    from entrenar_modelos_v2 import ajustar, predecir
    from sklearn.metrics import mean_absolute_error
    df = crear_variables(base)
    train = df[df.anio <= 2025]
    test = df[df.anio == 2026].reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError('Faltan datos de entrenamiento o evaluación.')
    modelo = ajustar(nombre, train)
    if modelo is None:
        raise ValueError('Selecciona un modelo de aprendizaje automático.')
    X = test[VARIABLES].copy()
    y = test.eventos.to_numpy()
    mae_base = float(mean_absolute_error(y, predecir(modelo, X)))
    grupos = {
        'Historial reciente': ['rezago_1','rezago_2','rezago_3','promedio_3'],
        'Estacionalidad': ['mes_seno','mes_coseno'],
        'Entidad federativa': ['entidad'],
        'Tipo de evento': ['tipo_evento'],
    }
    rng = np.random.default_rng(42)
    ordenes = [rng.permutation(len(X)) for _ in range(repeticiones)]
    filas = []
    for grupo, columnas in grupos.items():
        cambios = []
        for orden in ordenes:
            alterado = X.copy()
            for col in columnas:
                alterado[col] = X[col].to_numpy()[orden]
            cambios.append(float(mean_absolute_error(y, predecir(modelo, alterado))) - mae_base)
        filas.append({'Grupo': grupo, 'Aumento MAE': float(np.mean(cambios)),
                      'Desviación entre permutaciones': float(np.std(cambios, ddof=1))})
    return mae_base, len(test), pd.DataFrame(filas).sort_values('Aumento MAE', ascending=False).reset_index(drop=True)


def mostrar_explicabilidad(st, base, info):
    st.subheader('Inteligencia artificial explicable · XAI')
    st.caption('Permutation Importance agrupada · Evaluación retrospectiva global 2026 · Independiente de filtros laterales.')
    st.write('Mide el cambio en el error absoluto medio al permutar grupos de variables. Un aumento positivo indica que el modelo dependía de esa información durante la evaluación.')
    nombre = st.selectbox('Modelo a explicar', ['Random Forest','Gradient Boosting','Ridge'],
                          index=['Random Forest','Gradient Boosting','Ridge'].index(info['modelo_ml']), key='xai_modelo')
    if st.button('Calcular importancia de variables', type='primary', key='xai_calcular'):
        try:
            with st.spinner('Calculando importancia sobre los datos retrospectivos...'):
                resultado = st.cache_data(calcular_importancia, max_entries=3)(base, nombre)
            st.session_state['xai_resultado'] = (nombre, resultado)
        except Exception:
            st.error('No se pudo calcular la importancia. Comprueba los datos y los scripts de entrenamiento.')
    guardado = st.session_state.get('xai_resultado')
    if guardado and guardado[0] == nombre:
        mae, filas, tabla = guardado[1]
        a,b,c = st.columns(3)
        a.metric('MAE sin permutar', f'{mae:.2f}')
        b.metric('Registros evaluados', filas)
        c.metric('Repeticiones por grupo', 8)
        fig = go.Figure(go.Bar(y=tabla['Grupo'], x=tabla['Aumento MAE'], orientation='h',
                               error_x=dict(type='data', array=tabla['Desviación entre permutaciones'], visible=True),
                               marker_color=['#16796D' if v >= 0 else '#9C681D' for v in tabla['Aumento MAE']]))
        fig.update_layout(template='plotly_white', height=320, margin=dict(l=15,r=20,t=20,b=15),
                          paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                          font=dict(color='#20312D'), xaxis_title='Aumento del MAE (eventos)',
                          yaxis=dict(autorange='reversed'))
        st.plotly_chart(fig, width='stretch', theme=None)
        st.dataframe(tabla.round(3), hide_index=True, width='stretch')
        st.download_button('Descargar importancia de variables', tabla.to_csv(index=False).encode('utf-8-sig'),
                           file_name='importancia_variables.csv', mime='text/csv')
    st.info('Se ajusta una copia temporal del algoritmo con datos hasta diciembre de 2025. '
            'No se sobrescribe el modelo publicado. Se evalúa enero–septiembre de 2026 con rezagos observados. '
            'Las barras de error representan dispersión entre ocho permutaciones, no intervalos de confianza.')
    st.warning('La importancia describe dependencia predictiva, no causalidad. Los grupos pueden estar correlacionados; '
               'la permutación puede crear combinaciones poco realistas y valores negativos. No es una evaluación independiente nueva ni una explicación individual.')


def preparar_informe(base, info):
    auditoria = detectar_anomalias(base)
    evaluacion = auditoria[auditoria.periodo == 'Evaluacion retrospectiva']
    anual = base.groupby('anio').eventos.sum()
    return {'periodo': f"{base.fecha.min():%Y-%m} a {base.fecha.max():%Y-%m}",
            'registros': int(len(base)), 'entidades': int(base.entidad.nunique()),
            'eventos_totales': int(base.eventos.sum()),
            'totales_nacionales_por_anio': {str(k): int(v) for k,v in anual.items()},
            'modelo_ml': info['modelo_ml'], 'alternativa_validacion': info['alternativa_seleccionada'],
            'metricas_validacion_2025': info['validacion'], 'metricas_retrospectiva_2026': info['prueba'],
            'intervalo': info['intervalo'], 'meses_auditados': int(len(evaluacion)),
            'meses_marcados': int(evaluacion.revision.sum()),
            'limitaciones': ['Eventos administrativos, no personas únicas ni solicitudes de atención.',
                             '2026 contiene solo enero a septiembre y ya fue estudiado en V1.',
                             'Cobertura retrospectiva no equivale a exactitud; los intervalos pueden ser amplios.',
                             'Las marcas de Isolation Forest no demuestran errores.']}


def informe_texto(c):
    modelo = c['modelo_ml']
    m = c['metricas_retrospectiva_2026'][modelo]
    ref = c['metricas_retrospectiva_2026']['Ultimo mes']
    inter = c['intervalo']
    lineas = ['MIGRAPREDICT MX 2.0 | INFORME ESTADÍSTICO NACIONAL',
              'Prototipo académico; fuentes: datos.gob.mx y boletines SEGOB.', '',
              f"Cobertura: {c['periodo']}", f"Registros agrupados: {c['registros']:,}",
              f"Entidades: {c['entidades']}", f"Eventos registrados: {c['eventos_totales']:,}", '',
              'Totales nacionales por año:']
    lineas += [f'{a}: {v:,}' + (' (parcial)' if a == '2026' else '') for a,v in c['totales_nacionales_por_anio'].items()]
    lineas += ['', 'Evaluación retrospectiva 2026:',
               f"{modelo}: MAE {m['MAE']:.2f}; RMSE {m['RMSE']:.2f}; R² {m['R2']:.4f}",
               f"Último mes: MAE {ref['MAE']:.2f}; RMSE {ref['RMSE']:.2f}; R² {ref['R2']:.4f}",
               f"Intervalo nominal: {inter['cobertura_nominal']:.0%}; cobertura observada: {inter['cobertura_observada']:.2%}; ancho medio: {inter['ancho_medio']:.2f} eventos.",
               f"Auditoría: {c['meses_marcados']} de {c['meses_auditados']} meses sugeridos para revisión.", '', 'Limitaciones:']
    lineas += ['- ' + l for l in c['limitaciones']]
    return '\n'.join(lineas)


def redactar_informe(clave, contexto):
    from groq import Groq
    cliente = Groq(api_key=clave, timeout=30.0, max_retries=1)
    respuesta = cliente.chat.completions.create(model=GROQ_MODEL, messages=[
        {'role':'system','content': 'Redacta en español un breve informe administrativo de análisis estadístico nacional. '
         'Usa exclusivamente las cifras suministradas. Secciones: resumen, evaluación de modelos, calidad de datos, limitaciones. '
         'Distingue periodos completos de parciales. No inventes causas ni cifras, no presentes cobertura o R2 como exactitud. '
         'Compara el MAE con último mes. Las anomalías son marcas para revisión de datos, no errores confirmados. '
         'No recomiendes vigilancia, operativos, control migratorio o decisiones sobre personas; no conviertas eventos en demanda de atención.'},
        {'role':'user','content':json.dumps(contexto, ensure_ascii=False)}],
        max_completion_tokens=1600, temperature=0.3, reasoning_effort='low')
    texto = respuesta.choices[0].message.content
    if not texto or not texto.strip():
        raise ValueError('Respuesta vacía')
    return texto.strip()


def mostrar_informes(st, base, info):
    st.subheader('Informes estadísticos nacionales')
    st.caption('Resumen reproducible y redacción opcional con Groq API · Independiente de filtros laterales.')
    contexto = st.cache_data(preparar_informe)(base, info)
    texto = informe_texto(contexto)
    st.text(texto)
    st.download_button('Descargar informe estadístico (TXT)', texto.encode('utf-8-sig'),
                       file_name='informe_estadistico.txt', mime='text/plain')
    if st.button('Redactar informe con IA', type='primary', key='informe_groq'):
        st.session_state.pop('informe_ia', None)
        try:
            clave = os.environ.get('GROQ_API_KEY', '') or st.secrets.get('GROQ_API_KEY', '')
            if not clave.strip():
                st.warning('Configura GROQ_API_KEY en los secretos de Streamlit.')
            else:
                with st.spinner('Redactando informe estadístico...'):
                    st.session_state['informe_ia'] = redactar_informe(clave, contexto)
        except FileNotFoundError:
            st.warning('Configura los secretos de Streamlit.')
        except Exception:
            st.error('No se pudo generar el informe con Groq. El informe estadístico sin IA sigue disponible.')
    if st.session_state.get('informe_ia'):
        interpretacion = st.session_state['informe_ia']
        st.markdown(interpretacion)
        st.caption('Redacción generada por IA: revisar contra las cifras originales antes de usarla.')
        st.download_button('Descargar informe con interpretación (TXT)',
                           (texto+'\n\nINTERPRETACIÓN GENERADA POR IA (REVISAR)\n\n'+interpretacion).encode('utf-8-sig'),
                           file_name='informe_estadistico_ia.txt', mime='text/plain')


def main():
    import streamlit as st
    st.set_page_config(page_title='MigraPredict MX 2.0', page_icon='📊', layout='wide')
    st.markdown(ESTILO, unsafe_allow_html=True)
    st.markdown("""
    <div class="migra-hero">
      <div class="migra-kicker">DATOS ABIERTOS · APRENDIZAJE AUTOMÁTICO · IA</div>
      <h1>MigraPredict MX 2.0</h1>
      <p>Análisis y pronóstico de eventos migratorios registrados en México</p>
      <p>Proyecto final de Cómputo en la Nube · Prototipo académico</p>
    </div>
    """, unsafe_allow_html=True)
    try:
        base, validacion, prueba, info, paquete = st.cache_resource(cargar_datos)()
    except Exception as error:
        st.error(f'No se pudieron cargar los archivos: {error}')
        st.stop()

    st.sidebar.title('MigraPredict MX 2.0')
    st.sidebar.caption('Explorador estadístico')
    st.sidebar.divider()
    st.sidebar.header('Filtros de consulta')
    entidades = sorted(base.entidad.unique())
    entidad = st.sidebar.selectbox('Entidad federativa', entidades,
                                  index=entidades.index('Sinaloa') if 'Sinaloa' in entidades else 0)
    tipo = st.sidebar.selectbox('Tipo de evento', sorted(base.tipo_evento.unique()),
                              format_func=str.capitalize)
    st.sidebar.divider()
    st.sidebar.markdown('**Fuentes oficiales**')
    st.sidebar.markdown('[Datos abiertos de México](https://www.datos.gob.mx/) · [SEGOB](https://portales.segob.gob.mx/es/PoliticaMigratoria/)')
    st.sidebar.caption('Datos agregados. No representa personas únicas.')
    serie = base[(base.entidad == entidad) & (base.tipo_evento == tipo)].sort_values('fecha')
    ultima = base.fecha.max()
    st.caption(f'Cobertura: enero de 2021 a {MESES[ultima.month-1].lower()} de {ultima.year}. '
               'Los eventos no equivalen necesariamente a personas únicas.')
    resumen = st.columns(3)
    resumen[0].metric('Registros agrupados', f'{len(base):,}')
    resumen[1].metric('Entidades federativas', base.entidad.nunique())
    resumen[2].metric('Eventos registrados (todo el periodo)', f'{base.eventos.sum():,}')
    historico, pronostico, evaluacion, anomalias, capacidad, xai, informes = st.tabs(
        ['Histórico', 'Predicción avanzada', 'Laboratorio ML', 'Auditoría estadística', 'Capacidad de atención', 'Explicabilidad XAI', 'Informes'])

    with historico:
        st.subheader(f'{entidad} · {tipo.capitalize()}')
        fig = px.line(serie, x='fecha', y='eventos', markers=True,
                      labels={'fecha':'Mes', 'eventos':'Eventos registrados'},
                      color_discrete_sequence=['#16796D'])
        st.plotly_chart(estilo_grafica(fig), width='stretch', theme=None)
        st.markdown('**Registros de la selección**')
        st.dataframe(serie[['anio','mes','entidad','tipo_evento','eventos']], hide_index=True)
        st.download_button('Descargar datos de la selección',
                           serie[['anio','mes','entidad','tipo_evento','eventos']].to_csv(index=False).encode('utf-8-sig'),
                           file_name='consulta_migracion.csv', mime='text/csv')

    with pronostico:
        st.subheader('Estimación para el siguiente mes disponible')
        st.write(f'Entidad: **{entidad}** · Tipo: **{tipo.capitalize()}**')
        seleccion = (entidad, tipo, str(ultima))
        if st.session_state.get('seleccion_prediccion') != seleccion:
            st.session_state['seleccion_prediccion'] = seleccion
            st.session_state.pop('mostrar_prediccion', None)
            st.session_state.pop('interpretacion_ia', None)
        if st.button('Generar predicción', type='primary'):
            st.session_state['mostrar_prediccion'] = True
            st.session_state.pop('interpretacion_ia', None)
        if st.session_state.get('mostrar_prediccion', False):
            try:
                fecha, pred, referencia, bajo, central, alto = pronosticar(base, paquete, entidad, tipo)
                st.markdown(f'**Periodo estimado: {MESES[fecha.month-1]} de {fecha.year}**')
                col1, col2 = st.columns(2)
                col1.metric(info['modelo_ml'], f'{pred:,.0f} eventos')
                col2.metric('Referencia: último mes observado', f'{referencia:,.0f} eventos')
                st.markdown('**Intervalo predictivo por cuantiles (nominal 80 %)**')
                p1, p2, p3 = st.columns(3)
                p1.metric('Escenario bajo · P10', f'{bajo:,.1f}')
                p2.metric('Mediana · P50', f'{central:,.1f}')
                p3.metric('Escenario alto · P90', f'{alto:,.1f}')
                st.caption('Los cuantiles provienen de Gradient Boosting y son distintos del modelo puntual seleccionado. '
                           'El intervalo no garantiza que el valor real quede dentro de sus límites.')
                st.plotly_chart(grafica_pronostico(serie, fecha, pred, bajo, central, alto), width='stretch', theme=None)
                st.caption('La barra vertical representa P10–P90. Pronóstico un mes después del último dato disponible.')

                st.divider()
                st.subheader('Interpretación con inteligencia artificial')
                st.caption(f'Groq API · {GROQ_MODEL}. Analiza solo estadísticas agregadas; '
                           'no genera ni modifica el pronóstico de Scikit-learn.')
                if st.button('Interpretar predicción con IA', key='analizar_groq'):
                    st.session_state.pop('interpretacion_ia', None)
                    try:
                        clave = os.environ.get('GROQ_API_KEY', '')
                        if not clave:
                            try:
                                clave = st.secrets.get('GROQ_API_KEY', '')
                            except FileNotFoundError:
                                clave = ''
                        if not clave or not clave.strip():
                            st.warning('Configura GROQ_API_KEY en .streamlit/secrets.toml.')
                        else:
                            contexto = {
                                'entidad': str(entidad), 'tipo_evento': str(tipo),
                                'periodo_estimado': fecha.strftime('%Y-%m'),
                                'modelo_predictivo': info['modelo_ml'],
                                'pronostico_eventos_redondeado': round(pred),
                                'referencia_ultimo_mes': round(referencia),
                                'ultimos_tres_meses_observados': [
                                    {'mes': fila.fecha.strftime('%Y-%m'), 'eventos': int(fila.eventos)}
                                    for fila in serie.tail(3).itertuples()],
                                'metricas_globales_prueba': info['prueba'][info['modelo_ml']],
                                'metricas_globales_referencia': info['prueba']['Ultimo mes'],
                                'cuantiles_gradient_boosting': {'P10': bajo, 'P50': central, 'P90': alto},
                                'evaluacion_intervalo': info['intervalo'],
                                'periodo_prueba': 'enero a septiembre de 2026',
                            }
                            with st.spinner('Generando interpretación con Groq...'):
                                st.session_state['interpretacion_ia'] = interpretar_con_ia(clave, contexto)
                    except Exception as error:
                        estado = getattr(error, 'status_code', None)
                        if estado == 401:
                            st.error('Groq rechazó la clave API. Comprueba que esté activa.')
                        elif estado == 429:
                            st.error('Se alcanzó un límite de Groq. Intenta más tarde.')
                        elif estado in (403, 404):
                            st.error('El modelo no está disponible para esta clave o proyecto.')
                        else:
                            st.error('No se pudo consultar Groq. Comprueba tu conexión, configuración y disponibilidad del servicio.')
                if st.session_state.get('interpretacion_ia'):
                    st.markdown(st.session_state['interpretacion_ia'])
                    st.caption('Texto generado por IA; debe contrastarse con los datos y las métricas.')
            except ValueError as error:
                st.error(str(error))
        st.info('Estimación experimental de un mes después del último registro disponible. '
                'No representa una cifra oficial ni una predicción de personas individuales.')
        if info['prueba'][info['modelo_ml']]['MAE'] >= info['prueba']['Ultimo mes']['MAE']:
            st.warning('En la prueba histórica, el modelo de aprendizaje automático no superó '
                       'la referencia simple en MAE. Se muestran ambas estimaciones para comparación.')

    with evaluacion:
        st.subheader('Laboratorio de Machine Learning')
        st.caption('Validación temporal 2025 con ventanas expansivas. Evaluación retrospectiva 2026 (ya estudiada en V1).')
        k1, k2 = st.columns(2)
        k1.metric('ML seleccionado por MAE de validación', info['modelo_ml'])
        k2.metric('Mejor alternativa en validación', info['alternativa_seleccionada'])
        periodo = st.radio('Periodo de evaluación', ['Validación 2025', 'Retrospectiva 2026'], horizontal=True)
        es_val = periodo == 'Validación 2025'
        datos = validacion if es_val else prueba
        tabla = pd.DataFrame.from_dict(info['validacion' if es_val else 'prueba'], orient='index').rename_axis('Modelo').reset_index()
        tabla = tabla.sort_values('MAE')
        st.dataframe(tabla.round(4), hide_index=True, width='stretch')
        fig = px.bar(tabla, x='Modelo', y='MAE', color_discrete_sequence=['#16796D'],
                     labels={'MAE':'Error absoluto medio (eventos)'})
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=330,
                          font=dict(color='#20312D'), template='plotly_white')
        fig.update_yaxes(gridcolor='rgba(32,49,45,0.12)')
        st.plotly_chart(fig, width='stretch', theme=None)
        comparacion = datos[(datos.entidad == entidad) & (datos.tipo_evento == tipo)].sort_values('fecha')
        nombres = st.multiselect('Algoritmos a visualizar', list(info['validacion']),
                                 default=[info['modelo_ml'], 'Ultimo mes'], key='modelos_comparar')
        fig = px.line(comparacion, x='fecha', y=['eventos'] + nombres, markers=True,
                      labels={'fecha':'Mes','value':'Eventos','variable':'Serie'},
                      color_discrete_sequence=['#16796D','#9C681D','#426B9C','#86609C','#BA5564'])
        st.plotly_chart(estilo_grafica(fig), width='stretch', theme=None)
        st.caption('Las métricas de la tabla son globales. La gráfica corresponde a la selección lateral. '
                   'MAE y RMSE menores son preferibles; R² no es exactitud.')
        st.divider()
        st.subheader('Evaluación retrospectiva de los intervalos')
        inter = info['intervalo']
        c1, c2, c3 = st.columns(3)
        c1.metric('Cobertura nominal', f"{inter['cobertura_nominal']:.0%}")
        c2.metric('Cobertura observada 2026', f"{inter['cobertura_observada']:.2%}")
        c3.metric('Ancho medio (eventos)', f"{inter['ancho_medio']:.2f}")
        seleccion = prueba[(prueba.entidad == entidad) & (prueba.tipo_evento == tipo)].sort_values('fecha')
        st.plotly_chart(grafica_intervalo(seleccion), width='stretch', theme=None)
        st.info('La cobertura se calcula sobre todos los registros de prueba; puede ser excesiva si los intervalos '
                'son muy amplios. No es una garantía futura. 2026 no constituye una prueba independiente nueva.')
        st.download_button('Descargar resultados del periodo', datos.to_csv(index=False).encode('utf-8-sig'),
                           file_name='evaluacion_ml_v2.csv', mime='text/csv')

    with anomalias:
        mostrar_anomalias(st, base)

    with capacidad:
        mostrar_capacidad(st)

    with xai:
        mostrar_explicabilidad(st, base, info)

    with informes:
        mostrar_informes(st, base, info)

    st.divider()
    st.caption('MigraPredict MX · Prototipo académico de aprendizaje automático. '
               'Interpretación estadística mediante Groq API.')


if __name__ == '__main__':
    main()
