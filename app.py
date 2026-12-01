from pathlib import Path
import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px

ROOT = Path(__file__).resolve().parent
MESES = ['Enero', 'Febrero', 'Marzo', 'Abril', 'Mayo', 'Junio',
         'Julio', 'Agosto', 'Septiembre', 'Octubre', 'Noviembre', 'Diciembre']


def cargar_datos(root=ROOT):
    base = pd.read_csv(root / 'data' / 'migracion_historica.csv')
    prueba = pd.read_csv(root / 'data' / 'predicciones_prueba.csv')
    info = json.loads((root / 'modelos' / 'metricas.json').read_text(encoding='utf-8'))
    paquete = joblib.load(root / 'modelos' / 'modelo_migracion.joblib')
    for tabla in (base, prueba):
        tabla['fecha'] = pd.to_datetime(dict(year=tabla.anio, month=tabla.mes, day=1))
    return base, prueba, info, paquete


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
    pred = float(np.maximum(0, paquete['modelo'].predict(entrada[paquete['variables']])[0]))
    return siguiente, pred, r1


GROQ_MODEL = 'openai/gpt-oss-20b'

ESTILO = """
<style>
.block-container {max-width: 1450px; padding-top: 2.5rem; padding-bottom: 2rem;}
.migra-hero {
    background: linear-gradient(110deg, #12344c, #10233d 63%, #124b50);
    border: 1px solid #36586b; border-radius: 18px;
    padding: 28px 30px; margin-bottom: 12px; color: #f1f7ff;
}
.migra-hero h1 {font-size: clamp(2rem, 4vw, 3rem); color: #f1f7ff; margin: 5px 0; padding: 0;}
.migra-hero p {color: #d1e5f3; margin: 8px 0 0; font-size: 1rem;}
.migra-kicker {color: #8de8d7; font-size: .78rem; font-weight: 700; letter-spacing: .14em;}
[data-testid="stMetric"] {background: #13253a; border: 1px solid #30465d;
    border-radius: 12px; padding: 16px 18px; color: #eaf2ff;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
[data-testid="stSidebar"] {border-right: 1px solid #30465d;}
.stButton button, .stDownloadButton button {border-radius: 9px; font-weight: 600;}
</style>
"""


def estilo_grafica(fig):
    fig.update_layout(height=410, margin=dict(l=15,r=15,t=30,b=15),
                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      hovermode='x unified', legend=dict(orientation='h', y=-0.23))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(rangemode='tozero', gridcolor='rgba(130,160,190,0.17)')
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


def main():
    import streamlit as st
    st.set_page_config(page_title='MigraPredict MX', page_icon='📊', layout='wide')
    st.markdown(ESTILO, unsafe_allow_html=True)
    st.markdown("""
    <div class="migra-hero">
      <div class="migra-kicker">DATOS ABIERTOS · APRENDIZAJE AUTOMÁTICO · IA</div>
      <h1>MigraPredict MX</h1>
      <p>Análisis y pronóstico de eventos migratorios registrados en México</p>
      <p>Proyecto final de Cómputo en la Nube · Prototipo académico</p>
    </div>
    """, unsafe_allow_html=True)
    try:
        base, prueba, info, paquete = st.cache_resource(cargar_datos)()
    except Exception as error:
        st.error(f'No se pudieron cargar los archivos: {error}')
        st.stop()

    st.sidebar.title('MigraPredict MX')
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
    historico, pronostico, evaluacion = st.tabs(['Histórico', 'Predicción', 'Evaluación del modelo'])

    with historico:
        st.subheader(f'{entidad} · {tipo.capitalize()}')
        fig = px.line(serie, x='fecha', y='eventos', markers=True,
                      labels={'fecha':'Mes', 'eventos':'Eventos registrados'},
                      color_discrete_sequence=['#53cfc1'])
        st.plotly_chart(estilo_grafica(fig), use_container_width=True)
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
                fecha, pred, referencia = pronosticar(base, paquete, entidad, tipo)
                st.markdown(f'**Periodo estimado: {MESES[fecha.month-1]} de {fecha.year}**')
                col1, col2 = st.columns(2)
                col1.metric(info['modelo'], f'{pred:,.0f} eventos')
                col2.metric('Referencia: último mes observado', f'{referencia:,.0f} eventos')
                curva = serie.tail(12)[['fecha','eventos']].copy()
                curva['serie'] = 'Histórico observado'
                proy = pd.DataFrame({'fecha':[ultima, fecha], 'eventos':[referencia,pred],
                                     'serie':['Pronóstico ML','Pronóstico ML']})
                fig = px.line(pd.concat([curva, proy]), x='fecha', y='eventos', color='serie',
                              markers=True, labels={'fecha':'Mes','eventos':'Eventos','serie':'Serie'},
                              color_discrete_map={'Histórico observado':'#53cfc1','Pronóstico ML':'#f4b55d'})
                st.plotly_chart(estilo_grafica(fig), use_container_width=True)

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
                                'modelo_predictivo': info['modelo'],
                                'pronostico_eventos_redondeado': round(pred),
                                'referencia_ultimo_mes': round(referencia),
                                'ultimos_tres_meses_observados': [
                                    {'mes': fila.fecha.strftime('%Y-%m'), 'eventos': int(fila.eventos)}
                                    for fila in serie.tail(3).itertuples()],
                                'metricas_globales_prueba': info['prueba'],
                                'metricas_globales_referencia': info['referencia_prueba'],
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
        if info['prueba']['MAE'] >= info['referencia_prueba']['MAE']:
            st.warning('En la prueba histórica, el modelo de aprendizaje automático no superó '
                       'la referencia simple en MAE. Se muestran ambas estimaciones para comparación.')

    with evaluacion:
        st.subheader('Desempeño en datos de prueba')
        st.caption(info['evaluacion'] + ' · Enero a septiembre de 2026')
        tabla = pd.DataFrame([info['prueba'], info['referencia_prueba']],
                             index=[info['modelo'], 'Último mes observado'])
        k1, k2, k3 = st.columns(3)
        k1.metric('R² · modelo', f"{info['prueba']['R2']:.4f}" if 'R2' in info['prueba'] else f"{list(tabla.iloc[0])[-1]:.4f}")
        k2.metric('MAE · modelo', f"{info['prueba']['MAE']:.2f}")
        k3.metric('RMSE · modelo', f"{info['prueba']['RMSE']:.2f}")
        st.dataframe(tabla.round(4), use_container_width=True)
        comparacion = prueba[(prueba.entidad == entidad) & (prueba.tipo_evento == tipo)].sort_values('fecha')
        fig = px.line(comparacion, x='fecha', y=['eventos','prediccion','referencia_ultimo_mes'],
                      markers=True, labels={'fecha':'Mes','value':'Eventos','variable':'Serie'},
                      color_discrete_sequence=['#53cfc1','#f4b55d','#9bb8f1'])
        st.plotly_chart(estilo_grafica(fig), use_container_width=True)
        st.caption('MAE y RMSE: menor es mejor. R² mide la proporción de variabilidad explicada; '
                   'no equivale a un porcentaje de aciertos. Las métricas se calcularon antes del reajuste final.')

    st.divider()
    st.caption('MigraPredict MX · Prototipo académico de aprendizaje automático. '
               'Interpretación estadística mediante Groq API.')


if __name__ == '__main__':
    main()
