#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline de procesamiento de datos batimetricos Deeper
======================================================

Flujo de trabajo:
1. Join temporal GPS-Sonar: asigna cada ping sonar al fix GPS mas cercano en tiempo
2. Agregacion por GPS: calcula estadisticas (media, std) de profundidad y temperatura
3. Deteccion de lanzamientos: identifica trayectorias separadas por saltos temporales/espaciales
4. Suavizado Savitzky-Golay: aplica filtro por lanzamiento para reducir cuantizacion GPS
5. Exportacion a GeoPackage: geometria suavizada en CRS de trabajo

Autor: Jaime Almonacid-Caballer
Fecha: Diciembre 2024
Requisitos: numpy, pandas, geopandas, shapely, pyproj, scipy, PyQt5, numba
"""

import os
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from pyproj import Transformer
from scipy.signal import savgol_filter
from PyQt5.QtWidgets import QApplication, QFileDialog
from numba import njit


# =============================================================================
# LECTURA DE DATOS
# =============================================================================

def leer_csv_deeper(path):
    """
    Lee archivo CSV exportado por Deeper sin cabecera.
    
    Estructura esperada (5 columnas):
    - Columna 0: latitud (grados decimales, 0.0 si sin GPS)
    - Columna 1: longitud (grados decimales, 0.0 si sin GPS)
    - Columna 2: profundidad (metros)
    - Columna 3: temperatura (grados Celsius)
    - Columna 4: timestamp (milisegundos desde Unix epoch)
    
    Parametros
    ----------
    path : str
        Ruta al archivo CSV
        
    Retorna
    -------
    df : pd.DataFrame
        DataFrame con columnas: lat, lon, profundidad, temperatura, timestamp_ms
        Ordenado temporalmente (timestamp_ms ascendente)
        
    Notas
    -----
    - El sonar genera ~10 mediciones/segundo
    - El GPS genera ~1 fix/segundo cuando hay senal
    - Muchos registros tienen lat=0, lon=0 pero son validos (se geoposicionan por tiempo)
    """
    df = pd.read_csv(path, header=None)
    
    if df.shape[1] < 5:
        raise ValueError(f"CSV con menos de 5 columnas: {path}")

    # Seleccionar y renombrar columnas
    df = df.iloc[:, :5].copy()
    df.columns = ["lat", "lon", "profundidad", "temperatura", "timestamp_ms"]

    # Conversion de tipos
    df["lat"] = df["lat"].astype("float64")
    df["lon"] = df["lon"].astype("float64")
    df["profundidad"] = df["profundidad"].astype("float64")
    df["temperatura"] = df["temperatura"].astype("float64")
    df["timestamp_ms"] = df["timestamp_ms"].astype("int64")

    # Orden temporal (el sonar puede registrar desordenado ocasionalmente)
    df.sort_values("timestamp_ms", inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    print(f"  Leidos {len(df)} registros sonar")
    return df


# =============================================================================
# JOIN TEMPORAL GPS-SONAR
# =============================================================================

def extraer_gps_validos(df):
    """
    Extrae solo los registros con coordenadas GPS validas (lat != 0, lon != 0).
    
    Estos registros representan los momentos en que el sonar tenia senal GPS.
    Serviran como "anclas" temporales para geoposicionar el resto de pings.
    
    Parametros
    ----------
    df : pd.DataFrame
        DataFrame completo con todos los registros sonar
        
    Retorna
    -------
    gps : pd.DataFrame
        Subconjunto con solo fixes GPS validos
        
    Notas
    -----
    El sonar Deeper registra coordenadas 0,0 cuando:
    - No hay senal GPS
    - Aun esta adquiriendo fix GPS inicial
    - Ha perdido temporalmente la senal
    
    Estos registros 0,0 NO se descartan; se geoposicionaran por proximidad temporal.
    """
    gps = df[(df["lat"] != 0.0) & (df["lon"] != 0.0)].copy()
    gps.reset_index(drop=True, inplace=True)
    print(f"  Encontrados {len(gps)} fixes GPS validos (lat/lon != 0)")
    return gps


@njit
def _buscar_gps_mas_cercano_numba(t_sonar, t_gps, max_dt_ms):
    """
    Version optimizada con Numba para buscar el GPS mas cercano a cada ping sonar.
    
    Para cada timestamp de sonar, encuentra el timestamp GPS mas proximo
    y calcula la diferencia temporal. Si excede el umbral, marca como invalido.
    
    Parametros
    ----------
    t_sonar : np.ndarray (int64)
        Array de timestamps de pings sonar (milisegundos)
    t_gps : np.ndarray (int64)
        Array de timestamps de fixes GPS (milisegundos), ordenado ascendente
    max_dt_ms : int
        Umbral maximo de diferencia temporal permitida (milisegundos)
        
    Retorna
    -------
    gps_idx : np.ndarray (int64)
        Indice del GPS mas cercano para cada ping sonar
    dt_ms : np.ndarray (int64)
        Diferencia temporal (sonar - gps) en milisegundos
    valido : np.ndarray (bool)
        True si |dt_ms| <= max_dt_ms, False si debe descartarse
        
    Notas
    -----
    - Usa busqueda binaria (searchsorted) internamente
    - Optimizado con Numba para grandes volumenes de datos (>10k registros)
    - El umbral tipico de 1000ms captura ~13 pings sonar por fix GPS
    """
    n_sonar = len(t_sonar)
    n_gps = len(t_gps)
    
    gps_idx = np.zeros(n_sonar, dtype=np.int64)
    dt_ms = np.zeros(n_sonar, dtype=np.int64)
    valido = np.zeros(n_sonar, dtype=np.bool_)
    
    for i in range(n_sonar):
        ts = t_sonar[i]
        
        # Busqueda binaria: encontrar posicion de insercion
        idx_right = np.searchsorted(t_gps, ts)
        
        # Candidatos: GPS anterior y posterior
        idx_left = idx_right - 1
        
        # Clampear a limites validos
        if idx_right >= n_gps:
            idx_right = n_gps - 1
        if idx_left < 0:
            idx_left = 0
            
        # Calcular distancias temporales
        dt_right = abs(ts - t_gps[idx_right])
        dt_left = abs(ts - t_gps[idx_left])
        
        # Elegir el mas cercano (preferir anterior en caso de empate)
        if dt_left <= dt_right:
            gps_idx[i] = idx_left
            dt_ms[i] = ts - t_gps[idx_left]
        else:
            gps_idx[i] = idx_right
            dt_ms[i] = ts - t_gps[idx_right]
        
        # Verificar umbral de calidad
        if abs(dt_ms[i]) <= max_dt_ms:
            valido[i] = True
    
    return gps_idx, dt_ms, valido


def asignar_sonar_a_gps_mas_cercano(df, gps, params):
    """
    Asigna cada ping sonar (incluyendo los con coordenadas 0,0) al fix GPS
    valido mas cercano en tiempo.
    
    Este es el paso CRITICO que diferencia este pipeline de versiones previas:
    no descarta registros 0,0 prematuramente, sino que los georeferencian
    por proximidad temporal.
    
    Parametros
    ----------
    df : pd.DataFrame
        DataFrame completo con TODOS los pings sonar (incluyendo 0,0)
    gps : pd.DataFrame
        Subconjunto con solo fixes GPS validos
    params : dict
        Diccionario con parametros, debe contener:
        params["gps"]["max_dt_ms"] : int - umbral temporal maximo
        
    Retorna
    -------
    sonar_asignado : pd.DataFrame
        Pings sonar que pudieron asignarse a un GPS con |dt| <= umbral
        Incluye columnas adicionales:
        - gps_idx: indice del GPS asignado (referencia a tabla 'gps')
        - dt_ms: diferencia temporal (positivo = sonar posterior a GPS)
        
    Notas
    -----
    - Si no hay fixes GPS: retorna DataFrame vacio
    - Si todos los pings exceden el umbral: retorna DataFrame vacio
    - Umbral tipico de 1000ms captura ~95% de los pings
    - Valores dt_ms negativos indican sonar anterior al GPS
    """
    if gps.empty:
        print("  Advertencia: no hay fixes GPS validos")
        return pd.DataFrame()

    max_dt_ms = int(params["gps"]["max_dt_ms"])

    t_gps = gps["timestamp_ms"].to_numpy(dtype=np.int64)
    t_sonar = df["timestamp_ms"].to_numpy(dtype=np.int64)

    # Llamada a funcion optimizada con Numba
    gps_idx, dt_ms, valido = _buscar_gps_mas_cercano_numba(t_sonar, t_gps, max_dt_ms)

    n_descartados = (~valido).sum()
    print(f"  Asignacion temporal: {valido.sum()} pings sonar asociados a GPS")
    print(f"  Descartados {n_descartados} pings por |dt| > {max_dt_ms}ms")

    # Filtrar solo pings validos
    out = df.loc[valido].copy()
    out["gps_idx"] = gps_idx[valido]
    out["dt_ms"] = dt_ms[valido]
    
    return out


def resumir_por_gps(gps, sonar_asignado):
    """
    Agrega las mediciones sonar por fix GPS.
    
    Cada fix GPS tipicamente tiene ~10-15 pings sonar asociados (dependiendo
    del umbral temporal). Esta funcion calcula estadisticas agregadas para
    reducir la tabla a un punto por GPS.
    
    Parametros
    ----------
    gps : pd.DataFrame
        Tabla de fixes GPS validos (base geografica)
    sonar_asignado : pd.DataFrame
        Pings sonar con asignacion GPS (columna gps_idx)
        
    Retorna
    -------
    gpsagg : pd.DataFrame
        Tabla con una fila por fix GPS, incluyendo:
        - lat, lon, timestamp_ms: del GPS original
        - prof_media, prof_std, n_mediciones: estadisticas de profundidad
        - temp_media, temp_std: estadisticas de temperatura
        - dt_media_ms, dt_std_ms, dt_maxabs_ms: metricas de calidad temporal
        
    Notas
    -----
    - prof_std es NaN si solo hay 1 medicion para ese GPS
    - dt_maxabs_ms indica el ping mas alejado temporalmente del GPS
    - n_mediciones es util para detectar zonas con pobre cobertura GPS
    """
    if gps.empty or sonar_asignado.empty:
        return pd.DataFrame()

    # Agrupar por indice GPS
    grp = sonar_asignado.groupby("gps_idx", sort=True)

    # Calcular estadisticas agregadas
    agg = grp.agg(
        prof_media=("profundidad", "mean"),
        prof_std=("profundidad", "std"),
        n_mediciones=("profundidad", "count"),
        temp_media=("temperatura", "mean"),
        temp_std=("temperatura", "std"),
        dt_media_ms=("dt_ms", "mean"),
        dt_std_ms=("dt_ms", "std"),
        dt_maxabs_ms=("dt_ms", lambda x: np.max(np.abs(x.to_numpy(dtype=np.int64))) if len(x) else np.nan),
    ).reset_index()

    # Unir con coordenadas GPS originales
    gps_base = gps.reset_index(drop=True).copy()
    gps_base["gps_idx"] = np.arange(len(gps_base), dtype=np.int64)

    out = pd.merge(
        gps_base[["gps_idx", "lat", "lon", "timestamp_ms"]], 
        agg, 
        on="gps_idx", 
        how="inner"
    )

    print(f"  Generados {len(out)} puntos GPS con estadisticas agregadas")
    return out


# =============================================================================
# PROYECCION Y DETECCION DE LANZAMIENTOS
# =============================================================================

def proyectar_xy(df_gpsagg, params):
    """
    Proyecta coordenadas geograficas (lat/lon) a coordenadas planas (X/Y)
    en el CRS de trabajo.
    
    La proyeccion es necesaria para:
    - Calcular distancias euclideas en metros (deteccion de lanzamientos)
    - Aplicar suavizado espacial (Savitzky-Golay)
    
    Parametros
    ----------
    df_gpsagg : pd.DataFrame
        Tabla GPS agregada con columnas lat, lon
    params : dict
        Debe contener:
        params["crs"]["entrada"] : str - CRS geografico (ej. "EPSG:4326")
        params["crs"]["trabajo"] : str - CRS proyectado (ej. "EPSG:25830")
        
    Retorna
    -------
    df_xy : pd.DataFrame
        Copia del input con columnas adicionales X_orig, Y_orig (metros)
        
    Notas
    -----
    - EPSG:25830 es UTM zona 30N (apropiado para peninsula iberica)
    - Las coordenadas X_orig, Y_orig son la base para el suavizado posterior
    - pyproj.Transformer maneja correctamente datum shifts
    """
    crs_in = params["crs"]["entrada"]
    crs_work = params["crs"]["trabajo"]
    
    # Transformador de coordenadas (siempre lon, lat -> X, Y)
    transformer = Transformer.from_crs(crs_in, crs_work, always_xy=True)

    lon = df_gpsagg["lon"].to_numpy(dtype=float)
    lat = df_gpsagg["lat"].to_numpy(dtype=float)

    X, Y = transformer.transform(lon, lat)
    
    out = df_gpsagg.copy()
    out["X_orig"] = np.asarray(X, dtype=float)
    out["Y_orig"] = np.asarray(Y, dtype=float)
    
    return out


@njit
def _calcular_saltos_numba(t, X, Y):
    """
    Calcula saltos temporales y espaciales entre puntos consecutivos.
    
    Optimizado con Numba para grandes datasets.
    
    Parametros
    ----------
    t : np.ndarray (int64)
        Timestamps en milisegundos
    X, Y : np.ndarray (float64)
        Coordenadas proyectadas en metros
        
    Retorna
    -------
    dt_s : np.ndarray (float64)
        Diferencia temporal con punto anterior (segundos)
    dist_m : np.ndarray (float64)
        Distancia euclidea con punto anterior (metros)
        
    Notas
    -----
    - El primer punto tiene dt_s=0, dist_m=0 (no hay anterior)
    - Usado para detectar inicio de nuevos lanzamientos
    """
    n = len(t)
    dt_s = np.zeros(n, dtype=np.float64)
    dist_m = np.zeros(n, dtype=np.float64)
    
    for i in range(1, n):
        dt_s[i] = (t[i] - t[i-1]) / 1000.0
        dx = X[i] - X[i-1]
        dy = Y[i] - Y[i-1]
        dist_m[i] = np.sqrt(dx*dx + dy*dy)
    
    return dt_s, dist_m


@njit
def _asignar_ids_lanzamiento_numba(dt_s, dist_m, dt_thr, dist_thr):
    """
    Asigna ID de lanzamiento a cada punto segun criterio de salto.
    
    Nuevo lanzamiento cuando:
    - dt_s > dt_thr (salto temporal, ej. 5 segundos sin datos)
    - dist_m > dist_thr (salto espacial, ej. 10 metros entre puntos)
    
    Parametros
    ----------
    dt_s : np.ndarray (float64)
        Diferencia temporal con punto anterior (segundos)
    dist_m : np.ndarray (float64)
        Distancia con punto anterior (metros)
    dt_thr : float
        Umbral temporal para nuevo lanzamiento (segundos)
    dist_thr : float
        Umbral espacial para nuevo lanzamiento (metros)
        
    Retorna
    -------
    launch_id : np.ndarray (int64)
        ID de lanzamiento para cada punto (0, 1, 2, ...)
        
    Notas
    -----
    - Uso tipico en casting: dt_thr=5s, dist_thr=10m
    - Uso tipico en barco: dt_thr=10s, dist_thr=50m
    - Los IDs son consecutivos empezando en 0
    """
    n = len(dt_s)
    launch_id = np.zeros(n, dtype=np.int64)
    current_id = 0
    
    for i in range(1, n):
        if dt_s[i] > dt_thr or dist_m[i] > dist_thr:
            current_id += 1
        launch_id[i] = current_id
    
    return launch_id


def detectar_lanzamientos(df_xy, params):
    """
    Detecta lanzamientos (trayectorias independientes) en los datos GPS.
    
    Un "lanzamiento" es una secuencia continua de mediciones. Se inicia un
    nuevo lanzamiento cuando hay un salto temporal (>5s) o espacial (>10m).
    
    Casos de uso:
    - Casting: cada lanzamiento es un recorrido del sonar en el agua
    - Barco: tipicamente 1 solo lanzamiento (trayectoria continua)
    
    Parametros
    ----------
    df_xy : pd.DataFrame
        Puntos GPS proyectados con columnas X_orig, Y_orig
    params : dict
        Debe contener:
        params["lanzamientos"]["dt_s"] : float - umbral temporal (segundos)
        params["lanzamientos"]["dist_m"] : float - umbral espacial (metros)
        
    Retorna
    -------
    df_launch : pd.DataFrame
        Input con columnas adicionales:
        - dt_s_prev: salto temporal con punto anterior
        - dist_m_prev: distancia con punto anterior
        - id_lanzamiento: identificador de trayectoria (0, 1, 2, ...)
        - n_puntos_lanzamiento: cantidad de puntos en ese lanzamiento
        
    Notas
    -----
    - Los lanzamientos con <3 puntos no podran suavizarse con SGolay
    - El campo n_puntos_lanzamiento es util para filtrado posterior
    """
    dt_thr = float(params["lanzamientos"]["dt_s"])
    dist_thr = float(params["lanzamientos"]["dist_m"])

    out = df_xy.sort_values("timestamp_ms").reset_index(drop=True).copy()

    t = out["timestamp_ms"].to_numpy(dtype=np.int64)
    X = out["X_orig"].to_numpy(dtype=float)
    Y = out["Y_orig"].to_numpy(dtype=float)

    # Calcular saltos con Numba
    dt_s, dist_m = _calcular_saltos_numba(t, X, Y)
    
    # Asignar IDs con Numba
    launch_id = _asignar_ids_lanzamiento_numba(dt_s, dist_m, dt_thr, dist_thr)

    out["dt_s_prev"] = dt_s
    out["dist_m_prev"] = dist_m
    out["id_lanzamiento"] = launch_id
    
    # Contar puntos por lanzamiento
    out["n_puntos_lanzamiento"] = out.groupby("id_lanzamiento")["id_lanzamiento"].transform("count").astype(np.int64)
    
    n_lanzamientos = launch_id.max() + 1
    print(f"  Detectados {n_lanzamientos} lanzamientos")
    
    # Resumen por lanzamiento
    for lid in range(n_lanzamientos):
        mask = launch_id == lid
        n_pts = mask.sum()
        print(f"    Lanzamiento {lid}: {n_pts} puntos")
    
    return out


# =============================================================================
# SUAVIZADO SAVITZKY-GOLAY
# =============================================================================

def _sgolay_safe(series, window, poly):
    """
    Aplicacion robusta de filtro Savitzky-Golay.
    
    Maneja casos limite:
    - Series con menos de 3 puntos: devuelve original sin suavizar
    - Ventana mayor que serie: ajusta ventana automaticamente
    - Ventana par: convierte a impar (requisito de SGolay)
    
    Parametros
    ----------
    series : np.ndarray
        Serie temporal a suavizar (tipicamente coordenadas X o Y)
    window : int
        Longitud de ventana deseada (se ajustara si es necesario)
    poly : int
        Orden del polinomio de ajuste (tipicamente 2 o 3)
        
    Retorna
    -------
    smoothed : np.ndarray
        Serie suavizada (o copia del original si no se pudo suavizar)
        
    Notas
    -----
    - SGolay es efectivo para reducir ruido manteniendo tendencias
    - Para datos GPS cuantizados, ayuda a "despegar" puntos superpuestos
    - El mode="interp" maneja los bordes interpolando
    """
    n = len(series)
    
    # Caso trivial: muy pocos puntos
    if n < 3:
        return series.copy()

    # Ajustar ventana a impar
    w = int(window)
    if w % 2 == 0:
        w += 1
        
    # Ajustar ventana a tamano de serie
    if w > n:
        w = n if n % 2 == 1 else n - 1

    # Verificar viabilidad (ventana > orden polinomico)
    if w < 3 or w <= poly:
        return series.copy()

    return savgol_filter(series, w, poly, mode="interp")


def suavizar_trayectoria_por_lanzamiento(df_launch, params):
    """
    Aplica suavizado Savitzky-Golay a coordenadas X,Y por lanzamiento.
    
    El suavizado se aplica INDEPENDIENTEMENTE a cada lanzamiento para evitar
    mezclar trayectorias discontinuas. Esto es critico para datos de casting
    donde cada lanzamiento es una linea independiente.
    
    Proposito del suavizado:
    - Reducir efecto de cuantizacion GPS (coordenadas con pocos decimales)
    - "Despegar" puntos superpuestos espacialmente
    - Suavizar micro-variaciones por error GPS
    
    Parametros
    ----------
    df_launch : pd.DataFrame
        Puntos GPS con id_lanzamiento asignado
    params : dict
        Debe contener:
        params["sgolay"]["window"] : int - longitud de ventana (impar)
        params["sgolay"]["poly"] : int - orden polinomico (tipicamente 2)
        
    Retorna
    -------
    df_smooth : pd.DataFrame
        Input con columnas adicionales X_sg, Y_sg (coordenadas suavizadas)
        
    Notas
    -----
    - Las coordenadas originales (X_orig, Y_orig) se preservan
    - Lanzamientos con <3 puntos: X_sg = X_orig (no se suavizan)
    - El suavizado es conservador: desplazamientos tipicos de 0.1-0.5m
    """
    window = int(params["sgolay"]["window"])
    poly = int(params["sgolay"]["poly"])

    out = df_launch.copy()
    out["X_sg"] = out["X_orig"].astype(float)
    out["Y_sg"] = out["Y_orig"].astype(float)

    print(f"  Aplicando Savitzky-Golay (window={window}, poly={poly}) por lanzamiento")

    # Procesar cada lanzamiento independientemente
    for lid in out["id_lanzamiento"].unique():
        mask = out["id_lanzamiento"] == lid
        idx = out[mask].index
        
        X = out.loc[idx, "X_orig"].to_numpy(dtype=float)
        Y = out.loc[idx, "Y_orig"].to_numpy(dtype=float)

        # Suavizar con manejo robusto de casos limite
        Xf = _sgolay_safe(X, window=window, poly=poly)
        Yf = _sgolay_safe(Y, window=window, poly=poly)

        out.loc[idx, "X_sg"] = Xf
        out.loc[idx, "Y_sg"] = Yf

    return out


# =============================================================================
# EXPORTACION
# =============================================================================

def exportar_gpkg(df_final, out_path, params):
    """
    Exporta resultado a GeoPackage con geometria suavizada.
    
    El GPKG incluye:
    - Geometria activa: Point(X_sg, Y_sg) - coordenadas suavizadas
    - Geometria original: guardada como WKT en columna de texto
    - Todas las columnas de datos (profundidad, temperatura, metricas, etc.)
    
    Parametros
    ----------
    df_final : pd.DataFrame
        Tabla final con todas las columnas procesadas
    out_path : str
        Ruta completa del archivo .gpkg de salida
    params : dict
        Debe contener:
        params["crs"]["trabajo"] : str - CRS del GPKG (ej. "EPSG:25830")
        params["export"]["layer"] : str - nombre de capa en GPKG
        
    Notas
    -----
    - El CRS es el sistema proyectado de trabajo (tipicamente UTM)
    - La geometria suavizada es la que se visualiza por defecto en QGIS
    - La geometria original esta disponible parseando geometry_orig_wkt
    - El directorio de salida se crea automaticamente si no existe
    """
    crs_work = params["crs"]["trabajo"]

    # Crear GeoDataFrame con geometria suavizada
    gdf = gpd.GeoDataFrame(
        df_final.copy(),
        geometry=gpd.points_from_xy(df_final["X_sg"], df_final["Y_sg"]),
        crs=crs_work
    )

    # Guardar geometria original como texto WKT (para referencia)
    geom_orig = gpd.GeoSeries(
        gpd.points_from_xy(df_final["X_orig"], df_final["Y_orig"]), 
        crs=crs_work
    )
    gdf["geometry_orig_wkt"] = geom_orig.to_wkt()

    # Nombre de capa en GPKG
    layer_name = params.get("export", {}).get("layer", "deeper")

    # Crear directorio si no existe
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    
    # Exportar
    gdf.to_file(out_path, driver="GPKG", layer=layer_name)
    print(f"  Guardado: {out_path}")


# =============================================================================
# PIPELINE COMPLETO
# =============================================================================

def procesar_csv(path, params):
    """
    Ejecuta el pipeline completo sobre un archivo CSV.
    
    Flujo:
    1. Lectura del CSV
    2. Extraccion de fixes GPS validos
    3. Join temporal GPS-Sonar
    4. Agregacion por GPS
    5. Proyeccion a CRS de trabajo
    6. Deteccion de lanzamientos
    7. Suavizado Savitzky-Golay
    8. Exportacion a GPKG
    
    Parametros
    ----------
    path : str
        Ruta al archivo CSV de entrada
    params : dict
        Diccionario con todos los parametros de configuracion
        
    Retorna
    -------
    out_path : str
        Ruta al archivo GPKG generado
        
    Excepciones
    -----------
    RuntimeError
        Si no hay GPS validos, o si todos los pings se descartan
    """
    print(f"\n{'='*70}")
    print(f"Procesando: {os.path.basename(path)}")
    print('='*70)

    # 1. Lectura
    df = leer_csv_deeper(path)

    # 2. Extraer GPS validos (base geografica)
    gps = extraer_gps_validos(df)
    if gps.empty:
        raise RuntimeError("No hay fixes GPS validos (lat/lon != 0)")

    # 3. Join temporal GPS-Sonar
    sonar_asignado = asignar_sonar_a_gps_mas_cercano(df, gps, params)
    if sonar_asignado.empty:
        raise RuntimeError("Todos los pings sonar fueron descartados por umbral temporal")

    # 4. Agregacion por GPS
    gpsagg = resumir_por_gps(gps, sonar_asignado)
    if gpsagg.empty:
        raise RuntimeError("Error en agregacion por GPS")

    # 5. Proyeccion
    gpsxy = proyectar_xy(gpsagg, params)
    
    # 6. Deteccion de lanzamientos
    launch = detectar_lanzamientos(gpsxy, params)
    
    # 7. Suavizado
    smooth = suavizar_trayectoria_por_lanzamiento(launch, params)

    # 8. Exportacion
    base = os.path.splitext(os.path.basename(path))[0]
    outname = base + "_procesado.gpkg"
    out_path = os.path.join(os.path.dirname(path) or ".", outname)

    exportar_gpkg(smooth, out_path, params)
    
    return out_path


# =============================================================================
# INTERFAZ GRAFICA Y MAIN
# =============================================================================

def seleccionar_archivos_gui():
    """
    Abre dialogo PyQt5 para seleccionar uno o varios archivos CSV.
    
    Retorna
    -------
    archivos : tuple of str
        Tupla con rutas completas de archivos seleccionados
        Tupla vacia si se cancela el dialogo
        
    Notas
    -----
    - Permite seleccion multiple con Ctrl+clic o Shift+clic
    - El dialogo se cierra automaticamente tras la seleccion
    - No requiere crear una ventana principal (usa QFileDialog.getOpenFileNames)
    """
    app = QApplication(sys.argv)
    
    archivos, _ = QFileDialog.getOpenFileNames(
        None,
        "Selecciona archivos CSV de Deeper",
        "",
        "Archivos CSV (*.csv);;Todos los archivos (*.*)"
    )
    
    return tuple(archivos)


def main():
    """
    Punto de entrada principal del script.
    
    Flujo:
    1. Configura parametros
    2. Abre dialogo de seleccion de archivos
    3. Procesa cada archivo seleccionado
    4. Reporta resumen de exito/fallos
    
    Parametros hardcodeados (modificables):
    - max_dt_ms: 1000ms - umbral GPS-Sonar
    - dt_s: 5s - umbral temporal de lanzamiento
    - dist_m: 10m - umbral espacial de lanzamiento
    - window: 9 - ventana Savitzky-Golay
    - poly: 2 - orden polinomico SGolay
    - CRS trabajo: EPSG:25830 (UTM 30N)
    
    Notas
    -----
    Los parametros pueden exponerse a GUI en futuras versiones.
    Por ahora se configuran aqui para facil ajuste.
    """
    
    # -------------------------------------------------------------------------
    # PARAMETROS DE CONFIGURACION
    # -------------------------------------------------------------------------
    # Estos valores pueden modificarse segun las caracteristicas de los datos
    # o el tipo de adquisicion (barco vs casting)
    
    params = {
        "gps": {
            "max_dt_ms": 1000  # Umbral maximo de diferencia temporal GPS-Sonar
                               # 1000ms captura ~13 pings sonar por GPS
                               # Aumentar si hay gaps temporales largos
        },
        "lanzamientos": {
            "dt_s": 5.0,       # Salto temporal para nuevo lanzamiento (segundos)
                               # Casting: 3-5s | Barco: 10-20s
            "dist_m": 10.0     # Salto espacial para nuevo lanzamiento (metros)
                               # Casting: 5-10m | Barco: 50-100m
        },
        "sgolay": {
            "window": 9,       # Ventana Savitzky-Golay (debe ser impar)
                               # Valores tipicos: 7, 9, 11, 13
                               # Mayor ventana = mas suavizado
            "poly": 2          # Orden polinomico (tipicamente 2 o 3)
                               # 2 = parabolico, 3 = cubico
        },
        "crs": {
            "entrada": "EPSG:4326",    # WGS84 (coordenadas GPS)
            "trabajo": "EPSG:25830"    # UTM 30N (apropiado para Espana peninsular)
                                        # Modificar segun zona geografica:
                                        # EPSG:25829 = UTM 29N
                                        # EPSG:25831 = UTM 31N
        },
        "export": {
            "layer": "deeper"   # Nombre de capa en GeoPackage
        }
    }
    
    # -------------------------------------------------------------------------
    # INICIO DEL PROCESAMIENTO
    # -------------------------------------------------------------------------
    
    print("\n" + "="*70)
    print("PIPELINE PROCESAMIENTO DEEPER".center(70))
    print("="*70)
    print("\nParametros configurados:")
    print(f"  Umbral GPS-Sonar: {params['gps']['max_dt_ms']} ms")
    print(f"  Lanzamientos: dt>{params['lanzamientos']['dt_s']}s OR dist>{params['lanzamientos']['dist_m']}m")
    print(f"  SGolay: window={params['sgolay']['window']}, poly={params['sgolay']['poly']}")
    print(f"  CRS trabajo: {params['crs']['trabajo']}")
    print("="*70)
    
    # Seleccion de archivos via GUI
    archivos = seleccionar_archivos_gui()
    
    if not archivos:
        print("\nNo se selecciono ningun archivo. Saliendo...")
        return
    
    print(f"\nArchivos seleccionados: {len(archivos)}")
    for i, f in enumerate(archivos, 1):
        print(f"  {i}. {os.path.basename(f)}")
    
    # Procesar cada archivo
    ok = 0
    bad = 0
    
    for path in archivos:
        try:
            procesar_csv(path, params)
            ok += 1
        except Exception as e:
            bad += 1
            print(f"\nError en {os.path.basename(path)}:")
            print(f"  {e}")
    
    # Resumen final
    print("\n" + "="*70)
    print("RESUMEN".center(70))
    print("="*70)
    print(f"Correctos: {ok}")
    print(f"Fallidos:  {bad}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
