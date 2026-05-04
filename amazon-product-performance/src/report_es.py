"""
report_es.py
------------
Genera el reporte PDF profesional en ESPAÑOL usando ReportLab.
Traducción completa de report.py al español.
"""

import os
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

ORANGE = colors.HexColor("#f78166")
BLUE   = colors.HexColor("#58a6ff")
GREEN  = colors.HexColor("#3fb950")
DARK   = colors.HexColor("#0d1117")
LGRAY  = colors.HexColor("#8b949e")
CREAM  = colors.HexColor("#f6f8fa")
WHITE  = colors.white


def _estilos():
    base = getSampleStyleSheet()
    return {
        "titulo": ParagraphStyle("T", parent=base["Title"],
            fontSize=24, textColor=ORANGE, spaceAfter=6),
        "sub":    ParagraphStyle("S", parent=base["Normal"],
            fontSize=12, textColor=BLUE, italic=True, spaceAfter=4),
        "h1":     ParagraphStyle("H1", parent=base["Heading1"],
            fontSize=15, textColor=ORANGE, spaceBefore=18, spaceAfter=6),
        "h2":     ParagraphStyle("H2", parent=base["Heading2"],
            fontSize=12, textColor=BLUE, spaceBefore=10, spaceAfter=4),
        "cuerpo": ParagraphStyle("B", parent=base["Normal"],
            fontSize=10, textColor=colors.HexColor("#24292f"),
            leading=15, spaceAfter=6, alignment=4),
        "viñeta": ParagraphStyle("BL", parent=base["Normal"],
            fontSize=10, textColor=colors.HexColor("#24292f"),
            leading=14, leftIndent=18, spaceAfter=3),
        "pie":    ParagraphStyle("F", parent=base["Normal"],
            fontSize=8, textColor=LGRAY, alignment=1),
        "kpi_v":  ParagraphStyle("KV", parent=base["Normal"],
            fontSize=22, textColor=ORANGE, alignment=1, fontName="Helvetica-Bold"),
        "kpi_l":  ParagraphStyle("KL", parent=base["Normal"],
            fontSize=8, textColor=LGRAY, alignment=1),
    }


def _estilo_tabla(color_encabezado=None):
    hc = color_encabezado or DARK
    borde = colors.HexColor("#d0d7de")
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), hc),
        ("TEXTCOLOR",  (0, 0), (-1, 0), WHITE),
        ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",   (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, CREAM]),
        ("BOX",        (0, 0), (-1, -1), 0.4, borde),
        ("INNERGRID",  (0, 0), (-1, -1), 0.3, borde),
        ("ALIGN",      (1, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ])


def generate_report_es(metrics: dict, insights: dict, chart_paths: list,
                       output_path: str = "outputs/reporte_es.pdf") -> None:
    """
    Genera el reporte PDF completo en español.

    Args:
        metrics     : Diccionario de métricas del mejor modelo.
        insights    : Diccionario de insights de negocio.
        chart_paths : Lista de rutas absolutas a los gráficos generados.
        output_path : Ruta de salida para el PDF.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc = SimpleDocTemplate(
        output_path, pagesize=letter,
        leftMargin=0.85 * inch, rightMargin=0.85 * inch,
        topMargin=0.9 * inch,  bottomMargin=0.9 * inch
    )
    S = _estilos()
    historia = []
    hoy = datetime.today().strftime("%d de %B de %Y")

    # ── Portada ───────────────────────────────────────────────────────────────
    historia.append(Spacer(1, 0.5 * inch))
    historia.append(Paragraph("Predictor de Rendimiento de Productos Amazon", S["titulo"]))
    historia.append(Paragraph(
        "Análisis de Machine Learning — Reporte de Insights de Negocio", S["sub"]))
    historia.append(Spacer(1, 0.15 * inch))
    historia.append(Paragraph(f"Generado el: {hoy}", S["pie"]))
    historia.append(Spacer(1, 0.3 * inch))

    # Tarjetas KPI
    filas_kpi = [
        [Paragraph("Total Productos",    S["kpi_l"]),
         Paragraph("Calif. Promedio",    S["kpi_l"]),
         Paragraph("Precio Promedio",    S["kpi_l"]),
         Paragraph("Ventas Medianas/Mes", S["kpi_l"])],
        [Paragraph(f"{insights.get('total_products', 'N/A'):,}",   S["kpi_v"]),
         Paragraph(str(insights.get("avg_rating", "N/A")),         S["kpi_v"]),
         Paragraph(f"${insights.get('avg_price', 'N/A')}",         S["kpi_v"]),
         Paragraph(f"{insights.get('median_sales', 'N/A'):.0f}",   S["kpi_v"])],
    ]
    tabla_kpi = Table(filas_kpi, colWidths=[1.6 * inch] * 4)
    tabla_kpi.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), CREAM),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#d0d7de")),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d0d7de")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",    (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    historia.append(tabla_kpi)
    historia.append(Spacer(1, 0.3 * inch))

    # Métricas del modelo
    historia.append(Paragraph("Rendimiento del Modelo", S["h2"]))
    filas_metricas = [
        ["Métrica",         "Valor",                                       "Interpretación"],
        ["MAE (escala log)", str(metrics.get("MAE", "—")),                 "Error absoluto medio en log-ventas"],
        ["RMSE (escala log)", str(metrics.get("RMSE", "—")),               "Raíz del error cuadrático medio"],
        ["Puntuación R²",   str(metrics.get("R2", "—")),                   "Varianza explicada (0–1)"],
        ["CV R² (5 pliegues)", f"{metrics.get('cv_mean','—')} ± {metrics.get('cv_std','—')}",
         "Estabilidad de R² en validación cruzada"],
    ]
    tabla_m = Table(filas_metricas, colWidths=[1.6 * inch, 1.4 * inch, 3.7 * inch])
    tabla_m.setStyle(_estilo_tabla())
    historia.append(tabla_m)
    historia.append(Spacer(1, 0.2 * inch))

    # Gráfico de predicción vs real
    mapa_graficos = {os.path.basename(p): p for p in chart_paths}
    for nombre, w, h in [("pred_vs_actual.png", 6.5 * inch, 2.9 * inch)]:
        if nombre in mapa_graficos and os.path.exists(mapa_graficos[nombre]):
            historia.append(Image(mapa_graficos[nombre], width=w, height=h))
    historia.append(PageBreak())

    # ── 1. Objetivo de Negocio ────────────────────────────────────────────────
    historia.append(Paragraph("1. Objetivo de Negocio", S["h1"]))
    historia.append(Paragraph(
        "Los vendedores de comercio electrónico enfrentan un desafío persistente: identificar qué "
        "productos alcanzarán el mayor volumen de ventas antes de comprometerse con el inventario "
        "o el presupuesto publicitario. Este proyecto construye un modelo predictivo que estima el "
        "volumen de compras mensuales esperado de cualquier producto de Amazon utilizando atributos "
        "públicos del producto — precio, calificación, reseñas, categoría y marcadores promocionales — "
        "habilitando decisiones basadas en datos para estrategias de precios, planificación de "
        "inventario y selección de categorías.", S["cuerpo"]))

    # ── 2. Descripción del Dataset ────────────────────────────────────────────
    historia.append(Paragraph("2. Descripción del Dataset", S["h1"]))
    historia.append(Paragraph(
        "El dataset contiene 42,675 listados de productos de Amazon en 15 subcategorías de "
        "electrónica, recopilados en agosto de 2025. Tras la limpieza e imputación, se utilizaron "
        "32,164 registros con datos de ventas válidos para el modelado.", S["cuerpo"]))

    filas_ds = [
        ["Campo",                 "Tipo",   "Descripción"],
        ["discounted_price",      "Float",  "Precio de venta actual (USD)"],
        ["original_price",        "Float",  "Precio de lista sin descuento"],
        ["discount_percentage",   "Float",  "Descuento expresado en porcentaje"],
        ["product_rating",        "Float",  "Calificación con estrellas (1.0 – 5.0)"],
        ["total_reviews",         "Entero", "Número acumulado de reseñas"],
        ["purchased_last_month",  "Entero", "Proxy de ventas mensuales (variable objetivo)"],
        ["is_best_seller",        "Cadena", "Estado de insignia (Best Seller / Sin Insignia)"],
        ["is_sponsored",          "Cadena", "Listado orgánico vs. patrocinado"],
        ["has_coupon",            "Cadena", "Disponibilidad y tipo de cupón"],
        ["product_category",      "Cadena", "Subcategoría de electrónica (15 valores)"],
    ]
    tabla_ds = Table(filas_ds, colWidths=[2.0 * inch, 0.9 * inch, 3.8 * inch])
    tabla_ds.setStyle(_estilo_tabla())
    historia.append(tabla_ds)
    historia.append(Spacer(1, 0.2 * inch))

    # Gráfico precio vs ventas
    for c, w, h in [("price_vs_sales.png", 6.5 * inch, 3.1 * inch)]:
        if c in mapa_graficos and os.path.exists(mapa_graficos[c]):
            historia.append(Image(mapa_graficos[c], width=w, height=h))
    historia.append(PageBreak())

    # ── 3. Metodología ────────────────────────────────────────────────────────
    historia.append(Paragraph("3. Metodología", S["h1"]))
    historia.append(Paragraph("3.1 Ingeniería de Características", S["h2"]))
    for item in [
        "Transformación logarítmica de precio, reseñas y ventas para reducir la asimetría positiva",
        "Codificación binaria de marcadores promocionales (best_seller, cupón, patrocinado)",
        "Características de razón derivadas: price_ratio, review_density",
        "Codificación one-hot de product_category (15 variables dummy)",
        "Normalización con StandardScaler antes del ajuste del modelo",
    ]:
        historia.append(Paragraph(f"• {item}", S["viñeta"]))

    historia.append(Paragraph("3.2 Selección del Modelo", S["h2"]))
    historia.append(Paragraph(
        "Se entrenaron y evaluaron tres algoritmos en una división aleatoria 80/20. "
        "El ganador fue seleccionado por R² en el conjunto de prueba reservado:", S["cuerpo"]))

    filas_comp = [
        ["Algoritmo",          "MAE",                               "RMSE",                              "R²"],
        ["Ridge Regression",   str(metrics.get("MAE_ridge", "—")), str(metrics.get("RMSE_ridge", "—")), str(metrics.get("R2_ridge", "—"))],
        ["Random Forest",      str(metrics.get("MAE_rf", "—")),    str(metrics.get("RMSE_rf", "—")),    str(metrics.get("R2_rf", "—"))],
        ["Gradient Boosting",  str(metrics.get("MAE_gb", "—")),    str(metrics.get("RMSE_gb", "—")),    str(metrics.get("R2_gb", "—"))],
    ]
    tabla_comp = Table(filas_comp, colWidths=[2.5 * inch, 1.5 * inch, 1.5 * inch, 1.2 * inch])
    tabla_comp.setStyle(_estilo_tabla())
    historia.append(tabla_comp)
    historia.append(Spacer(1, 0.2 * inch))

    for c, w, h in [("feature_importance.png", 6.5 * inch, 3.4 * inch)]:
        if c in mapa_graficos and os.path.exists(mapa_graficos[c]):
            historia.append(Image(mapa_graficos[c], width=w, height=h))
    historia.append(PageBreak())

    # ── 4. Insights de Negocio ────────────────────────────────────────────────
    historia.append(Paragraph("4. Insights de Negocio", S["h1"]))

    historia.append(Paragraph("4.1 Rendimiento por Categoría", S["h2"]))
    for c, w, h in [("category_performance.png", 6.5 * inch, 3.1 * inch)]:
        if c in mapa_graficos and os.path.exists(mapa_graficos[c]):
            historia.append(Image(mapa_graficos[c], width=w, height=h))

    insights_cat = [
        f"Mejor categoría por ventas mensuales medianas: {insights.get('best_category', 'N/A')}",
        f"La presencia de descuento se correlaciona con un {insights.get('discount_lift_pct','N/A')}% más de ventas medianas",
        f"La insignia 'Best Seller' agrega +{insights.get('best_seller_lift','N/A')} unidades/mes vs. productos sin etiqueta",
        f"El número de reseñas y el volumen de ventas tienen una correlación de Pearson de {insights.get('review_sales_corr','N/A')}",
        f"Rango de precio óptimo para máximas ventas: {insights.get('best_price_bucket','N/A')}",
    ]
    for item in insights_cat:
        historia.append(Paragraph(f"• {item}", S["viñeta"]))

    historia.append(Spacer(1, 0.2 * inch))
    historia.append(Paragraph("4.2 Estrategia de Precios y Descuentos", S["h2"]))
    for c, w, h in [("discount_impact.png", 6.5 * inch, 3.0 * inch)]:
        if c in mapa_graficos and os.path.exists(mapa_graficos[c]):
            historia.append(Image(mapa_graficos[c], width=w, height=h))
    historia.append(PageBreak())

    # ── Análisis de Calificaciones ────────────────────────────────────────────
    historia.append(Paragraph("4.3 Análisis de Calificaciones", S["h1"]))
    for c, w, h in [("rating_distribution.png", 6.5 * inch, 3.1 * inch)]:
        if c in mapa_graficos and os.path.exists(mapa_graficos[c]):
            historia.append(Image(mapa_graficos[c], width=w, height=h))

    # ── 5. Recomendaciones ────────────────────────────────────────────────────
    historia.append(Paragraph("5. Recomendaciones", S["h1"]))
    recomendaciones = [
        ("Priorizar Energía y Baterías y Accesorios Portátiles",
         "Estas categorías muestran los mayores volúmenes de compras mensuales medianas en el dataset."),
        ("Apuntar al rango de precio óptimo",
         f"Los productos con precio en el rango {insights.get('best_price_bucket','$0-20')} "
         "superan consistentemente a otros segmentos de precio en volumen de ventas."),
        ("Activar palancas promocionales",
         f"Los productos con descuento venden un +{insights.get('discount_lift_pct','N/A')}% más que los de precio completo. "
         "Los vendedores deben ejecutar al menos un mecanismo promocional (cupón, oferta o etiqueta Best Seller)."),
        ("Invertir en crecimiento de reseñas",
         f"El número de reseñas tiene una correlación de Pearson de {insights.get('review_sales_corr','N/A')} "
         "con las ventas — la palanca de crecimiento más controlable."),
        ("Monitorear el ROI de listados patrocinados",
         "Los listados patrocinados son prevalentes, pero los productos orgánicos tienen calificaciones "
         "promedio comparables o superiores, lo que sugiere que la calidad del contenido y la velocidad "
         "de reseñas importan más que el posicionamiento pagado."),
    ]
    for titulo_rec, cuerpo_rec in recomendaciones:
        historia.append(Paragraph(f"<b>{titulo_rec}:</b> {cuerpo_rec}", S["viñeta"]))
        historia.append(Spacer(1, 0.06 * inch))

    historia.append(Spacer(1, 0.4 * inch))
    historia.append(Paragraph(
        f"Predictor de Rendimiento de Productos Amazon  ·  {hoy}  ·  Generado por el pipeline",
        S["pie"]))

    doc.build(historia)
    print(f"[reporte_es] PDF guardado → {output_path}")
