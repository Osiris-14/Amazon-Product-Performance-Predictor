"""
report.py
---------
Generates a professional PDF report using ReportLab.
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


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("T", parent=base["Title"],
            fontSize=26, textColor=ORANGE, spaceAfter=6),
        "sub":   ParagraphStyle("S", parent=base["Normal"],
            fontSize=13, textColor=BLUE, italic=True, spaceAfter=4),
        "h1":    ParagraphStyle("H1", parent=base["Heading1"],
            fontSize=15, textColor=ORANGE, spaceBefore=18, spaceAfter=6),
        "h2":    ParagraphStyle("H2", parent=base["Heading2"],
            fontSize=12, textColor=BLUE, spaceBefore=10, spaceAfter=4),
        "body":  ParagraphStyle("B", parent=base["Normal"],
            fontSize=10, textColor=colors.HexColor("#24292f"),
            leading=15, spaceAfter=6, alignment=4),
        "bullet":ParagraphStyle("BL", parent=base["Normal"],
            fontSize=10, textColor=colors.HexColor("#24292f"),
            leading=14, leftIndent=18, spaceAfter=3),
        "footer":ParagraphStyle("F", parent=base["Normal"],
            fontSize=8, textColor=LGRAY, alignment=1),
        "kpi_v": ParagraphStyle("KV", parent=base["Normal"],
            fontSize=22, textColor=ORANGE, alignment=1, fontName="Helvetica-Bold"),
        "kpi_l": ParagraphStyle("KL", parent=base["Normal"],
            fontSize=8, textColor=LGRAY, alignment=1),
    }


def _tbl_style(header_color=None):
    hc = header_color or DARK
    border = colors.HexColor("#d0d7de")
    return TableStyle([
        ("BACKGROUND", (0,0), (-1,0), hc),
        ("TEXTCOLOR",  (0,0), (-1,0), WHITE),
        ("FONTNAME",   (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",   (0,0), (-1,-1), 9),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [WHITE, CREAM]),
        ("BOX",        (0,0), (-1,-1), 0.4, border),
        ("INNERGRID",  (0,0), (-1,-1), 0.3, border),
        ("ALIGN",      (1,0), (-1,-1), "CENTER"),
        ("TOPPADDING", (0,0), (-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1),5),
        ("LEFTPADDING",(0,0),(-1,-1),8),
    ])


def generate_report(metrics: dict, insights: dict, chart_paths: list,
                    output_path: str = "outputs/report.pdf") -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc = SimpleDocTemplate(output_path, pagesize=letter,
                            leftMargin=0.85*inch, rightMargin=0.85*inch,
                            topMargin=0.9*inch, bottomMargin=0.9*inch)
    S = _styles()
    story = []
    today = datetime.today().strftime("%B %d, %Y")

    # ── Cover ─────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.5*inch))
    story.append(Paragraph("Amazon Product Performance Predictor", S["title"]))
    story.append(Paragraph("Machine Learning Analysis — Business Insights Report", S["sub"]))
    story.append(Spacer(1, 0.15*inch))
    story.append(Paragraph(f"Generated: {today}", S["footer"]))
    story.append(Spacer(1, 0.3*inch))

    # KPI cards
    kpi_rows = [
        [Paragraph("Total Products", S["kpi_l"]),
         Paragraph("Avg Rating", S["kpi_l"]),
         Paragraph("Avg Price", S["kpi_l"]),
         Paragraph("Median Sales/Mo", S["kpi_l"])],
        [Paragraph(f"{insights.get('total_products', 'N/A'):,}", S["kpi_v"]),
         Paragraph(str(insights.get("avg_rating", "N/A")), S["kpi_v"]),
         Paragraph(f"${insights.get('avg_price', 'N/A')}", S["kpi_v"]),
         Paragraph(f"{insights.get('median_sales', 'N/A'):.0f}", S["kpi_v"])],
    ]
    kpi_tbl = Table(kpi_rows, colWidths=[1.6*inch]*4)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,-1),CREAM),
        ("BOX",(0,0),(-1,-1),0.5,colors.HexColor("#d0d7de")),
        ("INNERGRID",(0,0),(-1,-1),0.3,colors.HexColor("#d0d7de")),
        ("ALIGN",(0,0),(-1,-1),"CENTER"),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("TOPPADDING",(0,0),(-1,-1),10),
        ("BOTTOMPADDING",(0,0),(-1,-1),10),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 0.3*inch))

    # Model metrics
    story.append(Paragraph("Model Performance", S["h2"]))
    m_rows = [
        ["Metric", "Value", "Interpretation"],
        ["MAE (log scale)",  str(metrics.get("MAE",  "—")), "Mean absolute error on log-sales"],
        ["RMSE (log scale)", str(metrics.get("RMSE", "—")), "Root mean squared error"],
        ["R² Score",         str(metrics.get("R2",   "—")), "Variance explained (0–1)"],
        ["CV R² (5-fold)",   f"{metrics.get('cv_mean','—')} ± {metrics.get('cv_std','—')}",
         "Cross-validated R² stability"],
    ]
    m_tbl = Table(m_rows, colWidths=[1.6*inch, 1.4*inch, 3.7*inch])
    m_tbl.setStyle(_tbl_style())
    story.append(m_tbl)
    story.append(Spacer(1, 0.2*inch))

    # Forecast chart
    chart_map = {os.path.basename(p): p for p in chart_paths}
    for chart_name, w, h in [
        ("pred_vs_actual.png", 6.5*inch, 2.9*inch),
    ]:
        if chart_name in chart_map and os.path.exists(chart_map[chart_name]):
            story.append(Image(chart_map[chart_name], width=w, height=h))
    story.append(PageBreak())

    # ── Business Objective ────────────────────────────────────────────────────
    story.append(Paragraph("1. Business Objective", S["h1"]))
    story.append(Paragraph(
        "E-commerce sellers face a persistent challenge: identifying which products will achieve "
        "the highest sales volume before committing to inventory or ad spend. This project "
        "builds a predictive model that scores any Amazon product's expected monthly purchase "
        "volume using publicly available product attributes — price, rating, reviews, category, "
        "and promotional flags — enabling data-driven decisions on pricing strategy, "
        "inventory planning, and category selection.", S["body"]))

    story.append(Paragraph("2. Dataset Overview", S["h1"]))
    story.append(Paragraph(
        "The dataset contains 42,675 Amazon product listings across 15 electronics "
        "sub-categories, collected in August 2025. After cleaning and imputation, "
        "32,164 records with valid sales data were used for modelling.", S["body"]))

    ds_rows = [
        ["Field", "Type", "Description"],
        ["discounted_price", "Float", "Current sale price (USD)"],
        ["original_price",   "Float", "Pre-discount list price"],
        ["discount_percentage","Float","Discount as a percentage"],
        ["product_rating",   "Float", "Star rating (1.0 – 5.0)"],
        ["total_reviews",    "Int",   "Cumulative review count"],
        ["purchased_last_month","Int","Monthly sales proxy (target)"],
        ["is_best_seller",   "String","Badge status (Best Seller / No Badge)"],
        ["is_sponsored",     "String","Organic vs. Sponsored listing"],
        ["has_coupon",       "String","Coupon availability and type"],
        ["product_category", "String","Electronics sub-category (15 values)"],
    ]
    ds_tbl = Table(ds_rows, colWidths=[2.0*inch, 0.9*inch, 3.8*inch])
    ds_tbl.setStyle(_tbl_style())
    story.append(ds_tbl)
    story.append(Spacer(1, 0.2*inch))

    # Price vs Sales chart
    for c, w, h in [("price_vs_sales.png", 6.5*inch, 3.1*inch)]:
        if c in chart_map and os.path.exists(chart_map[c]):
            story.append(Image(chart_map[c], width=w, height=h))
    story.append(PageBreak())

    # ── Methodology ───────────────────────────────────────────────────────────
    story.append(Paragraph("3. Methodology", S["h1"]))
    story.append(Paragraph("3.1 Feature Engineering", S["h2"]))
    for item in [
        "Log-transformation of price, reviews and sales to reduce right-skew",
        "Cyclical and binary encoding of promotional flags (best_seller, coupon, sponsored)",
        "Derived ratio features: price_ratio, review_density",
        "One-hot encoding of product_category (15 dummy variables)",
        "StandardScaler normalization before model fitting",
    ]:
        story.append(Paragraph(f"• {item}", S["bullet"]))

    story.append(Paragraph("3.2 Model Selection", S["h2"]))
    story.append(Paragraph(
        "Three algorithms were trained and evaluated on an 80/20 random split. "
        "The winner was selected by R² on the held-out test set:", S["body"]))

    comp_rows = [
        ["Algorithm",         "MAE",  "RMSE", "R²"],
        ["Ridge Regression",  str(metrics.get("MAE_ridge","—")),
                              str(metrics.get("RMSE_ridge","—")),
                              str(metrics.get("R2_ridge","—"))],
        ["Random Forest",     str(metrics.get("MAE_rf","—")),
                              str(metrics.get("RMSE_rf","—")),
                              str(metrics.get("R2_rf","—"))],
        ["Gradient Boosting", str(metrics.get("MAE_gb","—")),
                              str(metrics.get("RMSE_gb","—")),
                              str(metrics.get("R2_gb","—"))],
    ]
    comp_tbl = Table(comp_rows, colWidths=[2.5*inch, 1.5*inch, 1.5*inch, 1.2*inch])
    comp_tbl.setStyle(_tbl_style())
    story.append(comp_tbl)
    story.append(Spacer(1, 0.2*inch))

    for c, w, h in [("feature_importance.png", 6.5*inch, 3.4*inch)]:
        if c in chart_map and os.path.exists(chart_map[c]):
            story.append(Image(chart_map[c], width=w, height=h))
    story.append(PageBreak())

    # ── Business Insights ─────────────────────────────────────────────────────
    story.append(Paragraph("4. Business Insights", S["h1"]))

    story.append(Paragraph("4.1 Category Performance", S["h2"]))
    for c, w, h in [("category_performance.png", 6.5*inch, 3.1*inch)]:
        if c in chart_map and os.path.exists(chart_map[c]):
            story.append(Image(chart_map[c], width=w, height=h))

    cat_insights = [
        f"Best-performing category by median monthly sales: {insights.get('best_category', 'N/A')}",
        f"Discount presence correlates with +{insights.get('discount_lift_pct','N/A')}% higher median sales",
        f"Best Seller badge adds +{insights.get('best_seller_lift','N/A')} units/month vs untagged products",
        f"Review count and sales volume have a Pearson correlation of {insights.get('review_sales_corr','N/A')}",
        f"Sweet spot price range for maximum sales: {insights.get('best_price_bucket','N/A')}",
    ]
    for item in cat_insights:
        story.append(Paragraph(f"• {item}", S["bullet"]))

    story.append(Spacer(1, 0.2*inch))
    story.append(Paragraph("4.2 Pricing & Discount Strategy", S["h2"]))
    for c, w, h in [("discount_impact.png", 6.5*inch, 3.0*inch)]:
        if c in chart_map and os.path.exists(chart_map[c]):
            story.append(Image(chart_map[c], width=w, height=h))
    story.append(PageBreak())

    # ── Rating Analysis ───────────────────────────────────────────────────────
    story.append(Paragraph("4.3 Rating Analysis", S["h1"]))
    for c, w, h in [("rating_distribution.png", 6.5*inch, 3.1*inch)]:
        if c in chart_map and os.path.exists(chart_map[c]):
            story.append(Image(chart_map[c], width=w, height=h))

    story.append(Paragraph("5. Recommendations", S["h1"]))
    recs = [
        ("Prioritize Power & Batteries and Wearables",
         "These categories show the highest median monthly purchase volumes in the dataset."),
        ("Target the sweet-spot price range",
         f"Products priced in the {insights.get('best_price_bucket','$0-20')} range "
         "consistently outperform other price segments in sales volume."),
        ("Activate promotional levers",
         f"Discounted products sell +{insights.get('discount_lift_pct','N/A')}% more than full-price "
         "listings. Sellers should run at least one promotional mechanism (coupon, deal, or Best Seller tag)."),
        ("Invest in review growth",
         f"Review count has a {insights.get('review_sales_corr','N/A')} Pearson correlation "
         "with sales — the single most controllable growth lever."),
        ("Monitor sponsored ROI carefully",
         "Sponsored listings are prevalent but organic products have comparable or higher "
         "average ratings, suggesting content quality and review velocity matter more than paid placement."),
    ]
    for title, body in recs:
        story.append(Paragraph(f"<b>{title}:</b> {body}", S["bullet"]))
        story.append(Spacer(1, 0.06*inch))

    story.append(Spacer(1, 0.4*inch))
    story.append(Paragraph(
        f"Amazon Product Performance Predictor  ·  {today}  ·  Generated by main.py",
        S["footer"]))

    doc.build(story)
    print(f"[report] PDF saved → {output_path}")
