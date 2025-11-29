from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
import tempfile


def create_sales_report(
    sales_overview,
    trend_info,
    ai_explanation,
    forecast_chart_path,
    what_if_result=None
):
    """
    Generates a PDF report and returns the file path.
    """

    # Temporary PDF file
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    pdf_path = tmp.name

    doc = SimpleDocTemplate(pdf_path, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    # Title
    story.append(Paragraph("<b>AI-Powered Sales Forecast Report</b>", styles['Title']))
    story.append(Spacer(1, 20))

    # 1. Sales Overview
    story.append(Paragraph("<b>1. Sales Overview</b>", styles['Heading2']))
    for k, v in sales_overview.items():
        story.append(Paragraph(f"{k}: {v}", styles['Normal']))
    story.append(Spacer(1, 12))

    # 2. Trend Summary
    story.append(Paragraph("<b>2. Trend Summary</b>", styles['Heading2']))
    for k, v in trend_info.items():
        story.append(Paragraph(f"{k}: {v}", styles['Normal']))
    story.append(Spacer(1, 12))

    # 3. AI Explanation
    story.append(Paragraph("<b>3. AI Explanation</b>", styles['Heading2']))
    story.append(Paragraph(ai_explanation, styles['Normal']))
    story.append(Spacer(1, 12))

    # 4. Forecast Chart
    story.append(Paragraph("<b>4. Forecast Graph</b>", styles['Heading2']))
    story.append(Image(forecast_chart_path, width=480, height=240))
    story.append(Spacer(1, 12))

    # 5. What-If (If provided)
    if what_if_result:
        story.append(Paragraph("<b>5. What-If Scenario Analysis</b>", styles['Heading2']))
        story.append(Paragraph(what_if_result, styles['Normal']))
        story.append(Spacer(1, 12))

    doc.build(story)

    return pdf_path
