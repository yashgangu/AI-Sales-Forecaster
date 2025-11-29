"""
Simple Streamlit app for AI-Powered Sales Forecaster.
Perfect for beginners and business users.
"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import tempfile
import os
import plotly.io as pio
pio.renderers.default = "plotly_mimetype"




# PDF generation
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet

# Import our simple modules
from data_processor import load_data, prepare_prophet_data, detect_trends
from prophet_forecaster import forecast_sales
from ai_explainer import AIExplainer, get_explanation_without_api
from report_generator import create_sales_report

# Page configuration
st.set_page_config(
    page_title="AI Sales Forecaster",
    page_icon="📈",
    layout="wide"
)

# Title
st.title("📈 AI-Powered Sales Forecaster")
st.markdown("**Predict and understand sales trends using AI**")

# Load data (cached)
@st.cache_data
def load_sales_data():
    return load_data('store_sales.csv')

df = load_sales_data()

# Sidebar
st.sidebar.header("⚙️ Settings")

# Store selection
stores = sorted(df['store'].unique())
selected_store = st.sidebar.selectbox("Select Store", options=stores, index=0)

# Forecast periods
forecast_periods = st.sidebar.slider("Months to Forecast", min_value=1, max_value=24, value=12)

# AI Explanation toggle
use_ai = st.sidebar.checkbox("Enable AI Explanations", value=True,
                             help="Requires Groq API key in .env file")

# Main tabs
tab1, tab2, tab3 = st.tabs(["📊 Overview", "🔮 Forecast", "💡 What-If"])

# -----------------------
# Tab 1: Overview
# -----------------------
with tab1:
    st.header("Data Overview")

    # Filter data for selected store
    store_df = df[df['store'] == selected_store].copy()
    monthly_data = prepare_prophet_data(store_df, store_id=selected_store, period='M')

    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Sales", f"${monthly_data['y'].sum():,.2f}")
    with col2:
        st.metric("Average Sales", f"${monthly_data['y'].mean():,.2f}")
    with col3:
        st.metric("Max Sales", f"${monthly_data['y'].max():,.2f}")
    with col4:
        st.metric("Min Sales", f"${monthly_data['y'].min():,.2f}")

    # Ensure date column is sorted
    monthly_data = monthly_data.sort_values("ds")

    # Plot historical sales (displayed figure)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly_data['ds'],
        y=monthly_data['y'],
        mode='lines+markers',
        name='Sales',
        line=dict(color='#1f77b4', width=2),
        marker=dict(size=6)
    ))
    fig.update_layout(
        title=f"Historical Sales - Store {selected_store}",
        xaxis_title="Date",
        yaxis_title="Sales ($)",
        template='plotly_white',
        height=400
    )

    # IMPORTANT: display the fig in Streamlit (do NOT export this same fig directly)
    st.plotly_chart(fig, use_container_width=True)

    # Trend detection
    st.subheader("Trend Analysis")
    trend_info = detect_trends(monthly_data)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Trend Direction", trend_info['trend_direction'].title())
    with col2:
        st.metric("Growth Rate", f"{trend_info['growth_rate']:.2f}%")
    with col3:
        st.metric("Has Seasonality", "Yes" if trend_info['has_seasonality'] else "No")

    # AI Explanation
    if use_ai:
        st.subheader("🤖 AI Trend Explanation")
        try:
            explainer = AIExplainer()
            explanation = explainer.explain_trends(trend_info)
            st.info(explanation)
        except ValueError as e:
            error_msg = str(e)
            if 'api key' in error_msg.lower() or 'not found' in error_msg.lower():
                st.info("""
                **Groq API Key Not Found**

                To use AI explanations, you need a Groq API key:
                1. Get a free key from: https://console.groq.com
                2. Create a `.env` file with: `GROQ_API_KEY=your_key_here`
                3. Restart the app

                Or disable AI explanations in the sidebar to use simple explanations.
                """)
            else:
                st.warning(f"Configuration issue: {error_msg}")
            explanation = get_explanation_without_api(trend_info)
            st.info("**Simple Explanation:** " + explanation)
        except ImportError as e:
            error_msg = str(e)
            if 'groq' in error_msg.lower() or 'proxies' in error_msg.lower() or 'unexpected keyword' in error_msg.lower():
                st.warning("""
                **Groq Package Issue Detected**

                The Groq package needs to be updated. Run this command:
                ```bash
                pip install groq --upgrade
                ```

                Then restart your Streamlit app. For now, showing a simple explanation below.
                """)
            explanation = get_explanation_without_api(trend_info)
            st.info("**Simple Explanation:** " + explanation)
        except Exception as e:
            explanation = get_explanation_without_api(trend_info)
            st.info("**Simple Explanation:** " + explanation)
            st.warning(f"AI explanation unavailable: {str(e)}")

# -----------------------
# Tab 2: Forecast
# -----------------------
with tab2:
    st.header("Sales Forecast")

    if st.button("Generate Forecast", type="primary"):
        with st.spinner("Generating forecast..."):
            try:
                # Generate forecast
                forecast_df, model = forecast_sales(df, periods=forecast_periods, store_id=selected_store)

                # Get historical data for plotting (sorted)
                monthly_data = prepare_prophet_data(df, store_id=selected_store, period='M')
                monthly_data = monthly_data.sort_values("ds")

                # Separate historical and future
                historical = forecast_df[forecast_df['ds'] <= monthly_data['ds'].max()]
                future = forecast_df[forecast_df['ds'] > monthly_data['ds'].max()]

                # Plot
                fig = go.Figure()

                # Historical actual
                fig.add_trace(go.Scatter(
                    x=monthly_data['ds'],
                    y=monthly_data['y'],
                    mode='lines+markers',
                    name='Historical Sales',
                    line=dict(color='#1f77b4', width=2)
                ))

                # Forecast
                fig.add_trace(go.Scatter(
                    x=future['ds'],
                    y=future['yhat'],
                    mode='lines+markers',
                    name='Forecast',
                    line=dict(color='#ff7f0e', width=2, dash='dash')
                ))

                # Confidence interval (as filled area)
                fig.add_trace(go.Scatter(
                    x=future['ds'],
                    y=future['yhat_upper'],
                    mode='lines',
                    name='Upper Bound',
                    line=dict(width=0),
                    showlegend=False
                ))

                fig.add_trace(go.Scatter(
                    x=future['ds'],
                    y=future['yhat_lower'],
                    mode='lines',
                    name='Confidence Interval',
                    fill='tonexty',
                    fillcolor='rgba(255, 127, 14, 0.2)',
                    line=dict(width=0),
                    showlegend=False
                ))

                fig.update_layout(
                    title=f"Sales Forecast - Store {selected_store}",
                    xaxis_title="Date",
                    yaxis_title="Sales ($)",
                    template='plotly_white',
                    height=500
                )

                # Display the figure in Streamlit (do NOT export this figure directly)
                st.plotly_chart(fig, use_container_width=True)

                # Forecast summary
                st.subheader("Forecast Summary")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Avg Forecast", f"${future['yhat'].mean():,.2f}")
                with col2:
                    st.metric("Max Forecast", f"${future['yhat'].max():,.2f}")
                with col3:
                    st.metric("Min Forecast", f"${future['yhat'].min():,.2f}")

                # AI Explanation for forecast
                if use_ai:
                    st.subheader("🤖 AI Forecast Explanation")
                    try:
                        explainer = AIExplainer()
                        trend_info = detect_trends(monthly_data)
                        forecast_summary = {
                            'periods': forecast_periods,
                            'mean_forecast': future['yhat'].mean(),
                            'min_forecast': future['yhat'].min(),
                            'max_forecast': future['yhat'].max(),
                            'trend_direction': trend_info['trend_direction']
                        }
                        explanation = explainer.explain_forecast(forecast_summary)
                        st.info(explanation)
                    except ValueError as e:
                        error_msg = str(e)
                        if 'api key' in error_msg.lower() or 'not found' in error_msg.lower():
                            st.info("""
                            **Groq API Key Not Found**

                            To use AI explanations, you need a Groq API key:
                            1. Get a free key from: https://console.groq.com
                            2. Create a `.env` file with: `GROQ_API_KEY=your_key_here`
                            3. Restart the app
                            """)
                        trend_info = detect_trends(monthly_data)
                        explanation = get_explanation_without_api(trend_info)
                        st.info("**Simple Explanation:** " + explanation)
                    except ImportError:
                        st.warning("""
                        **Groq Package Issue**

                        Please update Groq: `pip install groq --upgrade`
                        Then restart the app.
                        """)
                        trend_info = detect_trends(monthly_data)
                        explanation = get_explanation_without_api(trend_info)
                        st.info("**Simple Explanation:** " + explanation)
                    except Exception as e:
                        st.warning(f"AI explanation unavailable: {str(e)}")
                        trend_info = detect_trends(monthly_data)
                        explanation = get_explanation_without_api(trend_info)
                        st.info("**Simple Explanation:** " + explanation)

                # Forecast table
                st.subheader("Forecast Details")
                display_forecast = future[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
                display_forecast.columns = ['Date', 'Forecast', 'Lower Bound', 'Upper Bound']
                display_forecast['Forecast'] = display_forecast['Forecast'].apply(lambda x: f"${x:,.2f}")
                display_forecast['Lower Bound'] = display_forecast['Lower Bound'].apply(lambda x: f"${x:,.2f}")
                display_forecast['Upper Bound'] = display_forecast['Upper Bound'].apply(lambda x: f"${x:,.2f}")
                st.dataframe(display_forecast, use_container_width=True)

                # Save chart image for PDF — create a SAFE clone of fig before exporting
                chart_image_path = "forecast_chart.png"
                export_fig = go.Figure(data=fig.data, layout=fig.layout)  # safe clone
                export_fig.update_layout(template="plotly_white")
                # Ensure folder is writable — optional
                try:
                    export_fig.write_image(chart_image_path)
                except Exception as e:
                   pass

                # Generate PDF report
                pdf_path = create_sales_report(
                    sales_overview={
                        'Total Sales': f"${monthly_data['y'].sum():,.2f}",
                        'Average Sales': f"${monthly_data['y'].mean():,.2f}",
                        'Max Sales': f"${monthly_data['y'].max():,.2f}",
                        'Min Sales': f"${monthly_data['y'].min():,.2f}"
                    },
                    trend_info=trend_info,
                    ai_explanation=explanation if use_ai else "AI explanations disabled",
                    forecast_chart_path=chart_image_path,
                    what_if_result=None
                )

                # Provide download button
                try:
                    with open(pdf_path, "rb") as f:
                        pdf_bytes = f.read()
                    st.download_button(
                        label="📄 Download Forecast Report as PDF",
                        data=pdf_bytes,
                        file_name=f"sales_forecast_store_{selected_store}.pdf",
                        mime="application/pdf"
                    )
                except Exception as e:
                    st.warning(f"Could not create download button: {e}")

            except Exception as e:
                error_msg = str(e)
                st.error(f"Error generating forecast: {error_msg}")

                # Helpful hints for common issues
                if 'stan_backend' in error_msg.lower() or 'attribute' in error_msg.lower():
                    st.warning("""
                    **Prophet Installation Issue Detected**

                    This error usually means Prophet isn't properly installed. Try:

                    1. **Reinstall Prophet:**
                       ```bash
                       pip uninstall prophet
                       pip install prophet
                       ```

                    2. **Or use Conda (recommended):**
                       ```bash
                       conda install -c conda-forge prophet
                       ```

                    3. **Restart your Streamlit app** after reinstalling
                    """)
                elif 'not enough data' in error_msg.lower():
                    st.info("Please ensure you have at least 2 months of data for the selected store.")
                else:
                    st.info("Check the error message above and ensure all dependencies are installed correctly.")

# -----------------------
# Tab 3: What-If
# -----------------------
with tab3:
    st.header("What-If Scenario Analysis")
    st.write("Ask questions about potential scenarios and their impact on sales.")

    # Scenario input
    scenario = st.text_area(
        "Enter your scenario question:",
        placeholder="e.g., What if marketing spend doubles? What if we have a major promotion in Q4?",
        height=100
    )

    if st.button("Analyze Scenario", type="primary") and scenario:
        with st.spinner("Analyzing scenario..."):
            try:
                # Get current data summary
                monthly_data = prepare_prophet_data(df, store_id=selected_store, period='M')
                trend_info = detect_trends(monthly_data)

                # Generate baseline forecast
                forecast_df, _ = forecast_sales(df, periods=forecast_periods, store_id=selected_store)
                future = forecast_df[forecast_df['ds'] > monthly_data['ds'].max()]

                forecast_baseline = {
                    'mean_forecast': future['yhat'].mean(),
                    'trend_direction': trend_info['trend_direction']
                }

                # AI Analysis
                if use_ai:
                    try:
                        explainer = AIExplainer()
                        analysis = explainer.analyze_what_if(scenario, trend_info, forecast_baseline)
                        st.success("Scenario Analysis:")
                        st.info(analysis)
                    except ValueError as e:
                        error_msg = str(e)
                        if 'api key' in error_msg.lower() or 'not found' in error_msg.lower():
                            st.info("""
                            **Groq API Key Not Found**

                            To use AI scenario analysis, you need a Groq API key.
                            Get a free key from: https://console.groq.com
                            """)
                        st.info("""
                        **Scenario Analysis:**

                        Based on the current sales trends, this scenario would likely impact:
                        - Sales volume and revenue
                        - Seasonal patterns
                        - Overall business performance

                        Consider factors such as market conditions, customer behavior, and operational capacity.
                        """)
                    except ImportError as e:
                        st.warning("""
                        **Groq Package Issue**

                        Please update Groq: `pip install groq --upgrade`
                        Then restart the app.
                        """)
                        st.info("""
                        **Scenario Analysis:**

                        Based on the current sales trends, this scenario would likely impact:
                        - Sales volume and revenue
                        - Seasonal patterns
                        - Overall business performance

                        Consider factors such as market conditions, customer behavior, and operational capacity.
                        """)
                    except Exception as e:
                        st.warning(f"AI analysis unavailable: {str(e)}")
                        st.info("""
                        **Scenario Analysis:**

                        Based on the current sales trends, this scenario would likely impact:
                        - Sales volume and revenue
                        - Seasonal patterns
                        - Overall business performance

                        Consider factors such as market conditions, customer behavior, and operational capacity.
                        """)
                else:
                    st.info("Enable AI Explanations in the sidebar to get detailed scenario analysis.")

            except Exception as e:
                st.error(f"Error analyzing scenario: {str(e)}")

    # Example scenarios
    st.subheader("Example Scenarios")
    st.write("""
    - What if we increase marketing spend by 50%?
    - What if we launch a new product line?
    - What if we have a major holiday promotion?
    - What if we expand to new markets?
    - What if we reduce prices by 10%?
    """)
