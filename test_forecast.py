from data_processor import load_data
from prophet_forecaster import forecast_sales

if __name__ == '__main__':
    try:
        df = load_data('store_sales.csv')
        forecast_df, model = forecast_sales(df, periods=3, store_id=1)
        print(forecast_df[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail())
    except Exception as e:
        import traceback
        traceback.print_exc()
        print('\nERROR:', e)
