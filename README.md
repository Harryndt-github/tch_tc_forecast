# TCH 30-Day Store Forecasting

Project này xây dựng pipeline forecast 30 ngày tiếp theo cho chuỗi coffee theo cấp:

`store_id x ngày x giờ x channel`

Channel được mapping:

- `In-Store` -> `in_store`
- `App + Web` -> `delivery`

Các target chính:

- `qty_sum`
- `gross_sales_sum`
- `order_count`

## Kiến trúc

```text
Lakehouse SQL
  -> daily/hourly aggregation
  -> feature engineering
  -> backtest
  -> train global models
  -> residual correction
  -> forecast 30 days
  -> output parquet/csv/table
```

## Cấu trúc

```text
configs/config.yaml              Cấu hình nguồn dữ liệu, target, model
src/tch_forecast/data.py          Đọc dữ liệu từ Spark SQL hoặc file local
src/tch_forecast/features.py      Aggregate và tạo feature time-series
src/tch_forecast/modeling.py      Train/predict model
src/tch_forecast/backtest.py      Backtest và error tracking
src/tch_forecast/pipeline.py      Train + forecast end-to-end
src/tch_forecast/cli.py           CLI
sql/source_aggregate.sql          SQL aggregate từ Lakehouse
```

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

## Chạy với file local để test

File input cần có các cột:

```text
order_time, order_source, store_id, store_name, district, store_city,
app_user_id, customer_membership, qty, gross_sales, state
```

Nếu có cột `bill_id` hoặc `order_id`, pipeline sẽ dùng để tính `order_count`.
Nếu không có, pipeline sẽ fallback theo số dòng transaction detail và ghi cảnh báo.

```bash
tch-forecast train-forecast --input data/sample.csv --output outputs --horizon-days 30
```

## Chạy trực tiếp với StarRocks

StarRocks dùng MySQL-compatible protocol. Không lưu user/password trong repo; đặt qua biến môi trường:

```powershell
$env:STARROCKS_USER="your_user"
$env:STARROCKS_PASSWORD="your_password"
$env:PYTHONPATH="src"
python -B -m tch_forecast.cli train-forecast --use-starrocks --output outputs --horizon-days 30
```

Hoặc truyền trực tiếp qua CLI:

```powershell
$env:PYTHONPATH="src"
python -B -m tch_forecast.cli train-forecast --use-starrocks --starrocks-user your_user --starrocks-password your_password --output outputs --horizon-days 30
```

## Luồng tự động hằng ngày

Lệnh daily update sẽ:

1. Đọc forecast hiện tại trong `outputs/cluster_ml_forecast_30d.csv` hoặc `outputs/forecast_30d.csv`.
2. Lấy actual mới nhất từ StarRocks.
3. Ghi file đối chiếu forecast vs actual.
4. Ghi accuracy theo nhiều tầng: daily total, daily channel, store daily channel, store hour channel.
5. Chạy lại `cluster_ml` để forecast 30 ngày tiếp theo.
6. Đọc lỗi theo `store_city x channel`, sinh strategy self-improvement, áp hệ số correction vào forecast mới.
7. Lọc các dòng forecast thấp/không có ý nghĩa vận hành.

Chạy thủ công:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_daily_update.ps1
```

Hoặc chạy trực tiếp:

```powershell
$env:PYTHONPATH="src"
python -B -m tch_forecast.cli daily-update --use-starrocks --output outputs --horizon-days 30 --model-type cluster_ml
```

Output đối chiếu model:

```text
outputs/actual_vs_forecast_hourly.csv
outputs/actual_vs_forecast_accuracy_by_level.csv
outputs/model_self_improvement_strategy.json
outputs/model_self_improvement_log.csv
outputs/model_self_improvement_cluster_metrics.csv
```

Kết nối mặc định nằm trong `configs/config.yaml`:

```yaml
starrocks:
  host: 192.168.221.200
  port: 31234
```

## Chạy trong Databricks/Spark

Trong notebook Databricks:

```python
from tch_forecast.pipeline import run_train_forecast

result = run_train_forecast(
    input_path=None,
    output_dir="/dbfs/tmp/tch_forecast_outputs",
    horizon_days=30,
    use_spark=True,
)
```

Hoặc dùng notebook sẵn có:

```text
notebooks/databricks_run_forecast.py
```

Notebook này sẽ ghi output forecast vào:

```text
lakehouse_tch.ai_forecast.store_hourly_forecast_30d
```

Pipeline sẽ đọc:

```sql
SELECT *
FROM lakehouse_tch.main_tch.ds_fact_master_bill_detail_txn
WHERE state = 'paid'
```

## Output

```text
outputs/forecast_30d.csv
outputs/backtest_metrics.csv
outputs/forecast_error_tracking.csv
outputs/model/
```

Nếu môi trường có `pyarrow`, pipeline cũng xuất thêm `.parquet`. Nếu chưa có, CSV vẫn được sinh bình thường.

Forecast schema chính:

```text
forecast_date
forecast_hour
store_id
store_name
district
store_city
channel
forecast_qty_sum
forecast_gross_sales_sum
forecast_order_count
model_version
created_at
```

## Mục tiêu sai số

Pipeline đo:

- `WAPE`
- `MAPE`
- `MAE`
- `RMSE`
- `bias`

Mục tiêu `±5%` nên ưu tiên đo bằng `WAPE`, đặc biệt ở cấp store-hour-channel vì actual nhỏ làm MAPE rất nhiễu.
