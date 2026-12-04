# Data Pipelines

A data pipeline moves data from sources to a destination where it can be analyzed or used by machine learning models. A typical pipeline has four stages: ingestion, validation, transformation, and loading. Ingestion pulls raw data from APIs, databases, or files. Validation checks schema, types, and ranges before bad records reach downstream systems.

Transformation cleans and reshapes the data, for example by deduplicating rows, normalizing dates, or joining tables. Loading writes the result to a warehouse, lake, or feature store. Orchestration tools such as Apache Airflow schedule these stages, retry failed tasks, and show which step broke.

Pipeline jobs should be idempotent, meaning that running the same job twice produces the same result as running it once. This matters after failures. If a job is retried and it appends duplicate rows, downstream reports become wrong. Partitioning data by date and overwriting one partition at a time is a common way to achieve this.

Monitoring closes the loop. Track row counts, freshness, and failed checks, and alert the owner when a metric drifts outside its normal range.
