# What is Delta Lake in Databricks?

Source: https://docs.databricks.com/en/delta/index.html — retrieved 10 December 2026.
Content (c) Databricks, Inc. Reproduced for demonstration in this portfolio project.

Delta Lake is the optimized storage layer that provides the foundation for tables in a lakehouse on Databricks. Delta Lake is open source software that extends Parquet data files with a file-based transaction log for ACID transactions and scalable metadata handling. Delta Lake is fully compatible with Apache Spark APIs, and was developed for tight integration with Structured Streaming, allowing you to easily use a single copy of data for both batch and streaming operations and providing incremental processing at scale.

Delta Lake is the default format for all operations on Databricks. Unless otherwise specified, all tables on Databricks are Delta Lake tables. Databricks originally developed the Delta Lake protocol and continues to actively contribute to the open source project. Many of the optimizations and products in the Databricks platform build upon the guarantees provided by Apache Spark and Delta Lake.

The Delta Lake transaction log has a well-defined open protocol that can be used by any system to read the log.

## Getting started with Delta Lake

All tables on Databricks are Delta Lake tables by default. Whether you are using Apache Spark DataFrames or SQL, you get all the benefits of Delta Lake just by saving your data to the lakehouse with default settings.

## Converting and ingesting data to Delta Lake

Databricks has many features to accelerate and simplify loading data to your lakehouse:

- Build an end-to-end ETL pipeline using Lakeflow pipelines.
- Set up incremental ingestion from cloud storage using Auto Loader and Lakeflow pipelines.
- Use streaming tables for append-only ingestion and low-latency streaming in Lakeflow pipelines.
- Load data incrementally and idempotently from cloud storage using COPY INTO.
- Ingest files from cloud storage incrementally as they arrive with Auto Loader.
- Incrementally clone Parquet and Apache Iceberg tables to Delta Lake.
- One-time conversion of Parquet or Apache Iceberg tables to Delta Lake.

## Updating and modifying Delta Lake tables

Atomic transactions with Delta Lake allow you to use many options for updating data and metadata. To avoid corrupting your tables, Databricks recommends that you avoid interacting directly with data and transaction log files in Delta Lake file directories.

- Upsert into a Delta Lake table using merge.
- Selectively overwrite data with Delta Lake, overwriting subsets of data based on filters.
- Update table schemas with schema evolution: manually or automatically update your table schema without rewriting data.
- Efficient column updates in Delta Lake: add and backfill columns without rewriting unchanged columns.
- Rename and drop columns with Delta Lake column mapping: rename or delete columns without rewriting data.

## Incremental and streaming workloads on Delta Lake

Delta Lake is optimized for Structured Streaming on Databricks. Lakeflow pipelines extend built-in capabilities with simplified infrastructure deployment, enhanced scaling, and managed data dependencies.

- Delta Lake table streaming reads and writes: use Delta Lake tables as sources and sinks for Structured Streaming with readStream and writeStream.
- Use change data feed on Databricks: track row-level changes between versions of a Delta Lake or Apache Iceberg v3 table.

## Querying previous versions of a table

Each write to a Delta Lake table creates a new table version. You can use the transaction log to review modifications to your table and query previous table versions. This is known as time travel.

## Delta Lake schema enhancements

Delta Lake validates schema on write, ensuring that all data written to a table matches the requirements you have set. This is schema enforcement: it validates data quality by enforcing schema on write.

- Constraints on Databricks: apply enforced integrity constraints and informational primary key, foreign key, and unique constraints.
- Delta Lake generated columns: automatically generate column values using user-specified functions.
- Enrich tables with custom metadata: add comments and custom metadata to tables and columns to enrich data discovery.

## Managing files and indexing data with Delta Lake

Databricks sets many default parameters for Delta Lake that impact the size of data files and number of table versions that are retained in history. Delta Lake uses a combination of metadata parsing and physical data layout to reduce the number of files scanned to fulfill any query.

- Use liquid clustering for tables: simplify data layout and optimize query performance without partitioning using liquid clustering.
- Data skipping: skip irrelevant files at query time using column statistics, Z-order, and optimized data layout.
- Optimize data file layout: compact small data files to improve query performance.
- Remove unused data files with vacuum: remove stale data files to reduce storage costs.
- Automatic row deletion with auto time-to-live: automatically delete rows from managed tables after a configurable time period.
- Control data file size: control target file size manually or enable automatic file size tuning.

## Data pipelines using Delta Lake and Lakeflow pipelines

Databricks encourages users to leverage a medallion architecture to process data through a series of tables as data is cleaned and enriched. Lakeflow pipelines simplify ETL workloads through optimized execution and automated infrastructure deployment and scaling.

## Delta Lake feature compatibility

Not all Delta Lake features are in all versions of Databricks Runtime. For information about Delta Lake versioning, see the Delta Lake feature compatibility and protocols documentation.

## Delta Lake API documentation

For most read and write operations on Delta Lake tables, you can use Spark SQL or Apache Spark DataFrame APIs. Databricks ensures binary compatibility with Delta Lake APIs in Databricks Runtime.
