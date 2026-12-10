#!/usr/bin/env bash
# Download the Delta Lake jars into jars/ so Spark can run without
# resolving them from Maven Central at startup (useful on machines
# where Maven is unreachable). The pipeline uses these jars when they
# are present and otherwise lets delta-spark resolve them from Maven.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p jars
BASE="https://repo1.maven.org/maven2/io/delta"
curl -sL --retry 5 --retry-all-errors --retry-delay 5 \
  -o jars/delta-spark_2.12-3.2.1.jar \
  "$BASE/delta-spark_2.12/3.2.1/delta-spark_2.12-3.2.1.jar"
curl -sL --retry 5 --retry-all-errors --retry-delay 5 \
  -o jars/delta-storage-3.2.1.jar \
  "$BASE/delta-storage/3.2.1/delta-storage-3.2.1.jar"
ls -la jars/
