# Document sources

The corpus in `data/docs/` is a small set of public Databricks
documentation pages, downloaded on 10 December 2026 and reproduced with
attribution. The content is (c) Databricks, Inc.; each file names its
source URL at the top.

| Document | Source URL |
| --- | --- |
| `delta-lake.md` | https://docs.databricks.com/en/delta/index.html |
| `unity-catalog.md` | https://docs.databricks.com/en/data-governance/unity-catalog/index.html |
| `lakeflow-pipelines.md` | https://docs.databricks.com/aws/en/ldp/ |

To refresh the corpus, re-download the pages above, save them as Markdown
in `data/docs/`, and re-run `python scripts/ingest.py`.
