# What is Unity Catalog?

Source: https://docs.databricks.com/en/data-governance/unity-catalog/index.html — retrieved 10 December 2026.
Content (c) Databricks, Inc. Reproduced for demonstration in this portfolio project.

Unity Catalog is the unified governance layer for data and AI built into Databricks. When enabled for a workspace, Unity Catalog operates beneath every data and AI interaction in your workspaces automatically: enforcing access control when you query a table or call a model, tracking lineage as data and AI assets are used, logging activity for auditing, and more. You work with the objects Unity Catalog governs through Catalog Explorer, SQL, the Databricks CLI, and REST APIs.

Unity Catalog is automatically enabled for all Databricks workspaces created after November 8, 2023. Unity Catalog is also available as an open-source implementation.

## The Unity Catalog object model

Every asset you govern in Unity Catalog is modeled as a securable object, an object on which you can grant permissions to users, service principals, or groups. Data and AI assets such as tables, views, volumes, functions, models, and services (model services and MCP services) follow a three-level namespace (catalog.schema.object). Tables and volumes can be managed, where Unity Catalog handles both governance and the underlying file storage lifecycle, or external, where Unity Catalog handles governance only. Other objects, such as storage credentials, external locations, connections, and shares, sit directly under the metastore.

## Unity Catalog capabilities

Unity Catalog provides built-in tools for governing every dimension of your data and AI environment:

- Access control: manage who can access what using privileges, attribute-based policies, row and column filters, and workspace bindings.
- Discovery: interact with securable objects using Catalog Explorer, the Databricks UI for discovering and managing data and AI assets registered in Unity Catalog.
- Lineage: automatically track how data and AI assets flow and connect, from source data through to models, services, and dashboards.
- Auditing: maintain a complete record of all data access and system activity using the audit log system table.
- Data classification: automatically classify and tag sensitive data in your catalog.
- Data quality monitoring: proactively track data health with built-in profiling and alerts that catch anomalies before they reach downstream consumers.
- Data sharing: securely share live data and AI assets across organizations and clouds using the open OpenSharing protocol.
- AI governance: govern AI assets and AI traffic using Unity Catalog and AI Gateway.

## Get started

The following resources help you get started with Unity Catalog. If your workspace was created after November 8, 2023, it is automatically enabled with Unity Catalog. Check if Unity Catalog is already enabled and set up properly for your workspace, configure your first catalog, schema, and data access controls, and set up governance for your AI assets, AI traffic, and AI service behavior.
