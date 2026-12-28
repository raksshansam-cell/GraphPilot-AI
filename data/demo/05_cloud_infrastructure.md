# Cloud Infrastructure Architecture

All production workloads at AetherWorks Systems run on **Amazon EKS** in the **AWS US-East-1** region, provisioned via **Terraform**.

## Production Services
- **Telemetry Gateway**: Managed by Platform Engineering, uses **Apache Kafka** and **Rust** to ingest high-volume metrics.
- **Auth Service**: Managed by Cloud Security, depends on **VaultGuard** and **Okta** to issue short-lived workload tokens.
- **Anomaly Engine**: Managed by Data Intelligence, depends on **PulseStream** and **PostgreSQL** for time-series baselines.
