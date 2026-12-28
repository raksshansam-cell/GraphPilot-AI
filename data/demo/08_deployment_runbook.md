# Deployment Procedures and Runbook

Production releases at AetherWorks Systems use **GitHub Actions** for CI builds and **ArgoCD** for GitOps canary rollouts on **Amazon EKS**.

- **Telemetry Gateway** and **Auth Service** require automated canary verification before full traffic shift.
- All infrastructure changes must pass **Terraform** plan review and comply with the **Zero-Trust Access Policy**.
- Rollbacks are triggered automatically if **Datadog** error-rate monitors exceed 0.5% for 3 consecutive minutes.
