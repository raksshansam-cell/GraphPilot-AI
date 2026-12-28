# Incident Report — INC-2026-041

**Date**: 2026-10-14  
**Severity**: High  
**Affected Service**: Telemetry Gateway

## Summary
During a peak traffic surge on October 14, 2026, **Telemetry Gateway** experienced elevated ingestion latency due to **Apache Kafka** consumer partition lag in **AWS US-East-1**. **Datadog** monitors alerted **Carlos Vega** and **Maya Lin** within 4 minutes.

## Remediation
Platform Engineering scaled **Amazon EKS** consumer pods and applied a **Project Helios** backpressure patch. **Auth Service** and **VaultGuard** remained unaffected.
