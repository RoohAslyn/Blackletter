# Exhibit A — ACME Cloud Service Level Agreement {#title}

**Document type.** SLA Exhibit  
**Attached to.** MSA-ACME-CONTOSO-2023-001  
**Version.** 2023.1  
**Parties.** ACME Cloud, Inc. ("Provider") and the Customer named in the Agreement

This Exhibit A ("SLA") describes availability commitments for the production ACME Cloud environment. It does not apply to beta features, sandbox, or professional services.

## 1. Uptime Commitment {#uptime}

Provider shall use commercially reasonable efforts to make the production Services available with a Monthly Uptime Percentage of at least ninety-nine and nine-tenths percent (99.9%).

Monthly Uptime Percentage = (total minutes in month − Downtime minutes) / total minutes in month, excluding Scheduled Maintenance and Exclusions.

## 2. Scheduled Maintenance {#maintenance}

Provider may conduct Scheduled Maintenance for up to four (4) hours per calendar month, provided Provider gives at least forty-eight (48) hours' email notice and schedules maintenance between 01:00 and 05:00 U.S. Eastern Time on Saturday or Sunday. Scheduled Maintenance does not count as Downtime.

Emergency maintenance to address an active Security Incident or critical vulnerability may occur without prior notice and does not count as Downtime if Provider provides notice within six (6) hours after commencement.

## 3. Exclusions from Downtime {#exclusions}

Downtime does not include unavailability caused by: (a) Customer's equipment, network, or credentials; (b) a Force Majeure event; (c) suspension for non-payment or material breach; (d) Customer's use in violation of the Acceptable Use Policy; (e) third-party services not controlled by Provider (including Customer's IdP); or (f) features identified as preview or beta.

## 4. Service Credits {#credits}

If Monthly Uptime Percentage is:

- less than 99.9% but at least 99.0%: credit equal to ten percent (10%) of the monthly subscription Fees;
- less than 99.0% but at least 95.0%: credit equal to twenty percent (20%) of the monthly subscription Fees;
- less than 95.0%: credit equal to thirty percent (30%) of the monthly subscription Fees.

Customer must request a credit within thirty (30) days after the affected month, with reasonable logs. Credits are applied to future invoices, are not refundable for cash, and cannot exceed the subscription Fees for that month. Credits are Customer's sole and exclusive remedy for failure to meet this SLA, except as an Amendment may provide additional termination rights.

## 5. Support Response {#support}

Production Severity 1 (Services down or unusable for all users): initial response within one (1) hour, 24x7.  
Severity 2 (material feature impaired): initial response within four (4) business hours.  
Severity 3 (minor issue or question): initial response within one (1) business day.

Support hours for Severity 2–3 are 09:00–18:00 U.S. Eastern Time, Monday through Friday, excluding U.S. federal holidays.

## 6. Measurement {#measurement}

Uptime is measured at Provider's production load balancers. Customer-side monitoring is informational and does not control credit calculations unless Provider's monitoring is unavailable, in which case the parties shall negotiate in good faith using Customer's reasonably detailed logs.
