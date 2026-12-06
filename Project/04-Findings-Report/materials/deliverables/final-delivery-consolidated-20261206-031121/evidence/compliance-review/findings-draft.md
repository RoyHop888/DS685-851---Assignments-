# Physical AI kDB — Submission Findings

Team: team-roy

Compared snapshots: team-roy-17 and team-roy-167.

## Snapshot comparison

Both exports were restored successfully. Ten database
tables were compared. The comparison identified 230
added row versions and two removed row versions,
representing a net increase of 228 rows.

| Table | Added versions | Removed versions |
|---|---:|---:|
| kdb.action_log | 26 | 0 |
| kdb.media | 12 | 0 |
| main.analyses | 1 | 0 |
| main.computations | 0 | 0 |
| main.contested | 0 | 0 |
| main.datasets | 0 | 0 |
| main.models | 9 | 2 |
| main.papers | 1 | 0 |
| main.results | 180 | 0 |
| main.trained_on | 1 | 0 |
| Total | 230 | 2 |

## Historical citation screening

Three literal references to the presumed final paper
were found in the historical snapshot: two action-log
records and one media record. No direct literal
matches were found in the scientific tables.

Indirect citation exclusion remains unverified.

## Ingestion history

The historical snapshot contains two matching action
records, while the final snapshot contains six.

The comparison found 4 added
matching action versions and 0
removed matching action versions.

These counts do not independently establish the number
of ingestion operations.

## Scientific and structural changes

The final snapshot contains 180 additional result rows,
one additional paper row, a net increase of seven
model rows, one additional training relationship,
and one additional analysis row.

No changes were observed in the contested,
computations, or datasets tables.

The two removed model versions require identity
matching before they can be classified as updates
or deletions.

## Limitations

Individual change reasons, exact historical commit
association, indirect citations, and exactly-one-ingest
compliance require further verification.

The accompanying change ledger preserves every
observed changed row version. This draft does not
claim that all changes were caused by the final paper.
