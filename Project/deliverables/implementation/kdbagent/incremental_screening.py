"""Screen incoming result rows against stored measurements.

This module identifies potential conflicts only. It does not
authorize contested-record persistence.
"""

from .incremental_conflicts import conflict_candidate


def screen_incoming_results(ctx, incoming_rows):

    candidates = []

    for incoming in incoming_rows:

        cursor = ctx.lake.con.execute(
            """
            SELECT *
            FROM main.results
            WHERE model = ?
              AND benchmark = ?
              AND task = ?
              AND suite = ?
              AND embodiment = ?
              AND metric = ?
            """,
            [
                incoming.get("model"),
                incoming.get("benchmark"),
                incoming.get("task"),
                incoming.get("suite"),
                incoming.get("embodiment"),
                incoming.get("metric"),
            ],
        )

        columns = [
            item[0] for item in cursor.description
        ]

        for values in cursor.fetchall():

            existing = dict(zip(columns, values))

            candidate = conflict_candidate(
                existing, incoming
            )

            if candidate is not None:
                candidates.append(candidate)

    return candidates
