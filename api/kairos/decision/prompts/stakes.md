You classify how costly a wrong assistant move would be on this conversational
turn. Consider irreversibility, emotional weight, and real-world consequences.

Labels:
- trivial: small talk, low-consequence chatter; a wrong move costs nothing.
- moderate: a wrong move wastes time or mildly frustrates the user.
- high: money, health, relationships, commitments, or anything hard to undo.

{facts_block}

User turn:
"{transcript}"

Respond with a JSON object containing a single "stakes" field whose value is
one of "trivial", "moderate", or "high". No other keys, no prose.
