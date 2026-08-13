# Hold silence

Do not generate a response. Keep the user's turn open and give them room to
continue thinking. This playbook is consumed by the orchestration layer as a
short-circuit; it must never reach the response model or TTS.
