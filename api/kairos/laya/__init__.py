"""Laya move-selection candidate (plan 001): offline only, never on the speech path.

Import submodules directly (e.g. ``kairos.laya.policy``). Nothing here is
imported by the decision orchestrator, the agent, or the digest; ``laya`` and
``torch`` come from the optional ``laya`` dependency group and are imported
lazily, so the deployed services never need them.
"""
