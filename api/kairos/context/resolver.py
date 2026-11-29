"""Work out which project a question is about (plan 003, section 4.5, G3).

Dean rarely names the project. He names a person, a day, or "that thing". This
is a ranking over the few projects he has, from cheap evidence, with no model
call, so it can run before the readers and let a lookup start alongside them.
What matters most is the margin between the top two: it decides whether to act
on one project, read two, or cover everything.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher

from kairos.context.registry import Project, ProjectRegistry
from kairos.context.settings import ContextSettings
from kairos.context.text import words
from kairos.context.timewindow import TimeWindow, parse_window

logger = logging.getLogger(__name__)

# Speech-to-text slips on long names; short words must match exactly or
# "main" would match "mail".
_FUZZY_MIN_CHARS = 5
_FUZZY_RATIO = 0.84


@dataclass(frozen=True)
class Candidate:
    """One project that a question may be about, and why."""

    project: Project
    score: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Resolution:
    """The read of which project a question is about.

    Attributes:
        candidates: Projects above the minimum score, best first.
        window: The time span the question named, if any.
        ask_margin: The lead the top candidate needs to be acted on alone.
    """

    candidates: tuple[Candidate, ...]
    window: TimeWindow | None
    ask_margin: float

    @property
    def margin(self) -> float:
        """The top candidate's lead over the next; zero when there is none."""
        if not self.candidates:
            return 0.0
        runner_up = self.candidates[1].score if len(self.candidates) > 1 else 0.0
        return self.candidates[0].score - runner_up

    @property
    def sure(self) -> bool:
        """Whether one project leads by enough to be acted on alone."""
        return bool(self.candidates) and self.margin >= self.ask_margin

    @property
    def projects(self) -> list[Project]:
        """The projects a lookup should cover: one, the close two, or none for all."""
        if self.sure:
            return [self.candidates[0].project]
        return [candidate.project for candidate in self.candidates[:2]]

    def describe(self) -> str:
        """Say the read in a sentence, for the prompt and for a lookup's result.

        Returns:
            Which project the question is most likely about and why, or that
            none stands out.

        Raises:
            IndexError: Never; the empty case is handled first.
        """
        if not self.candidates:
            spans = " It names a time, so it spans every project." if self.window else ""
            return f"No project stands out for this question.{spans}"
        top = self.candidates[0]
        if self.sure:
            return f"This is most likely about {top.project.name} ({'; '.join(top.reasons)})."
        if len(self.candidates) == 1:
            return (
                f"This may be about {top.project.name} ({'; '.join(top.reasons)}), "
                "but the evidence is thin."
            )
        other = self.candidates[1]
        return (
            f"Unsure which project this is about: {top.project.name} "
            f"({'; '.join(top.reasons)}) or {other.project.name} ({'; '.join(other.reasons)})."
        )


def _same(said: str, wanted: str) -> bool:
    """Decide whether a spoken word is the wanted one, allowing a small slip.

    Args:
        said: A word from the transcript.
        wanted: A word from a name, alias, or keyword.

    Returns:
        ``True`` on an exact match, or a near match for long words.

    Raises:
        TypeError: If either argument is not a string.
    """
    if said == wanted:
        return True
    if min(len(said), len(wanted)) < _FUZZY_MIN_CHARS:
        return False
    return SequenceMatcher(a=said, b=wanted).ratio() >= _FUZZY_RATIO


def mentions(said: list[str], phrase: str) -> bool:
    """Decide whether a phrase occurs, as a run of words, in what was said.

    Args:
        said: The transcript's words.
        phrase: A name, alias, person, or keyword of one or more words.

    Returns:
        ``True`` if the phrase's words occur together and in order.

    Raises:
        TypeError: If ``phrase`` is not a string.
    """
    wanted = words(phrase)
    if not wanted:
        return False
    return any(
        all(_same(said[start + offset], word) for offset, word in enumerate(wanted))
        for start in range(len(said) - len(wanted) + 1)
    )


class ProjectResolver:
    """Scores every known project against one question."""

    def __init__(self, registry: ProjectRegistry, settings: ContextSettings) -> None:
        """Create the resolver.

        Args:
            registry: The known projects, their names, people, and keywords.
            settings: Supplies the evidence weights and the thresholds.

        Raises:
            TypeError: If an argument is not of the declared type.
        """
        self._registry = registry
        self._settings = settings

    def _score(
        self, project: Project, said: list[str], carry: str | None, activity: Mapping[str, float]
    ) -> tuple[float, list[str], bool]:
        """Score one project against what was said.

        Args:
            project: The project to score.
            said: The transcript's words.
            carry: The project the conversation was already about, if any.
            activity: Project name -> how busy its terminals are, 0 to 1.

        Returns:
            The score, the reasons behind it, and whether any reason came from
            the words themselves (as opposed to carry-over or activity).

        Raises:
            TypeError: If a registry entry holds non-strings.
        """
        weights = self._settings
        score, reasons, direct = 0.0, [], False
        if any(mentions(said, name) for name in (project.name, *project.aliases)):
            score += weights.resolver_weight_named
            reasons.append("named")
            direct = True
        person = next((who for who in project.people if mentions(said, who)), None)
        if person is not None:
            score += weights.resolver_weight_person
            reasons.append(f"{person} was named")
            direct = True
        keyword = next((word for word in project.keywords if mentions(said, word)), None)
        if keyword is not None:
            score += weights.resolver_weight_keyword
            reasons.append(f'"{keyword}" was said')
            direct = True
        if carry == project.name:
            score += weights.resolver_weight_carry
            reasons.append("the conversation was already about it")
        busy = activity.get(project.name, 0.0)
        if busy > 0.0:
            score += weights.resolver_weight_active * busy
            reasons.append("its terminals were active recently")
        return score, reasons, direct

    def resolve(
        self,
        transcript: str,
        *,
        now: datetime,
        carry: str | None = None,
        activity: Mapping[str, float] | None = None,
    ) -> Resolution:
        """Rank the projects a question may be about.

        A question that names a time and nothing else ("what did I do
        yesterday") is about no single project, so it gets no candidates and
        its lookups cover every project.

        Args:
            transcript: What was said.
            now: The present, timezone-aware, for reading time phrases.
            carry: The project the conversation was already about, if any.
            activity: Project name -> how busy its terminals are, 0 to 1.

        Returns:
            The ranked candidates, the time window, and the acting threshold.

        Raises:
            ValueError: If ``now`` is not timezone-aware.
        """
        said = words(transcript)
        window = parse_window(transcript, now)
        scored = [
            (project, *self._score(project, said, carry, activity or {}))
            for project in self._registry.projects
        ]
        spans_projects = window is not None and not any(direct for *_, direct in scored)
        candidates = (
            ()
            if spans_projects
            else tuple(
                sorted(
                    (
                        Candidate(project=project, score=score, reasons=tuple(reasons))
                        for project, score, reasons, _ in scored
                        if score >= self._settings.resolver_min_score
                    ),
                    key=lambda candidate: candidate.score,
                    reverse=True,
                )
            )
        )
        return Resolution(
            candidates=candidates, window=window, ask_margin=self._settings.resolver_ask_margin
        )
