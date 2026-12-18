"""Task suites: four example suites, and the structure any new suite follows.

Each suite has two atomic tasks A and B and the composites A->B and B->A. The
order (A, B, A->B, B->A) is the task index used everywhere: in the group key
``task_index * 10 + phase``, in the skill index of the progress potentials, and
in the instruction of the teacher during distillation.
"""

from dataclasses import dataclass

CHUNKS_PER_PHASE = 30  # 450 control steps per atomic task, 15 steps per chunk


@dataclass(frozen=True)
class Suite:
    name: str
    skills: tuple[str, str]
    tasks: tuple[str, str, str, str]
    instructions: tuple[str, str, str, str]

    @property
    def atomic_instructions(self) -> tuple[str, str]:
        return self.instructions[0], self.instructions[1]

    @staticmethod
    def num_phases(task_index: int) -> int:
        return 1 if task_index < 2 else 2

    @staticmethod
    def skill(task_index: int, phase: int) -> int:
        """Index of the skill that is active in ``phase`` of task ``task_index``."""
        return (0, 1, phase, 1 - phase)[task_index]


def _suite(index: int, a: str, b: str) -> Suite:
    """Bin suite of objects ``a`` and ``b``, e.g. (1, "banana", "rubiks_cube")."""
    cls = {x: x.title().replace("_", "") for x in (a, b)}
    text = {x: x.replace("_", " ") for x in (a, b)}
    prefix = f"Suite{index}"
    return Suite(
        name=f"suite{index}",
        skills=(a, b),
        tasks=(
            f"{prefix}{cls[a]}InBinTask",
            f"{prefix}{cls[b]}InBinTask",
            f"{prefix}{cls[a]}Then{cls[b]}Task",
            f"{prefix}{cls[b]}Then{cls[a]}Task",
        ),
        instructions=(
            f"Put the {text[a]} in the grey bin",
            f"Put the {text[b]} in the grey bin",
            f"Put the {text[a]} in the grey bin, then put the {text[b]} in the grey bin",
            f"Put the {text[b]} in the grey bin, then put the {text[a]} in the grey bin",
        ),
    )


SUITES = {
    s.name: s
    for s in (
        _suite(1, "banana", "rubiks_cube"),
        _suite(2, "green_block", "red_block"),
        _suite(3, "mug", "banana"),
        _suite(4, "red_block", "yellow_block"),
    )
}
