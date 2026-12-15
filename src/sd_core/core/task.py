from abc import ABC, abstractmethod


class Task[Context, State, Result](ABC):
    def __init__(self, state: State) -> None:
        self._state = state

    @abstractmethod
    def run(self, context: Context) -> Result:
        """Run with task-local state and the shared execution context."""
