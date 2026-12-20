from euaiact.schemas import Clause


class FakeLlm:
    """Offline Llm. `responses` maps schema class -> instance or callable(system, user)."""

    def __init__(self, responses: dict):
        self.responses = responses
        self.calls: list[tuple[str, str, type]] = []

    def structured(self, system: str, user: str, schema):
        self.calls.append((system, user, schema))
        value = self.responses[schema]
        return value(system, user) if callable(value) else value


class FakeRetriever:
    def __init__(self, clauses: list[Clause]):
        self.clauses = clauses

    def search(self, query: str, k: int = 8) -> list[Clause]:
        return self.clauses[:k]
