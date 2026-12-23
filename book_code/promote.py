import hashlib
import json
from dataclasses import asdict, dataclass, field

@dataclass(frozen=True)
class ModelVersion:
    name: str
    code_commit: str
    data_hash: str
    config: dict = field(hash=False)
    metrics: dict = field(hash=False)

    @property
    def id(self) -> str:
        body = {k: v for k, v in asdict(self).items() if k != "metrics"}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]

class Registry:
    def __init__(self):
        self.versions, self.live, self.log = {}, [], []

    def register(self, version: ModelVersion) -> str:
        self.versions[version.id] = version
        return version.id

    def promote(self, version_id: str, approver: str, gates: dict[str, float]) -> None:
        metrics = self.versions[version_id].metrics
        failed = [m for m, low in gates.items() if metrics.get(m, float("-inf")) < low]
        if failed:
            raise ValueError(f"gates failed: {failed}")
        self.live.append(version_id)
        self.log.append(("promote", version_id, approver))

    def rollback(self, approver: str) -> str:
        if len(self.live) < 2:
            raise ValueError("no previous version")
        self.log.append(("rollback", self.live.pop(), approver))
        return self.live[-1]
