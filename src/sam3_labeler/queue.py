import json

import redis
from redis.exceptions import TimeoutError as RedisTimeoutError

from sam3_labeler.config import Settings, get_settings


class JobQueue:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.client = redis.Redis.from_url(self.settings.redis_url, decode_responses=True)

    def enqueue(self, job_id: str) -> None:
        self.client.rpush(self.settings.queue_name, json.dumps({"job_id": job_id}))

    def pop(self, timeout: int = 5) -> str | None:
        try:
            item = self.client.blpop([self.settings.queue_name], timeout=timeout)
        except RedisTimeoutError:
            return None
        if not item:
            return None
        _, payload = item
        return json.loads(payload)["job_id"]
