"""New in 6.4: the same traces also in Langfuse. The tracing by hand from 6.3 stays."""
import os
from contextlib import contextmanager

from langfuse import Langfuse

from tracing import Trace


class LangfuseTrace(Trace):
    """As Trace, but every span also goes to Langfuse as an observation."""

    client = None  # one for all requests, it sends in the background

    def __init__(self):
        super().__init__()
        self.id = self.id.replace("-", "")  # Langfuse wants 32 hex characters without hyphens
        if LangfuseTrace.client is None:
            # without an address everything would go to the cloud, so we ask for it explicitly
            LangfuseTrace.client = Langfuse(base_url=os.environ["LANGFUSE_BASE_URL"])
        request = self.client.start_observation(trace_context={"trace_id": self.id},
                                                name="request")
        self.open = [request]  # the observations running right now, the innermost last

    @contextmanager
    def span(self, name):
        """As in 6.3, plus an observation in Langfuse with the same data."""
        observation = self.open[-1].start_observation(name=name)  # inside the outer span
        self.open.append(observation)
        try:
            with super().span(name) as data:  # the tracing by hand carries on
                yield data
        finally:
            self.open.pop()
            observation.update(output=data, level="ERROR" if "error" in data else None)
            observation.end()

    def save(self):
        super().save()  # traces.jsonl as before
        request = self.open[0]
        request.update(input=self.data.get("question"), output=self.data.get("answer"),
                       metadata={"role": self.data.get("role")})
        request.end()  # only ended, not waited for: sending runs in the background
