from time import perf_counter

class RequestMetrics:
    def __init__(self):
        self.arrival_time=None
        self.first_token_time=None
        self.finish_time=None
        self.output_token=0
        self.finished=False

class MetricsCollector:
    def __init__(self):
        self.data={}

    def _get(self,req_id):
        if req_id not in self.data:
            self.data[req_id] = RequestMetrics()
        return self.data[req_id]

    def on_request_arrival(self,req_id):
        req_metrics=self._get(req_id)
        time=perf_counter()
        if req_metrics.arrival_time is None:
            req_metrics.arrival_time=time

    def on_token_generated(self,req_id,n=1):
        req_metrics=self._get(req_id)
        time=perf_counter()
        if req_metrics.first_token_time is None:
            req_metrics.first_token_time=time
        req_metrics.output_token+=n

    def on_request_finished(self,req_id):
        req_metrics=self._get(req_id)
        time=perf_counter()
        if not req_metrics.finished:
            req_metrics.finish_time=time
            req_metrics.finished=True