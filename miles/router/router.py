import argparse
import asyncio
import json
import logging

import httpx
import setproctitle
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.responses import Response

from miles.utils.misc import load_function

logger = logging.getLogger(__name__)


def run_router(args):
    """
    Run the Miles router with the specified configuration.
    """
    # Visible to `pkill -9 miles`; without this the daemon inherits "python".
    setproctitle.setproctitle("miles-router")

    # Initialize the router with tokenizer and lazy worker initialization
    miles_router = MilesRouter(args, verbose=False)

    # Start the server
    uvicorn.run(miles_router.app, host=args.sglang_router_ip, port=args.sglang_router_port, log_level="info")


class MilesRouter:
    def __init__(self, args, verbose=False):
        """Initialize the miles-router with SGLang router address"""
        self.args = args
        self.verbose = verbose

        self.app = FastAPI()
        self.app.router.on_startup.append(self._start_background_health_check)

        # URL -> Active Request Count (load state)
        self.worker_request_counts: dict[str, int] = {}
        # URL -> Consecutive Failures
        self.worker_failure_counts: dict[str, int] = {}
        # Quarantined workers excluded from routing pool (health failures).
        self.dead_workers: set[str] = set()
        # F3: admission state — workers in this set accept new requests.
        # Disabled workers still appear in worker_request_counts but are excluded from routing.
        self.enabled_workers: set[str] = set()
        # F3: URL -> engine_index (provided at /add_worker?engine_index=... for metadata injection).
        self.worker_engine_index_map: dict[str, int] = {}
        self.max_weight_version = None

        max_connections = getattr(args, "miles_router_max_connections", None)
        if max_connections is None:
            max_connections = (
                args.sglang_server_concurrency * args.rollout_num_gpus // args.rollout_num_gpus_per_engine
            )

        timeout = getattr(args, "miles_router_timeout", None)

        self.client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=max_connections),
            timeout=httpx.Timeout(timeout),
        )

        self._setup_routes()

        for middleware_path in args.miles_router_middleware_paths or []:
            if self.verbose:
                print(f"[miles-router] Loading middleware from: {middleware_path}")
            middleware = load_function(middleware_path)
            self.app.add_middleware(middleware, router=self)

    def _setup_routes(self):
        """Setup all the HTTP routes except catch-all proxy"""
        # sglang-router api
        self.app.post("/add_worker")(self.add_worker)
        self.app.get("/list_workers")(self.list_workers)
        # F3: admission control endpoints
        self.app.post("/disable_worker")(self.disable_worker)
        self.app.post("/enable_worker")(self.enable_worker)
        self.app.post("/remove_worker")(self.remove_worker)
        # Catch-all route for proxying to SGLang - must be registered LAST
        self.app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])(self.proxy)

    async def _start_background_health_check(self):
        asyncio.create_task(self._health_check_loop())

    async def _check_worker_health(self, url):
        """Encapsulated health check logic for better maintainability."""
        try:
            response = await self.client.get(f"{url}/health", timeout=5.0)
            if response.status_code == 200:
                return url, True
            logger.debug(f"[miles-router] Worker {url} is unhealthy (Status: {response.status_code})")
        except Exception as e:
            logger.debug(f"[miles-router] Worker {url} health check failed: {e}")
        return url, False

    async def _health_check_loop(self):
        """Background loop to monitor worker health and adjust routing pool."""
        interval = self.args.rollout_health_check_interval
        threshold = self.args.miles_router_health_check_failure_threshold

        while True:
            try:
                await asyncio.sleep(interval)

                # F3: Only probe enabled live workers. Disabled workers are sleeping
                # (no SGLang process to answer /health) — probing them would mark them
                # dead and prevent re-admission after wake_partial.
                urls = [
                    u for u in self.worker_request_counts
                    if u in self.enabled_workers and u not in self.dead_workers
                ]
                if not urls:
                    continue

                results = await asyncio.gather(*(self._check_worker_health(url) for url in urls))

                for url, is_healthy in results:
                    if not is_healthy:
                        failures = self.worker_failure_counts.get(url, 0) + 1
                        self.worker_failure_counts[url] = failures

                        if failures >= threshold:
                            logger.warning(
                                f"[miles-router] Worker {url} failed {threshold} consecutive health checks. Marking as DEAD."
                            )
                            self.dead_workers.add(url)
                            # TODO (chenyang): Connect back 'dead' workers requires a mechanism to sync
                            # model versions to avoid off-policy issues from stale weights, since these
                            # dead workers' parameters may not be refitted.
                    else:
                        self.worker_failure_counts[url] = 0

                logger.debug(
                    f"[miles-router] Health check complete. {len(self.worker_request_counts) - len(self.dead_workers)} workers healthy."
                )

            except asyncio.CancelledError:
                logger.warning("[miles-router] Background health check loop is being cancelled.")
                raise
            except Exception as e:
                logger.error(f"[miles-router] Unexpected error in health check loop: {e}", exc_info=True)
                await asyncio.sleep(5)

    async def proxy(self, request: Request, path: str):
        """Proxy all other requests to the SGLang router"""
        result = await self.do_proxy(request, path)
        return self.build_proxy_response(result)

    async def do_proxy(
        self,
        request: Request,
        path: str,
        body: bytes | None = None,
        headers: dict | None = None,
    ) -> dict:
        """Core proxy logic. Returns dict with request_body, response_body, status_code, headers.

        F3: For path=="generate", mutates JSON body to inject RLix metadata:
          meta_info.miles_engine_index  — engine_index of the serving worker
          meta_info.miles_admission_disabled — True if worker was disabled at response time
        This enables multi_turn.py to classify scheduler-preempted aborts.
        Only /generate gets metadata injection; other paths are forwarded unmodified.
        """
        worker_url = self._use_url()
        url = f"{worker_url}/{path}"

        if body is None:
            body = await request.body()
        if headers is None:
            headers = dict(request.headers)
        if body is not None:
            headers = {k: v for k, v in headers.items() if k.lower() not in ("content-length", "transfer-encoding")}

        try:
            response = await self.client.request(request.method, url, content=body, headers=headers)
            content = await response.aread()
            upstream_headers = dict(response.headers)

            # F3: Inject RLix admission metadata into /generate responses only.
            # - Strip Content-Encoding before mutating JSON (stale encoding header would corrupt client).
            # - Non-JSON body (e.g. gzip compressed) falls through silently; in RLix mode this
            #   triggers RLixRouterMetadataError in multi_turn.py (router upgrade check).
            if path == "generate":
                try:
                    data = json.loads(content)
                    meta = data.setdefault("meta_info", {})
                    meta["miles_engine_index"] = self.worker_engine_index_map.get(worker_url, -1)
                    # Read enabled_workers at response time (not request time).
                    # Race window: false positives (preempt detected late) → wasted retry (acceptable).
                    # False negatives (enable raced with in-flight) → practical impossibility (sec vs ms).
                    meta["miles_admission_disabled"] = (worker_url not in self.enabled_workers)
                    content = json.dumps(data).encode()
                    # Strip Content-Encoding only after successful JSON mutation — the old encoding
                    # header is stale for the new body; strip after confirms body was re-serialized.
                    upstream_headers.pop("content-encoding", None)
                    upstream_headers.pop("Content-Encoding", None)
                except (json.JSONDecodeError, KeyError):
                    pass  # Non-JSON (e.g. gzip): RLix mode will raise RLixRouterMetadataError

            return {
                "request_body": body,
                "response_body": content,
                "status_code": response.status_code,
                "headers": upstream_headers,
            }
        finally:
            self._finish_url(worker_url)

    def build_proxy_response(self, result: dict) -> Response:
        """Build HTTP response from proxy result."""
        content = result["response_body"]
        status_code = result["status_code"]
        headers = result["headers"]
        headers = {k: v for k, v in headers.items() if k.lower() not in ("content-length", "transfer-encoding")}
        content_type = headers.get("content-type", "")
        try:
            data = json.loads(content)
            return JSONResponse(content=data, status_code=status_code, headers=headers)
        except Exception:
            return Response(content=content, status_code=status_code, headers=headers, media_type=content_type)

    # -------------------------------------------------------------------------
    # F3: Internal worker lifecycle helpers
    # -------------------------------------------------------------------------

    def _add_worker_internal(self, url: str, engine_index: int = -1) -> None:
        """Register a worker. setdefault avoids resetting inflight counter on re-add."""
        self.worker_request_counts.setdefault(url, 0)
        self.worker_failure_counts.setdefault(url, 0)
        self.enabled_workers.add(url)
        self.worker_engine_index_map[url] = engine_index
        # Re-registering a formerly dead worker clears its dead status.
        self.dead_workers.discard(url)

    def _remove_worker_internal(self, url: str) -> None:
        """Fully unregister a worker (used at engine shutdown)."""
        self.worker_request_counts.pop(url, None)
        self.worker_failure_counts.pop(url, None)
        self.enabled_workers.discard(url)
        self.dead_workers.discard(url)
        self.worker_engine_index_map.pop(url, None)

    def _disable_worker_internal(self, url: str) -> None:
        """Close admission (worker sleeps; preserve registration so re-add doesn't lose inflight)."""
        self.enabled_workers.discard(url)
        # Reset failure count so health probe doesn't accumulate stale failures while asleep.
        self.worker_failure_counts[url] = 0

    def _enable_worker_internal(self, url: str) -> None:
        """Re-open admission (worker woke up). Only re-enables alive workers."""
        if url in self.worker_request_counts:  # still registered
            self.enabled_workers.add(url)

    # -------------------------------------------------------------------------
    # F3: Worker management endpoints
    # -------------------------------------------------------------------------

    async def add_worker(self, request: Request):
        """Add a new worker to the router.

        F3 extension: accepts optional ?engine_index=N for metadata injection.

        Examples:
        - POST /add_worker?url=http://127.0.0.1:10090&engine_index=0
        - POST /add_worker  with body {"url": "http://127.0.0.1:10090"}
        """
        worker_url = request.query_params.get("url") or request.query_params.get("worker_url")
        engine_index = int(request.query_params.get("engine_index", "-1"))

        if not worker_url:
            body = await request.body()
            payload = json.loads(body) if body else {}
            worker_url = payload.get("url") or payload.get("worker_url")
            engine_index = int(payload.get("engine_index", engine_index))

        if not worker_url:
            return JSONResponse(
                status_code=400,
                content={"error": "worker_url is required (use query ?url=... or JSON body)"},
            )

        self._add_worker_internal(worker_url, engine_index)
        if self.verbose:
            print(f"[miles-router] Added worker: {worker_url} (engine_index={engine_index})")
        return {"status": "success", "worker_urls": list(self.worker_request_counts.keys())}

    async def disable_worker(self, request: Request):
        """Close admission for a worker (F3). Worker stays registered but won't receive new requests."""
        url = request.query_params.get("url")
        if not url:
            return JSONResponse(status_code=400, content={"error": "url is required"})
        if url not in self.worker_request_counts:
            return JSONResponse(status_code=404, content={"error": f"worker {url!r} not registered"})
        self._disable_worker_internal(url)
        return {"status": "success", "disabled": url}

    async def enable_worker(self, request: Request):
        """Re-open admission for a worker (F3). Worker must still be registered (not removed)."""
        url = request.query_params.get("url")
        if not url:
            return JSONResponse(status_code=400, content={"error": "url is required"})
        self._enable_worker_internal(url)
        return {"status": "success", "enabled": url}

    async def remove_worker(self, request: Request):
        """Remove a worker from the router (F3, aligns with SGLangEngine.shutdown())."""
        url = request.query_params.get("url")
        if not url:
            body = await request.body()
            payload = json.loads(body) if body else {}
            url = payload.get("url")
        if not url:
            return JSONResponse(status_code=400, content={"error": "url is required"})
        self._remove_worker_internal(url)
        return {"status": "success", "removed": url}

    async def list_workers(self, request: Request):
        """List all registered workers with admission and health state."""
        workers = [
            {
                "url": url,
                "enabled": url in self.enabled_workers,
                "dead": url in self.dead_workers,
                "inflight": self.worker_request_counts.get(url, 0),
                "engine_index": self.worker_engine_index_map.get(url, -1),
            }
            for url in self.worker_request_counts
        ]
        return {"workers": workers}

    def _use_url(self):
        """Select worker URL with minimal active requests.

        F3: Only routes to enabled (admission-open) and alive workers.
        Disabled workers are sleeping (sleep_partial called); routing to them
        would send requests to an offloaded engine.
        """
        valid = set(self.worker_request_counts) & self.enabled_workers - self.dead_workers
        if not valid:
            raise RuntimeError("No enabled live workers available in the routing pool")
        url = min(valid, key=self.worker_request_counts.get)
        self.worker_request_counts[url] += 1
        return url

    def _finish_url(self, url):
        """Mark the request to the given URL as finished"""
        assert url in self.worker_request_counts, f"URL {url} not recognized"
        self.worker_request_counts[url] -= 1
        assert self.worker_request_counts[url] >= 0, f"URL {url} count went negative"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--sglang-host", type=str, required=True)
    parser.add_argument("--sglang-port", type=int, required=True)
    parser.add_argument("--tokenizer-name", type=str, help="Name of the tokenizer to use for tokenization")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")

    args = parser.parse_args()

    # Run the router
    run_router(args)
