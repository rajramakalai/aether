"""
Asynchronous Out-of-Band Telemetry Bus (Fire-and-Forget Cognitive Telemetry)
Streams:
- Sub-vocal thought deltas
- Surfaced memories & intuition gists
- Emotional vector shifts & Orb states
- Ambition momentum shifts & Active Goals / Introspection events
Guarantees:
- Emit is completely non-blocking (<0.05ms); never awaits network I/O or blocks LLM thinking.
- Listeners consume events asynchronously via Server-Sent Events (SSE).
- Each listener belongs to one person ("master", or "g:<id>" for an invited guest) and gets only the events
  addressed to that person. An event goes to the owner unless it says otherwise.
"""

import time
import json
import asyncio
import threading
from typing import Dict, Any, List, Optional, AsyncGenerator

class TelemetryBus:
    def __init__(self, max_queue_size: int = 100):
        self.max_queue_size = max_queue_size
        self._listeners: List[asyncio.Queue] = []
        self._keys: Dict[int, str] = {}          # id(queue) -> whose page it is
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def register_loop(self, loop: asyncio.AbstractEventLoop):
        """Associates the running asyncio event loop for thread-safe cross-thread dispatch."""
        self._loop = loop

    def emit(self, event_type: str, data: Dict[str, Any], to: str = "master"):
        """
        Thread-safe, fire-and-forget event emission, to one person's pages (the owner's unless `to` says).
        Does NOT block the sender thread.
        """
        payload = {
            "type": event_type,
            "timestamp": time.time(),
            "data": data
        }

        with self._lock:
            dead_listeners = []
            for q in self._listeners:
                if self._keys.get(id(q), "master") != to:
                    continue
                try:
                    if q.full():
                        try:
                            q.get_nowait() # Drop oldest if buffer full
                        except Exception:
                            pass
                    
                    if self._loop and self._loop.is_running():
                        self._loop.call_soon_threadsafe(q.put_nowait, payload)
                    else:
                        q.put_nowait(payload)
                except Exception:
                    dead_listeners.append(q)

            for d in dead_listeners:
                if d in self._listeners:
                    self._listeners.remove(d)
                    self._keys.pop(id(d), None)

    def register_queue(self, queue: asyncio.Queue, key: str = "master"):
        """Immediately registers a queue as a listener for one person."""
        with self._lock:
            if queue not in self._listeners:
                self._listeners.append(queue)
            self._keys[id(queue)] = key or "master"

    def unregister_queue(self, queue: asyncio.Queue):
        """Unregisters an active queue."""
        with self._lock:
            if queue in self._listeners:
                self._listeners.remove(queue)
            self._keys.pop(id(queue), None)

    def listener_count(self, key: str = "master") -> int:
        """How many of this person's pages are open to hear her."""
        with self._lock:
            return sum(1 for q in self._listeners if self._keys.get(id(q), "master") == key)

    async def subscribe(self, key: str = "master") -> AsyncGenerator[Dict[str, Any], None]:
        """Async generator yielding events for SSE streaming."""
        queue: asyncio.Queue = asyncio.Queue(maxsize=self.max_queue_size)
        
        # Capture the current running event loop
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            pass

        self.register_queue(queue, key)

        try:
            while True:
                # Wait for next event
                event = await queue.get()
                yield event
        except asyncio.CancelledError:
            pass
        finally:
            self.unregister_queue(queue)

_global_telemetry_bus: Optional[TelemetryBus] = None

def get_telemetry_bus() -> TelemetryBus:
    global _global_telemetry_bus
    if _global_telemetry_bus is None:
        _global_telemetry_bus = TelemetryBus()
    return _global_telemetry_bus
