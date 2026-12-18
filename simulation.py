from __future__ import annotations

import csv
import threading
import time
from dataclasses import dataclass, field
from statistics import mean
from typing import Optional


@dataclass
class User:
    user_id: int

@dataclass
class EventSeat:
    event_seat_id: int
    status: str = "available"

@dataclass
class Reservation:
    reservation_id: int
    user_id: int
    event_seat_id: int
    status: str = "active"

@dataclass
class Ticket:
    ticket_id: int
    order_id: int
    event_seat_id: int

@dataclass
class Order:
    order_id: int
    user_id: int
    ticket_id: int

@dataclass
class Result:
    phase: str
    threads: int
    successful_transactions: int
    duplicate_orders: int
    timeouts: int
    elapsed_seconds: float
    average_latency_ms: float

    @property
    def throughput_per_second(self) -> float:
        return self.successful_transactions / self.elapsed_seconds if self.elapsed_seconds else 0.0

    @property
    def accuracy(self) -> str:
        return "valid" if self.duplicate_orders == 0 else "violation"

class TicketingSystem:
    def __init__(self, strict_isolation: bool, thread_count: int, lock_timeout: float = 0.05):
        self.event_seat = EventSeat(event_seat_id=1)
        self.strict_isolation = strict_isolation
        self.lock_timeout = lock_timeout
        self.lock = threading.Lock()
        self.barrier = threading.Barrier(thread_count)
        self.reservations: list[Reservation] = []
        self.tickets: list[Ticket] = []
        self.orders: list[Order] = []
        self.latencies: list[float] = []
        self.timeouts = 0
        self.counter_lock = threading.Lock()
        self.next_reservation_id = 1
        self.next_order_id = 1
        self.next_ticket_id = 1

    def _next_ids(self) -> tuple[int, int, int]:
        with self.counter_lock:
            reservation_id = self.next_reservation_id
            order_id = self.next_order_id
            ticket_id = self.next_ticket_id
            self.next_reservation_id += 1
            self.next_order_id += 1
            self.next_ticket_id += 1
        return reservation_id, order_id, ticket_id

    def purchase(self, user: User) -> None:
        started = time.perf_counter()
        acquired = False

        try:
            if self.strict_isolation:
                acquired = self.lock.acquire(timeout=self.lock_timeout)
                if not acquired:
                    with self.counter_lock:
                        self.timeouts += 1
                    return
                
            available = self.event_seat.status == "available"

            if not self.strict_isolation:
                self.barrier.wait()

            time.sleep(0.01)

            if available:
                reservation_id, order_id, ticket_id = self._next_ids()
                reservation = Reservation(reservation_id, user.user_id, self.event_seat.event_seat_id)
                ticket = Ticket(ticket_id, order_id, self.event_seat.event_seat_id)
                order = Order(order_id, user.user_id, ticket_id)
                self.reservations.append(reservation)
                self.tickets.append(ticket)
                self.orders.append(order)
                self.event_seat.status = "sold"
        finally:
            if acquired:
                self.lock.release()
            self.latencies.append((time.perf_counter() - started) * 1000)


def run_once(phase: str, thread_count: int) -> Result:
    strict = phase == "strict"
    system = TicketingSystem(strict_isolation=strict, thread_count=thread_count)
    users = [User(user_id=i) for i in range(thread_count)]
    threads = [threading.Thread(target=system.purchase, args=(user,)) for user in users]

    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - started

    duplicate_orders = max(0, len(system.orders) - 1)
    return Result(
        phase=phase,
        threads=thread_count,
        successful_transactions=len(system.orders),
        duplicate_orders=duplicate_orders,
        timeouts=system.timeouts,
        elapsed_seconds=elapsed,
        average_latency_ms=mean(system.latencies),
    )


def run_experiment(repetitions: int = 5) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for phase in ("unenforced", "strict"):
        for thread_count in (10, 100, 1000):
            results = [run_once(phase, thread_count) for _ in range(repetitions)]
            rows.append(
                {
                    "phase": phase,
                    "threads": thread_count,
                    "successful_transactions": round(mean(r.successful_transactions for r in results), 2),
                    "duplicate_orders": round(mean(r.duplicate_orders for r in results), 2),
                    "timeouts": round(mean(r.timeouts for r in results), 2),
                    "throughput_per_second": round(mean(r.throughput_per_second for r in results), 2),
                    "average_latency_ms": round(mean(r.average_latency_ms for r in results), 2),
                    "accuracy": "valid" if all(r.duplicate_orders == 0 for r in results) else "violation",
                }
            )
    return rows


if __name__ == "__main__":
    rows = run_experiment()
    fieldnames = list(rows[0].keys())
    with open("simulation_results.csv", "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    for row in rows:
        print(row)
