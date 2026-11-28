"""SQLite storage for anonymized occupancy history (no PII or raw video stored)."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List


class OccupancyStorage:
    def __init__(self, db_path: str | Path = "data/campuspark.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), check_same_thread=False)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS occupancy_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    lot_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    total_capacity INTEGER NOT NULL,
                    occupied_spaces INTEGER NOT NULL,
                    available_spaces INTEGER NOT NULL,
                    unknown_spaces INTEGER NOT NULL,
                    occupancy_rate REAL NOT NULL
                )
                """
            )
            conn.commit()

    def record_snapshot(
        self,
        lot_id: str,
        timestamp: str,
        total_capacity: int,
        occupied_spaces: int,
        available_spaces: int,
        unknown_spaces: int,
        occupancy_rate: float,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO occupancy_history (
                    lot_id, timestamp, total_capacity, occupied_spaces,
                    available_spaces, unknown_spaces, occupancy_rate
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lot_id,
                    timestamp,
                    total_capacity,
                    occupied_spaces,
                    available_spaces,
                    unknown_spaces,
                    occupancy_rate,
                ),
            )
            conn.commit()

    def get_history(self, lot_id: str, limit: int = 30) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT timestamp, total_capacity, occupied_spaces,
                       available_spaces, unknown_spaces, occupancy_rate
                FROM occupancy_history
                WHERE lot_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (lot_id, limit),
            ).fetchall()
        rows.reverse()
        return [
            {
                "timestamp": r[0],
                "total_capacity": r[1],
                "occupied_spaces": r[2],
                "available_spaces": r[3],
                "unknown_spaces": r[4],
                "occupancy_rate": r[5],
            }
            for r in rows
        ]
