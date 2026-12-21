import contextlib
import json
import os
import sqlite3

import config


def setup_sqlite(force=False):
    json_path = config.CARRIERS_JSON_PATH
    db_path = config.DB_PATH
    
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Source carriers.json not found at {json_path}. Run generate_carriers.py first.")
        
    print("Setting up SQLite database...")
    
    with open(json_path, encoding="utf-8") as f:
        carriers = json.load(f)
    target_count = len(carriers)

    # Check if table already exists and is populated to implement idempotency
    if not force and os.path.exists(db_path):
        try:
            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                cursor = conn.cursor()
                cursor.execute("PRAGMA journal_mode=WAL;")
                cursor.execute("SELECT COUNT(*) FROM carriers")
                count = cursor.fetchone()[0]
                cursor.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='carriers_fts'")
                fts_exists = cursor.fetchone()[0]
                if count == target_count and fts_exists > 0:
                    print(f"SQLite database and FTS5 index already populated with {count} records. Skipping ingestion.")
                    return
        except sqlite3.OperationalError:
            pass
            
    db_dir = os.path.dirname(db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)

    with contextlib.closing(sqlite3.connect(db_path)) as conn, conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.execute("DROP TABLE IF EXISTS carriers_fts")
        cursor.execute("DROP TABLE IF EXISTS carriers")
        cursor.execute("""
        CREATE TABLE carriers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            carrier_name TEXT NOT NULL,
            dot_number TEXT UNIQUE NOT NULL,
            mc_number TEXT UNIQUE NOT NULL,
            hq_state TEXT NOT NULL,
            service_regions TEXT NOT NULL,
            equipment_types TEXT NOT NULL,
            cargo_specializations TEXT NOT NULL,
            safety_rating TEXT NOT NULL,
            years_operating INTEGER NOT NULL,
            contact_email TEXT NOT NULL,
            notes TEXT NOT NULL
        )
        """)
        
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_carriers_hq_state ON carriers (hq_state)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_carriers_safety_rating ON carriers (safety_rating)")
        
        batch_data = [
            (
                c["carrier_name"],
                c["dot_number"],
                c["mc_number"],
                c["hq_state"],
                json.dumps(c["service_regions"]),
                json.dumps(c["equipment_types"]),
                json.dumps(c["cargo_specializations"]),
                c["safety_rating"],
                c["years_operating"],
                c["contact_email"],
                c["notes"]
            )
            for c in carriers
        ]
        
        cursor.executemany("""
        INSERT INTO carriers (
            carrier_name, dot_number, mc_number, hq_state, 
            service_regions, equipment_types, cargo_specializations, 
            safety_rating, years_operating, contact_email, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, batch_data)

        # Create FTS5 external content table and populate inverted index
        cursor.execute("""
        CREATE VIRTUAL TABLE carriers_fts USING fts5(
            carrier_name, dot_number, mc_number, hq_state, 
            service_regions, equipment_types, cargo_specializations, notes,
            content=carriers, content_rowid=id
        )
        """)
        cursor.execute("INSERT INTO carriers_fts(carriers_fts) VALUES('rebuild')")

        # FTS5 External Content synchronization triggers to prevent index drift
        cursor.execute("""
        CREATE TRIGGER IF NOT EXISTS carriers_ai AFTER INSERT ON carriers BEGIN
            INSERT INTO carriers_fts(rowid, carrier_name, dot_number, mc_number, hq_state, service_regions, equipment_types, cargo_specializations, notes)
            VALUES (new.id, new.carrier_name, new.dot_number, new.mc_number, new.hq_state, new.service_regions, new.equipment_types, new.cargo_specializations, new.notes);
        END;
        """)
        cursor.execute("""
        CREATE TRIGGER IF NOT EXISTS carriers_ad AFTER DELETE ON carriers BEGIN
            INSERT INTO carriers_fts(carriers_fts, rowid, carrier_name, dot_number, mc_number, hq_state, service_regions, equipment_types, cargo_specializations, notes)
            VALUES ('delete', old.id, old.carrier_name, old.dot_number, old.mc_number, old.hq_state, old.service_regions, old.equipment_types, old.cargo_specializations, old.notes);
        END;
        """)
        cursor.execute("""
        CREATE TRIGGER IF NOT EXISTS carriers_au AFTER UPDATE ON carriers BEGIN
            INSERT INTO carriers_fts(carriers_fts, rowid, carrier_name, dot_number, mc_number, hq_state, service_regions, equipment_types, cargo_specializations, notes)
            VALUES ('delete', old.id, old.carrier_name, old.dot_number, old.mc_number, old.hq_state, old.service_regions, old.equipment_types, old.cargo_specializations, old.notes);
            INSERT INTO carriers_fts(rowid, carrier_name, dot_number, mc_number, hq_state, service_regions, equipment_types, cargo_specializations, notes)
            VALUES (new.id, new.carrier_name, new.dot_number, new.mc_number, new.hq_state, new.service_regions, new.equipment_types, new.cargo_specializations, new.notes);
        END;
        """)
        
    print(f"Successfully populated SQLite database and FTS5 index with {len(carriers)} records at {db_path}.")

if __name__ == "__main__":
    setup_sqlite()
