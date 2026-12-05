"""
Seed script: creates data/hr_test.db, a deliberately awkward second database for
checking that the app really is schema-agnostic. Run: python data/seed_hr.py

What makes it awkward (compared with the film festival sample):
  * cryptic column names (nm, dept, boss, lead, sid, pid)
  * staff.dept says "REFERENCES departments" without naming the column
    (it points at departments.dept_code, a TEXT primary key)
  * staff.boss references staff itself (self-join needed)
  * assignments has a composite primary key and two foreign keys
  * ledger_b references ledger_a through a composite foreign key
  * audit_log has no keys at all
"""

import os
import sqlite3

DB_PATH = os.path.join(os.path.dirname(__file__), "hr_test.db")

HR_SCHEMA = """
CREATE TABLE departments (dept_code TEXT PRIMARY KEY, label TEXT, budget REAL);
CREATE TABLE staff (
    sid INTEGER PRIMARY KEY, nm TEXT, salary INTEGER, grade TEXT,
    dept TEXT REFERENCES departments,          -- parent named, column not: implicit PK
    boss INTEGER REFERENCES staff(sid)         -- self-reference
);
CREATE TABLE projects (pid INTEGER PRIMARY KEY, title TEXT, lead INTEGER REFERENCES staff(sid));
CREATE TABLE assignments (
    sid INTEGER, pid INTEGER, hours INTEGER,
    PRIMARY KEY (sid, pid),
    FOREIGN KEY (sid) REFERENCES staff(sid),
    FOREIGN KEY (pid) REFERENCES projects(pid)
);
CREATE TABLE audit_log (ts TEXT, event TEXT);   -- no keys at all
CREATE TABLE ledger_a (x INTEGER, y INTEGER, PRIMARY KEY (x, y));
CREATE TABLE ledger_b (id INTEGER PRIMARY KEY, ax INTEGER, ay INTEGER,
                       FOREIGN KEY (ax, ay) REFERENCES ledger_a(x, y));

INSERT INTO departments VALUES ('ENG','Engineering',900000.0),('OPS','Operations',400000.0),('HR','People',150000.0);
INSERT INTO staff VALUES
  (1,'Ada',120,'A','ENG',NULL),(2,'Brook',95,'B','ENG',1),(3,'Cy',70,'C','OPS',1),
  (4,'Dee',88,'B','OPS',3),(5,'Eli',60,'C','HR',NULL),(6,'Fay',130,'A','ENG',1);
INSERT INTO projects VALUES (10,'Atlas',1),(11,'Beacon',3),(12,'Comet',6);
INSERT INTO assignments VALUES (1,10,40),(2,10,30),(3,11,35),(4,11,20),(6,12,45);
INSERT INTO audit_log VALUES ('2024-01-01','login'),('2024-01-02','logout');
INSERT INTO ledger_a VALUES (1,1),(1,2);
INSERT INTO ledger_b VALUES (1,1,1),(2,1,2);
"""


def build(path: str = DB_PATH) -> None:
    if os.path.exists(path):
        os.remove(path)
    conn = sqlite3.connect(path)
    conn.executescript(HR_SCHEMA)
    conn.commit()
    conn.close()


if __name__ == "__main__":
    build()
    print(f"Created {DB_PATH}")
