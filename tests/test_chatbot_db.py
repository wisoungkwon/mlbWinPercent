"""챗봇 기록 DB의 안전장치 테스트."""
import sqlite3

import pytest

from chatbot.db import DB_PATH, read_only_connect

if not DB_PATH.exists():
    pytest.skip("stats.db가 없어 건너뜀(python src/chatbot/db.py)", allow_module_level=True)


def test_select_works():
    con = read_only_connect()
    assert con.execute("select count(*) from teams").fetchone()[0] == 30
    assert con.execute("with recursive n(x) as (select 1 union all select x+1 from n where x<3) select sum(x) from n").fetchone()[0] == 6


@pytest.mark.parametrize("sql", [
    "delete from games",
    "update teams set name_ko = 'x'",
    "insert into teams values ('a', 'b', 'c', 'd')",
    "drop table teams",
    "create table t (x)",
    "pragma writable_schema = 1",
    "attach database 'other.db' as other",
])
def test_writes_are_blocked(sql):
    con = read_only_connect()
    with pytest.raises(sqlite3.DatabaseError):
        con.execute(sql)
