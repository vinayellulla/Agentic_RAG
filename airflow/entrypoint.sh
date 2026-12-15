#!/bin/bash
set -e

# Airflow keeps its own tables in a separate database, next to the one that stores the papers.
echo "Checking that the Airflow database exists..."
python - <<'PY'
import os

import psycopg2
from psycopg2 import sql
from sqlalchemy.engine import make_url

url = make_url(os.environ["AIRFLOW__DATABASE__SQL_ALCHEMY_CONN"])
connection = psycopg2.connect(
    host=url.host, port=url.port or 5432, user=url.username, password=url.password, dbname="postgres"
)
connection.autocommit = True  # CREATE DATABASE cannot run inside a transaction
with connection.cursor() as cursor:
    cursor.execute("SELECT 1 FROM pg_database WHERE datname = %s", (url.database,))
    if cursor.fetchone() is None:
        cursor.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(url.database)))
        print(f"Created database {url.database}")
connection.close()
PY

airflow db migrate

# Does nothing if the user already exists
airflow users create \
    --username admin --password admin \
    --firstname Admin --lastname User \
    --role Admin --email admin@example.com

# A restarted container can still hold the old PID file, which would stop the webserver from starting
rm -f "${AIRFLOW_HOME}/airflow-webserver.pid"

airflow webserver --port 8080 &
exec airflow scheduler
