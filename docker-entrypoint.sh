#!/bin/sh
set -eu

mkdir -p "$(dirname "$PRAJAPATT_MEMORY_DB")"
chown app:app /var/data
exec gosu app "$@"
