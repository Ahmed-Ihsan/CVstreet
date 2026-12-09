#!/usr/bin/env bash
# Runs traffic_monitoring/setup.sh (same options: --skip-tests --cpu --recreate)
exec "$(dirname "$0")/traffic_monitoring/setup.sh" "$@"
