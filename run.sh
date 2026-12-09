#!/usr/bin/env bash
# يشغّل traffic_monitoring/run.sh من هذا المجلد (نفس الخيارات: app | cli | test)
exec "$(dirname "$0")/traffic_monitoring/run.sh" "$@"
