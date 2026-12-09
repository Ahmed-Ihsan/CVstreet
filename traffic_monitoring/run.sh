#!/usr/bin/env bash
# تشغيل المشروع على Linux و macOS.
#   ./run.sh                              لوحة التحكم على http://localhost:8501
#   ./run.sh cli --max-seconds 60         سطر الأوامر (أي خيارات بعد cli تُمرَّر إلى main.py)
#   ./run.sh test                         الاختبارات
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
VENV=".venv"
STAMP="$VENV/requirements.installed"

if [ ! -x "$VENV/bin/python" ]; then
    command -v "$PYTHON" >/dev/null || { echo "Python 3 غير مثبّت. ثبّته من python.org ثم أعد المحاولة."; exit 1; }
    echo "إنشاء البيئة الافتراضية..."
    "$PYTHON" -m venv "$VENV"
fi

# تُثبَّت المكتبات أول مرة، ومن جديد كلما تغيّر requirements.txt
if ! cmp -s requirements.txt "$STAMP"; then
    echo "تثبيت المكتبات (قد يستغرق بضع دقائق أول مرة)..."
    "$VENV/bin/python" -m pip install --upgrade pip -q
    "$VENV/bin/python" -m pip install -r requirements.txt
    cp requirements.txt "$STAMP"
fi

if ! command -v node >/dev/null && ! command -v deno >/dev/null; then
    echo "تنبيه: جلب فيديوهات يوتيوب يتطلب Node.js أو Deno. بقية المزايا تعمل بدونهما."
fi

case "${1:-app}" in
    app)  shift || true; exec "$VENV/bin/python" -m streamlit run app.py "$@" ;;
    cli)  shift; exec "$VENV/bin/python" main.py "$@" ;;
    test) shift; exec "$VENV/bin/python" -m pytest -q "$@" ;;
    *)    echo "الاستخدام: ./run.sh [app|cli|test] [خيارات]"; exit 1 ;;
esac
