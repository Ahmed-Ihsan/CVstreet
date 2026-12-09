"""اختبار دخان: كل صفحات لوحة التحكم تُشغَّل بلا استثناءات (يلتقط أخطاء الاستيراد والعرض)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = ["نظرة عامة", "تحليل فيديو", "الإحصائيات", "مقارنة", "المركبات المسرعة", "الحفر", "الإعدادات"]


@pytest.fixture(scope="module")
def app():
    return AppTest.from_file(APP, default_timeout=60).run()


def test_app_starts(app):
    assert not app.exception


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(app, page):
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, [e.value for e in app.exception]


def test_analyze_page_potholes_mode(app):
    app.sidebar.radio[0].set_value("تحليل فيديو").run()
    app.get("button_group")[0].set_value("حفر").run()
    assert not app.exception, [e.value for e in app.exception]
