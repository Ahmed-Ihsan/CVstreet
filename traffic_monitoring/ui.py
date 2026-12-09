"""هوية الواجهة: لافتات الطرق وعلامات المسارات.

الألوان نفسها التي يرسمها المعالج على الفيديو: أصفر لخط العدّ، سماوي لخطي السرعة، أحمر للمسرعة.
اللحظة الحركية الوحيدة غير المرتبطة بفعل المستخدم: خط الطريق يُرسم تحت العنوان والأرقام تُعدّ إلى قيمتها،
معًا عند فتح الصفحة. ما عدا ذلك فالحركة تجيب فعلًا (تأشير، ضغط، تحليل جارٍ).
"""

import base64
import html
import re
from pathlib import Path

import cv2

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

GREEN = "#00704A"   # لافتات الطرق، الإجراءات
YELLOW = "#F2C200"  # خط العدّ
OCHRE = "#C99A00"   # الأصفر حين يُرسم أعمدة على الخلفية الفاتحة
CYAN = "#1597A8"    # خطا السرعة
RED = "#C8283A"     # المسرعة
HAZARD = "#B4530A"  # الحفر: برتقالي أعمال الطرق
INK = "#1C2227"
ASPHALT = "#23292E"
MUTED = "#5F686F"
GRID = "#D6D9D3"
STATUS_AR = {"pending": "بانتظار المراجعة", "confirmed": "مؤكدة", "rejected": "مرفوضة"}
STATUS_COLORS = {"pending": HAZARD, "confirmed": GREEN, "rejected": MUTED}

FONT = "Readex Pro, sans-serif"
SERIES = [GREEN, CYAN, OCHRE, RED, MUTED, "#7A5C99"]
VIDEO_COLORS = {"A": GREEN, "B": CYAN}

# لافتة طريق مصغّرة: إطار أبيض على أخضر، وفيها مساران وخط متقطع
LOGO_SVG = (
    '<svg class="tm-logo" viewBox="0 0 40 40" aria-hidden="true">'
    '<rect x="1" y="1" width="38" height="38" rx="7" fill="#00704A"/>'
    '<rect x="4" y="4" width="32" height="32" rx="4.5" fill="none" stroke="#fff" stroke-width="2"/>'
    '<path d="M15 31 L18 9 M25 31 L22 9" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/>'
    '<path d="M20 29v-3.5M20 22v-3.5M20 14.5V11" stroke="#F2C200" stroke-width="2.4" stroke-linecap="round"/>'
    "</svg>"
)

CSS = """
<style>
:root {
  --tm-green: #00704A; --tm-green-dark: #005A3B; --tm-yellow: #F2C200; --tm-ochre: #C99A00; --tm-cyan: #1597A8;
  --tm-hazard: #B4530A; --tm-red: #C8283A; --tm-ink: #1C2227; --tm-ink-2: #3A434A; --tm-muted: #5F686F;
  --tm-asphalt: #23292E; --tm-asphalt-2: #2E353B; --tm-concrete: #E9EBE6;
  --tm-plate: #F7F8F5; --tm-line: #CDD1CA; --tm-line-soft: #DDE0DA;
  --tm-shadow: 0 1px 0 rgba(28,34,39,.06), 0 1px 2px rgba(28,34,39,.06);
  --tm-ease: cubic-bezier(.2, .7, .2, 1); --tm-ease-out: cubic-bezier(.16, 1, .3, 1);
  /* مقياس الخط: نسبة 1.25 على أساس 16px */
  --tm-fs-xs: .8125rem; --tm-fs-sm: .875rem; --tm-fs-md: 1rem; --tm-fs-lg: 1.25rem; --tm-fs-xl: 1.5625rem; --tm-fs-2xl: 2.4375rem;
}

/* ------------------------------------------------ الهيكل */
/* أدوات Streamlit الخاصة بالمطوّر لا مكان لها في لوحة تشغيل */
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"] { display: none !important; }
[data-testid="stHeader"] { background: transparent; height: 0; }

/* الشريط الجانبي على اليمين كما يقتضي اتجاه العربية */
@media (min-width: 768px) {
  [data-testid="stAppViewContainer"] { flex-direction: row-reverse; }
  [data-testid="stSidebarCollapseButton"] { transform: scaleX(-1); }
}

.main .block-container, [data-testid="stMain"] .block-container,
section[data-testid="stSidebar"] { direction: rtl; text-align: right; }
[data-testid="stMain"] [data-testid="stMarkdownContainer"], section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { text-align: right; }
[data-testid="stPlotlyChart"] { direction: ltr; }
[data-testid="stMetricValue"], .tm-num { direction: ltr; unicode-bidi: isolate; font-variant-numeric: tabular-nums; }
[data-testid="stMain"] .block-container { padding: 2.5rem 2.5rem 4rem; max-width: 1280px; }
@media (max-width: 640px) { [data-testid="stMain"] .block-container { padding: 1.5rem 1rem 3rem; } }

/* ------------------------------------------------ الشريط الجانبي: أسفلت بخط حافة متقطع واحد */
section[data-testid="stSidebar"] {
  border-inline-end: 0 !important;
  background-image: repeating-linear-gradient(to bottom, var(--tm-yellow) 0 22px, transparent 22px 40px);
  background-size: 3px 100%; background-repeat: no-repeat; background-position: left 0 top 0;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] { background: transparent; }
.tm-brand { display: flex; align-items: center; gap: .75rem; margin: .25rem 0 2rem; }
.tm-logo { width: 44px; height: 44px; flex: none; filter: drop-shadow(0 1px 0 rgba(0,0,0,.35)); }
.tm-brand b { display: block; color: #fff; font-size: var(--tm-fs-md); font-weight: 650; line-height: 1.3; }
.tm-brand span { display: block; color: #AEB5AD; font-size: var(--tm-fs-xs); line-height: 1.4; }

/* التنقل: كل صفحة مسار، والمسار الحالي معلَّم بخط أصفر */
section[data-testid="stSidebar"] [role="radiogroup"] { gap: 2px; width: 100%; }
section[data-testid="stSidebar"] [role="radiogroup"] > div { width: 100%; }
section[data-testid="stSidebar"] [data-testid="stRadioOption"] {
  margin: 0; padding: .6rem .8rem; border-radius: 5px; width: 100%; cursor: pointer;
  border-inline-start: 3px solid transparent;
  transition: background-color .18s var(--tm-ease), border-color .18s var(--tm-ease);
}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:not([data-testid]) { display: none; }
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p { font-size: .95rem; color: #BCC3BB; display: flex; align-items: center; gap: .6rem; }
section[data-testid="stSidebar"] [data-testid="stRadioOption"] [data-testid="stIconMaterial"] { font-size: 1.2rem; color: #8E968E; transition: color .18s var(--tm-ease); }
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover { background: rgba(255,255,255,.05); }
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {
  background: rgba(255,255,255,.08); border-inline-start-color: var(--tm-yellow);
}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p { color: #fff; font-weight: 550; }
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] [data-testid="stIconMaterial"] { color: var(--tm-yellow); }
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-focus-visible="true"] { outline: 2px solid var(--tm-yellow); outline-offset: 1px; }

/* حالة النظام أسفل التنقل */
.tm-status { margin-top: 2rem; padding-top: 1rem; border-top: 1px solid rgba(255,255,255,.08); }
.tm-status div { display: flex; justify-content: space-between; gap: .5rem; font-size: var(--tm-fs-xs); color: #AEB5AD; padding: .2rem 0; }
.tm-status b { color: #E6E8E3; font-weight: 500; }
.tm-status i { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-inline-end: .4rem; background: #6F7870; vertical-align: 1px; }
.tm-status i.on { background: #3FBF7F; }

/* ------------------------------------------------ رأس الصفحة */
.tm-head { margin-bottom: 2rem; }
.tm-head h1 { font-size: var(--tm-fs-2xl); font-weight: 650; letter-spacing: 0; margin: 0; padding: 0; color: var(--tm-ink); line-height: 1.2; }
.tm-head p { color: var(--tm-muted); margin: .5rem 0 0; font-size: var(--tm-fs-md); max-width: 62ch; line-height: 1.6; }
.tm-road {
  height: 12px; margin-top: 1.1rem; border-radius: 2px; max-width: 420px;
  background-color: var(--tm-asphalt);
  background-image: repeating-linear-gradient(to left, var(--tm-yellow) 0 26px, transparent 26px 46px);
  background-size: 100% 2px; background-repeat: no-repeat; background-position: 0 50%;
  transform-origin: right center; animation: tm-lay .7s var(--tm-ease-out) both, tm-flow 1.4s var(--tm-ease-out) .1s both;
}
.tm-road.running { max-width: none; margin: 0 0 1rem; animation: tm-run .7s linear infinite; }
@keyframes tm-lay { from { transform: scaleX(.15); opacity: 0; } }
@keyframes tm-flow { from { background-position: 184px 50%; } to { background-position: 0 50%; } }
@keyframes tm-run { from { background-position: 0 50%; } to { background-position: -46px 50%; } }

/* ------------------------------------------------ لوحة المؤشرات */
.tm-kpis {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  background: var(--tm-plate); border: 1px solid var(--tm-line); border-radius: 6px; margin: 0 0 1.5rem;
  box-shadow: var(--tm-shadow);
}
.tm-kpi { padding: 1.05rem 1.2rem 1.1rem; border-inline-start: 1px solid var(--tm-line-soft); position: relative; min-width: 0; }
.tm-kpi:first-child { border-inline-start: 0; }
.tm-kpi::before { content: ""; position: absolute; top: -1px; inset-inline-start: 1.2rem; width: 26px; height: 3px; background: var(--tm-muted); }
.tm-kpi.count::before { background: var(--tm-yellow); }
.tm-kpi.speed::before { background: var(--tm-cyan); }
.tm-kpi.alert::before { background: var(--tm-red); }
.tm-kpi.go::before { background: var(--tm-green); }
.tm-kpi.hazard::before { background: var(--tm-hazard); }
.tm-kpi .lbl { display: block; color: var(--tm-muted); font-size: var(--tm-fs-sm); }
.tm-kpi .val { display: block; font-size: 1.95rem; font-weight: 600; color: var(--tm-ink); line-height: 1.2; margin-top: .35rem; text-align: right; white-space: nowrap; }
.tm-kpi .val small { font-size: var(--tm-fs-sm); font-weight: 400; color: var(--tm-muted); margin-inline-start: .3rem; }
.tm-kpi.alert .val.hot { color: var(--tm-red); }
.tm-kpis.pair { grid-template-columns: 1fr 1fr; }
.tm-kpis.pair .tm-kpi:nth-child(odd) { border-inline-start: 0; }
.tm-kpis.pair .tm-kpi:nth-child(n+3) { border-top: 1px solid var(--tm-line-soft); }
.tm-kpis.trio { grid-template-columns: repeat(3, 1fr); }
.tm-kpis.trio .tm-kpi { border-top: 0; }
.tm-kpis.trio .tm-kpi:nth-child(n) { border-inline-start: 1px solid var(--tm-line-soft); }
.tm-kpis.trio .tm-kpi:first-child { border-inline-start: 0; }
.tm-kpis { container-type: inline-size; }
@container (max-width: 380px) { .tm-kpi .val { font-size: 1.45rem; } .tm-kpi { padding-inline: .9rem; } }
.tm-kpis.vertical { grid-template-columns: 1fr; }
.tm-kpis.vertical .tm-kpi { border-inline-start: 0; border-top: 1px solid var(--tm-line-soft); }
.tm-kpis.vertical .tm-kpi:first-child { border-top: 0; }
@media (max-width: 640px) {
  .tm-kpis { grid-template-columns: 1fr 1fr; }
  .tm-kpi:nth-child(odd) { border-inline-start: 0; }
  .tm-kpi:nth-child(n+3) { border-top: 1px solid var(--tm-line-soft); }
  .tm-kpi .val { font-size: 1.6rem; }
}

/* العدّ إلى القيمة: عدّاد CSS يتحرك من الصفر، والقيمة الحقيقية مكتوبة لقارئ الشاشة */
@property --tm-n { syntax: "<integer>"; inherits: false; initial-value: 0; }
@property --tm-f { syntax: "<integer>"; inherits: false; initial-value: 0; }
.tm-count { --tm-n: var(--to); --tm-f: var(--tof, 0); counter-reset: tmn var(--tm-n) tmf var(--tm-f);
  animation: tm-count 1s var(--tm-ease-out) .15s both; }
.tm-count::after { content: counter(tmn); content: counter(tmn) / ""; }
.tm-count.dec::after { content: counter(tmn) "." counter(tmf); content: counter(tmn) "." counter(tmf) / ""; }
.tm-sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
@keyframes tm-count { from { --tm-n: 0; --tm-f: 0; } }

/* ------------------------------------------------ إطار الكاميرا: صورة من المقطع في إطار أسفلتي */
.tm-cam { background: var(--tm-asphalt); border-radius: 8px; padding: 6px; box-shadow: 0 1px 0 rgba(0,0,0,.25); margin-bottom: 1.5rem; }
.tm-cam .scr { position: relative; border-radius: 4px; overflow: hidden; aspect-ratio: 16 / 9; background: #151A1E; }
.tm-cam .scr img { display: block; width: 100%; height: 100%; object-fit: cover; }
.tm-cam .tag { position: absolute; top: .6rem; inset-inline-start: .6rem; display: inline-flex; align-items: center; gap: .4rem;
  background: rgba(20,24,27,.78); color: #fff; font-size: var(--tm-fs-xs); padding: .2rem .55rem; border-radius: 3px; }
.tm-cam .tag i { width: 7px; height: 7px; border-radius: 50%; background: #9AA39B; }
.tm-cam .tag.live i { background: #FF4B5C; animation: tm-pulse 1.4s ease-in-out infinite; }
@keyframes tm-pulse { 50% { opacity: .25; } }
.tm-cam .cap { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; flex-wrap: wrap; padding: .7rem .6rem .45rem; }
.tm-cam .cap b { color: #fff; font-weight: 600; font-size: var(--tm-fs-md); }
.tm-cam .cap span { color: #AEB5AD; font-size: var(--tm-fs-xs); }

/* شريط البث فوق الإطار أثناء التحليل */
.tm-livebar { display: flex; align-items: center; gap: .6rem; background: var(--tm-asphalt); color: #fff;
  border-radius: 6px 6px 0 0; padding: .55rem .8rem; margin-bottom: -6px; font-size: var(--tm-fs-sm); }
.tm-livebar i { width: 8px; height: 8px; border-radius: 50%; background: #9AA39B; flex: none; }
.tm-livebar.live i { background: #FF4B5C; animation: tm-pulse 1.4s ease-in-out infinite; }
.tm-livebar span { color: #AEB5AD; margin-inline-start: auto; font-size: var(--tm-fs-xs); }
.tm-shot { display: block; width: 100%; border-radius: 4px; margin-bottom: .5rem; }

/* المقطع التجريبي: صورة مصغّرة ووصف ومواصفات */
.tm-sample { max-width: 820px; display: grid; grid-template-columns: 220px 1fr; gap: 1.1rem; align-items: center;
  background: var(--tm-plate); border: 1px solid var(--tm-line); border-radius: 6px; padding: .75rem; box-shadow: var(--tm-shadow); }
.tm-sample img { width: 100%; aspect-ratio: 16 / 9; object-fit: cover; border-radius: 4px; display: block; background: var(--tm-asphalt); }
.tm-sample b { display: block; font-size: var(--tm-fs-lg); font-weight: 600; color: var(--tm-ink); line-height: 1.3; }
.tm-sample p { margin: .2rem 0 .6rem; color: var(--tm-muted); font-size: var(--tm-fs-sm); }
.tm-sample dl { display: flex; gap: 1.5rem; margin: 0; flex-wrap: wrap; }
.tm-sample dt { color: var(--tm-muted); font-size: var(--tm-fs-xs); }
.tm-sample dd { direction: rtl; margin: 0; font-weight: 550; color: var(--tm-ink); unicode-bidi: isolate; font-variant-numeric: tabular-nums; }
@media (max-width: 640px) { .tm-sample { grid-template-columns: 1fr; } }

/* خطوات التحليل: تسلسل حقيقي، فالأرقام لها معنى */
.tm-step { display: flex; align-items: center; gap: .7rem; margin: 1.75rem 0 .7rem; }
.tm-step:first-child { margin-top: 0; }
.tm-step i { font-style: normal; width: 1.7rem; height: 1.7rem; flex: none; display: grid; place-items: center; border-radius: 50%;
  background: var(--tm-asphalt); color: var(--tm-yellow); font-weight: 600; font-size: var(--tm-fs-sm); }
.tm-step b { font-size: var(--tm-fs-lg); font-weight: 600; color: var(--tm-ink); }

/* حالة فارغة: حاجز أعمال طرق */
.tm-empty {
  border: 1px solid var(--tm-line); border-radius: 6px; background: var(--tm-plate);
  padding: 1.1rem 1.25rem 1.15rem; position: relative; overflow: hidden; max-width: 640px; margin: .5rem 0 1rem;
}
.tm-empty::before {
  content: ""; display: block; height: 8px; margin: -1.1rem -1.25rem 1rem;
  background: repeating-linear-gradient(-45deg, var(--tm-yellow) 0 12px, var(--tm-asphalt) 12px 24px);
}
.tm-empty b { display: block; font-size: 1.05rem; font-weight: 600; margin-bottom: .2rem; }
.tm-empty span { color: var(--tm-muted); }

/* عناوين الأقسام */
.tm-section { font-size: var(--tm-fs-lg); font-weight: 600; margin: 2.25rem 0 .9rem; color: var(--tm-ink); line-height: 1.3; }
.tm-section small { font-size: var(--tm-fs-sm); font-weight: 400; color: var(--tm-muted); margin-inline-start: .5rem; }

/* ------------------------------------------------ بطاقات اللقطات (المسرعة والحفر) */
.tm-case { padding: .1rem 0 .55rem; }
.tm-case img.tm-thumb, .tm-thumb { display: block; width: 100%; aspect-ratio: 4 / 3; object-fit: cover !important; border-radius: 4px; background: var(--tm-asphalt); }
.tm-thumb.none { display: flex; align-items: center; justify-content: center; color: #9AA29A; font-size: var(--tm-fs-sm);
  background: repeating-linear-gradient(-45deg, #283036 0 10px, #2C343A 10px 20px); }
.tm-case .conf, .tm-case .spd { display: block; font-weight: 650; font-size: 1.45rem; line-height: 1.2; margin-top: .6rem; white-space: nowrap; }
.tm-case .conf { color: var(--tm-hazard); }
.tm-case .spd { color: var(--tm-red); }
.tm-case .conf small, .tm-case .spd small { font-size: var(--tm-fs-xs); font-weight: 400; color: var(--tm-muted); margin-inline-start: .3rem; }
.tm-case .chip-row { display: block; margin-top: .4rem; }
.tm-case .gauge { display: block; height: 4px; background: var(--tm-line); border-radius: 2px; margin: .45rem 0 .45rem; overflow: hidden; }
.tm-case .gauge i { display: block; height: 100%; background: var(--tm-hazard); transform-origin: right; animation: tm-gauge .6s var(--tm-ease-out) .2s both; }
.tm-case.speeding .gauge i { background: var(--tm-red); }
@keyframes tm-gauge { from { transform: scaleX(0); } }
.tm-case.rejected .conf { color: var(--tm-muted); }
.tm-case.rejected .gauge i { background: var(--tm-muted); }
.tm-case.rejected img.tm-thumb { filter: grayscale(1) opacity(.6); }
.tm-case.confirmed .conf { color: var(--tm-green); }
.tm-case.confirmed .gauge i { background: var(--tm-green); }
.tm-case .meta { display: block; color: var(--tm-muted); font-size: var(--tm-fs-sm); line-height: 1.55; }

/* حالة المراجعة */
.tm-chip { display: inline-block; font-size: var(--tm-fs-xs); line-height: 1.5; padding: .05rem .6rem; border-radius: 3px; border: 1px solid; white-space: nowrap; }
.tm-chip.pending { color: var(--tm-hazard); border-color: var(--tm-hazard); background: rgba(180,83,10,.08); }
.tm-chip.confirmed, .tm-chip.ready { color: var(--tm-green); border-color: var(--tm-green); background: rgba(0,112,74,.08); }
.tm-chip.rejected, .tm-chip.missing { color: var(--tm-muted); border-color: var(--tm-line); background: rgba(95,104,111,.08); }

/* بطاقة الموديل: لوحة مواصفات بحافة برتقالية */
.tm-model { background: var(--tm-plate); border: 1px solid var(--tm-line); border-top: 4px solid var(--tm-hazard);
  border-radius: 6px; margin: 0 0 1.5rem; overflow: hidden; box-shadow: var(--tm-shadow); }
.tm-model.off { border-top-color: var(--tm-muted); }
.tm-model .hd { display: flex; align-items: center; justify-content: space-between; gap: .75rem; flex-wrap: wrap;
  padding: .85rem 1.15rem .15rem; }
.tm-model .hd b { font-size: 1.1rem; font-weight: 600; direction: ltr; unicode-bidi: isolate; }
.tm-model .meta { color: var(--tm-muted); font-size: var(--tm-fs-sm); padding: 0 1.15rem .8rem; line-height: 1.6; }
.tm-model .note { color: var(--tm-ink); padding: 0 1.15rem 1rem; font-size: .92rem; }
.tm-specs { display: grid; grid-template-columns: repeat(auto-fit, minmax(96px, 1fr)); border-top: 1px solid var(--tm-line-soft); }
.tm-spec { padding: .7rem 1.15rem .8rem; border-inline-start: 1px solid var(--tm-line-soft); border-top: 1px solid var(--tm-line-soft); margin-top: -1px; }
.tm-spec:first-child { border-inline-start: 0; }
.tm-spec .lbl { display: block; color: var(--tm-muted); font-size: var(--tm-fs-xs); }
.tm-spec .val { display: block; font-size: 1.4rem; font-weight: 600; color: var(--tm-ink); margin-top: .1rem; text-align: right; }
.tm-spec .val small { font-size: var(--tm-fs-xs); font-weight: 400; color: var(--tm-muted); margin-inline-start: .15rem; }
@media (max-width: 640px) { .tm-spec:nth-child(odd) { border-inline-start: 0; } .tm-spec:nth-child(n+3) { border-top: 1px solid var(--tm-line-soft); } }

/* جدول المقارنة: صف لكل مقياس، والفرق ملوّن حسب ما إذا كان التغير جيدًا */
.tm-compare { width: 100%; border-collapse: separate; border-spacing: 0; background: var(--tm-plate);
  border: 1px solid var(--tm-line); border-radius: 6px; overflow: hidden; margin: .5rem 0 1.5rem; box-shadow: var(--tm-shadow); }
.tm-compare th, .tm-compare td { padding: .8rem 1.1rem; text-align: right; border-top: 1px solid var(--tm-line-soft); }
.tm-compare thead th { border-top: 0; font-size: var(--tm-fs-sm); font-weight: 500; color: var(--tm-muted); background: #EFF1EC; }
.tm-compare thead th .sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-inline-end: .45rem; vertical-align: -1px; }
.tm-compare tbody th { font-weight: 500; color: var(--tm-ink-2); font-size: var(--tm-fs-sm); }
.tm-compare td { font-size: 1.25rem; font-weight: 600; color: var(--tm-ink); }
.tm-compare td.d { font-size: var(--tm-fs-sm); font-weight: 550; }
.tm-compare td.d.good { color: var(--tm-green); }
.tm-compare td.d.bad { color: var(--tm-red); }
.tm-compare td.d.flat { color: var(--tm-muted); }

/* ------------------------------------------------ عناصر Streamlit */
.stButton > button, .stDownloadButton > button { font-weight: 550; transition: background-color .15s var(--tm-ease), border-color .15s var(--tm-ease), transform .1s var(--tm-ease); }
.stButton > button:active, .stDownloadButton > button:active { transform: translateY(1px); }
.stButton > button[kind="primary"]:hover { background: var(--tm-green-dark); border-color: var(--tm-green-dark); }
button:focus-visible { outline: 2px solid var(--tm-yellow) !important; outline-offset: 2px; }
[data-testid="stProgress"] [role="progressbar"] > div > div > div { background-color: var(--tm-green); }
[data-testid="stImage"] img { border-radius: 4px; }
[data-testid="stExpander"] details { background: var(--tm-plate); border-color: var(--tm-line); }
[data-testid="stMetric"] { background: var(--tm-plate); border: 1px solid var(--tm-line); border-radius: 6px; padding: .8rem 1rem; }
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 1.5rem; }
[data-testid="stTabs"] [data-baseweb="tab"] p { font-size: var(--tm-fs-md); }
[data-testid="stPlotlyChart"] { background: var(--tm-plate); border: 1px solid var(--tm-line-soft); border-radius: 6px; overflow: hidden; }
[data-testid="stDataFrame"] { border-radius: 6px; }

@media (prefers-reduced-motion: reduce) {
  .tm-road, .tm-road.running, .tm-count, .tm-case .gauge i, .tm-cam .tag.live i, .tm-livebar.live i { animation: none !important; }
  section[data-testid="stSidebar"] [data-testid="stRadioOption"], .stButton > button { transition: none; }
}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)
    _register_plotly_template()


def _register_plotly_template():
    axis = dict(automargin=True, gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED),
                title=dict(font=dict(color=MUTED, size=13)), showline=False)
    pio.templates["road"] = go.layout.Template(layout=dict(
        font=dict(family=FONT, color=INK, size=13),
        colorway=SERIES,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        title=dict(x=1, xanchor="right", xref="paper", font=dict(size=16, color=INK)),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, xanchor="left", title=dict(text="")),
        margin=dict(l=16, r=20, t=60, b=16),
        xaxis=dict(axis, showgrid=False), yaxis=axis,
        hoverlabel=dict(font=dict(family=FONT), bgcolor="#fff", bordercolor=GRID),
        bargap=0.35, barcornerradius=3,
        piecolorway=SERIES,
        uniformtext=dict(minsize=11, mode="hide"),
    ), data=dict(pie=[go.Pie(insidetextorientation="horizontal", textposition="inside", textfont=dict(color="#fff"),
                              marker=dict(line=dict(color="#F7F8F5", width=2)))]))
    pio.templates.default = "road"


def chart(fig, container=st, height=340):
    fig.update_layout(height=height)
    container.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def short(text, limit=24):
    text = str(text)
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _esc(value):
    return html.escape(str(value))


def sidebar_brand():
    st.sidebar.markdown(
        f'<div class="tm-brand">{LOGO_SVG}<div><b>المراقبة المرورية</b><span>تحليل كاميرات الطرق</span></div></div>',
        unsafe_allow_html=True,
    )


def sidebar_status(rows):
    """rows: (العنوان، القيمة، يعمل؟). يظهر أسفل التنقل ليعرف المشغّل حالة النظام دون فتح صفحة."""
    cells = "".join(f'<div><span><i class="{"on" if ok else ""}"></i>{_esc(label)}</span><b>{_esc(value)}</b></div>'
                    for label, value, ok in rows)
    st.sidebar.markdown(f'<div class="tm-status">{cells}</div>', unsafe_allow_html=True)


def road_html(running=False):
    return f'<div class="tm-road{" running" if running else ""}" aria-hidden="true"></div>'


def page_header(title, note=None):
    note_html = f"<p>{_esc(note)}</p>" if note else ""
    st.markdown(f'<div class="tm-head"><h1>{_esc(title)}</h1>{note_html}{road_html()}</div>',
                unsafe_allow_html=True)


_INT_RE = re.compile(r"^\d+$")
_LATIN_RE = re.compile(r"^[^\u0600-\u06FF]+$")  # بلا حروف عربية: أرقام أو لاتينية تُعزل باتجاه LTR
_DEC_RE = re.compile(r"^(\d+)\.(\d)$")


def _value_html(value, animate):
    """القيمة نصًّا، أو عدّادًا يتحرك إليها إن كانت عددًا صحيحًا أو بمنزلة عشرية واحدة."""
    text = str(value)
    if animate and _INT_RE.match(text):
        return f'<span class="tm-num tm-count" style="--to:{int(text)}"><span class="tm-sr">{text}</span></span>'
    match = _DEC_RE.match(text) if animate else None
    if match:
        return (f'<span class="tm-num tm-count dec" style="--to:{int(match[1])};--tof:{int(match[2])}">'
                f'<span class="tm-sr">{text}</span></span>')
    return f'<span class="tm-num">{_esc(text)}</span>'


def _kpi_cell(label, value, unit, tone, animate, extra=""):
    unit_html = f"<small>{_esc(unit)}</small>" if unit else ""
    hot = " hot" if tone == "alert" and str(value) not in ("0", "—") else ""
    return (f'<div class="tm-kpi {tone or ""}{extra}"><span class="lbl">{_esc(label)}</span>'
            f'<span class="val{hot}">{_value_html(value, animate)}{unit_html}</span></div>')


def kpis_html(items, animate=False, layout=""):
    """items: قائمة (العنوان، القيمة، الوحدة، النوع) والنوع أحد count/speed/alert/go/hazard/None."""
    cells = "".join(_kpi_cell(*item, animate) for item in items)
    return f'<div class="tm-kpis {layout}">{cells}</div>'


def kpis(items, container=st, animate=True, layout=""):
    container.markdown(kpis_html(items, animate, layout), unsafe_allow_html=True)


def empty(title, hint, container=st):
    container.markdown(f'<div class="tm-empty"><b>{_esc(title)}</b><span>{_esc(hint)}</span></div>',
                       unsafe_allow_html=True)


def section(title, note=None, container=st):
    note_html = f"<small>{_esc(note)}</small>" if note else ""
    container.markdown(f'<div class="tm-section">{_esc(title)}{note_html}</div>', unsafe_allow_html=True)


def step(number, title):
    st.markdown(f'<div class="tm-step"><i class="tm-num">{number}</i><b>{_esc(title)}</b></div>',
                unsafe_allow_html=True)


def chip(kind, text=None):
    """علامة حالة: pending/confirmed/rejected للمراجعة، و ready/missing للموديل."""
    return f'<span class="tm-chip {kind}">{_esc(text or STATUS_AR.get(kind, kind))}</span>'


# ---------------------------------------------------------------- الصور
def encode_jpeg(image, width=960, quality=82):
    """صورة BGR إلى base64 بعرض أقصاه width."""
    if image is None:
        return None
    h, w = image.shape[:2]
    if w > width:
        image = cv2.resize(image, (width, max(int(h * width / w), 1)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode() if ok else None


@st.cache_data(show_spinner=False, max_entries=256)
def _thumb_b64(path, mtime):
    """لقطة مصغّرة (عرض 360 بكسل) لتُدمج في البطاقة؛ mtime يجدّد الذاكرة عند تغيّر الملف."""
    return encode_jpeg(cv2.imread(path), width=360)


def thumb_html(path):
    """صورة بنسبة 4:3 موحّدة الحجم، أو مربع إسفلتي إن لم تتوفر اللقطة."""
    p = Path(path) if isinstance(path, str) and path else None
    data = _thumb_b64(str(p), p.stat().st_mtime) if p and p.exists() else None
    if data is None:
        return '<div class="tm-thumb none">لا توجد لقطة</div>'
    return f'<img class="tm-thumb" alt="" src="data:image/jpeg;base64,{data}">'


def camera_html(image_b64, title, meta=None, tag="تسجيل", live=False):
    img = f'<img alt="" src="data:image/jpeg;base64,{image_b64}">' if image_b64 else ""
    meta_html = f"<span>{meta}</span>" if meta else ""
    return (f'<div class="tm-cam"><div class="scr">{img}<span class="tag{" live" if live else ""}"><i></i>{_esc(tag)}</span></div>'
            f'<div class="cap"><b>{_esc(title)}</b>{meta_html}</div></div>')


def camera(image_b64, title, meta=None, container=st):
    """meta يُمرَّر HTML جاهزًا (قد يحوي أرقامًا معزولة الاتجاه)، فلا يُهرَّب هنا."""
    container.markdown(camera_html(image_b64, title, meta), unsafe_allow_html=True)


def livebar_html(title, live=True):
    state = "مباشر" if live else "اكتمل"
    return (f'<div class="tm-livebar{" live" if live else ""}"><i></i><b>{_esc(state)}</b>'
            f'<span>{_esc(title)}</span></div>')


def image(image_b64, container=st):
    if image_b64:
        container.markdown(f'<img class="tm-shot" alt="" src="data:image/jpeg;base64,{image_b64}">',
                           unsafe_allow_html=True)


def sample_card(image_b64, title, scene, specs):
    """specs: قائمة (العنوان، القيمة)."""
    img = f'<img alt="" src="data:image/jpeg;base64,{image_b64}">' if image_b64 else '<div class="tm-thumb none"></div>'
    dl = "".join(f'<div><dt>{_esc(k)}</dt><dd>{_value_html(v, False) if _LATIN_RE.match(str(v)) else _esc(v)}</dd></div>'
                 for k, v in specs)
    st.markdown(f'<div class="tm-sample">{img}<div><b>{_esc(title)}</b><p>{_esc(scene)}</p><dl>{dl}</dl></div></div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------- الموديل
def _spec(label, value, unit, hint):
    return (f'<div class="tm-spec" title="{_esc(hint)}"><span class="lbl">{_esc(label)}</span>'
            f'<span class="val"><span class="tm-num">{_esc(value)}</span><small>{_esc(unit)}</small></span></div>')


def model_card(info):
    """بطاقة موديل الحفر: اسمه وحالته وقياسات تدريبه. info من model_info.pothole_model_info."""
    if not info["exists"]:
        st.markdown(
            f'<div class="tm-model off"><div class="hd"><b>{_esc(info["name"])}</b>{chip("missing", "غير موجود")}</div>'
            '<div class="note">الملف غير موجود في مجلد المشروع. درّب موديلًا بالأمر train_potholes.py '
            'أو ضع ملفه هنا، ثم اختره من صفحة الإعدادات.</div></div>', unsafe_allow_html=True)
        return

    meta = info.get("meta")
    parts = [f'{info["size_mb"]:.0f} ميجابايت', f'حُدِّث <span class="tm-num">{_esc(info["modified"])}</span>']
    if meta:
        images = meta.get("images") or {}
        if images.get("train"):
            parts.append(f'دُرّب على {images["train"]} صورة وتحقّق على {images.get("val", 0)}')
        if meta.get("base_model"):
            parts.append(f'الأساس <span class="tm-num">{_esc(meta["base_model"])}</span>')
    specs = ""
    if meta:
        specs = '<div class="tm-specs">' + "".join([
            _spec("الدقة", f'{meta["precision"] * 100:.0f}', "%", "من كل 100 حفرة يعلنها الموديل، كم منها حقيقية"),
            _spec("الاستدعاء", f'{meta["recall"] * 100:.0f}', "%", "من كل 100 حفرة حقيقية، كم منها يجدها الموديل"),
            _spec("mAP50", f'{meta["map50"] * 100:.0f}', "%", "متوسط الدقة عند تداخل 50% مع الصندوق الصحيح"),
            _spec("mAP50-95", f'{meta["map5095"] * 100:.0f}', "%", "مقياس أصرم يشترط ضبط حدود الحفرة بدقة"),
        ]) + "</div>"
    else:
        parts.append("لا توجد قياسات تدريب لهذا الموديل")
    st.markdown(
        f'<div class="tm-model"><div class="hd"><b>{_esc(info["name"])}</b>{chip("ready", "جاهز")}</div>'
        f'<div class="meta">{"، ".join(parts)}</div>{specs}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- البطاقات
def pothole_case(confidence, time_sec, video_id, status, image_path=None):
    """بطاقة حفرة: اللقطة ونسبة الثقة ومقياسها، والحالة تظهر بعد المراجعة فقط."""
    pct = max(0.0, min(confidence, 1.0)) * 100
    chip_html = f'<span class="chip-row">{chip(status)}</span>' if status != "pending" else ""
    st.markdown(
        f'<div class="tm-case {status}">{thumb_html(image_path)}'
        f'<span class="conf"><span class="tm-num">{pct:.0f}</span><small>% ثقة</small></span>'
        f'<span class="gauge" aria-hidden="true"><i style="width:{pct:.0f}%"></i></span>'
        f'<span class="meta">الفيديو #{video_id}، الثانية {time_sec:.0f}</span>{chip_html}</div>',
        unsafe_allow_html=True)


def speeding_case(speed, limit, type_name, video_id, time_sec, image_path=None, plate=None):
    """بطاقة مخالفة: اللقطة والسرعة، ومقياس يبيّن مقدار التجاوز حتى ضعف الحد."""
    over = max(0.0, min((speed - limit) / max(limit, 1), 1.0)) * 100
    plate_html = f"، اللوحة {_esc(plate)}" if plate else ""
    st.markdown(
        f'<div class="tm-case speeding">{thumb_html(image_path)}'
        f'<span class="spd"><span class="tm-num">{speed:.0f}</span><small>كم/س، فوق الحد بـ {speed - limit:.0f}</small></span>'
        f'<span class="gauge" aria-hidden="true"><i style="width:{max(over, 4):.0f}%"></i></span>'
        f'<span class="meta">{_esc(type_name)}، الفيديو #{video_id}، الثانية {time_sec:.0f}{plate_html}</span></div>',
        unsafe_allow_html=True)


def compare_table(rows):
    """rows: (المقياس، قيمة A، قيمة B، الفرق نصًّا، الحكم good/bad/flat/None)."""
    body = "".join(
        f'<tr><th scope="row">{_esc(name)}</th><td><span class="tm-num">{_esc(a)}</span></td>'
        f'<td><span class="tm-num">{_esc(b)}</span></td><td class="d {verdict or ""}"><span class="tm-num">{_esc(delta)}</span></td></tr>'
        for name, a, b, delta, verdict in rows)
    head = (f'<thead><tr><th>المقياس</th><th><i class="sw" style="background:{VIDEO_COLORS["A"]}"></i>الفيديو A</th>'
            f'<th><i class="sw" style="background:{VIDEO_COLORS["B"]}"></i>الفيديو B</th><th>من A إلى B</th></tr></thead>')
    st.markdown(f'<table class="tm-compare">{head}<tbody>{body}</tbody></table>', unsafe_allow_html=True)
