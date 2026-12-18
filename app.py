from __future__ import annotations

import datetime as dt
import hashlib
import io
import os
import tempfile
import threading
import time
from urllib.request import urlopen
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import boxes_to_drawing, st_canvas


st.set_page_config(page_title="Sentinel-Z", page_icon="◉", layout="wide", initial_sidebar_state="collapsed")
MODEL_INFERENCE_LOCK = threading.Lock()

CSS = """
<style>
:root { --ink:#1d1d1f; --muted:#6e6e73; --tertiary:#86868b; --line:#d2d2d7; --blue:#0071e3;
        --paper:#fff; --soft:#f5f5f7; --surface:#fff; --text-color:#1d1d1f; --background-color:#fff;
        --secondary-background-color:#f5f5f7; --primary-color:#0071e3; }
html, body, [class*="css"] { font-family:-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif; color:var(--ink); }
.stApp, [data-testid="stAppViewContainer"] { background:var(--paper)!important; color:var(--ink)!important; }
[data-testid="stHeader"] { background:rgba(255,255,255,.94); }
[data-testid="stMainBlockContainer"] { max-width:1440px; padding-top:1.2rem; }
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp p,.stApp label,.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stWidgetLabel"],.stApp [data-testid="stCaptionContainer"] { color:var(--ink)!important; }
.stApp .hero p,.stApp .section-note,.stApp .eyebrow,.stApp .brand-sub,.stApp .metric-label,
.stApp .metric-note,.stApp [data-testid="stCaptionContainer"] { color:var(--muted)!important; }
.topbar {display:flex;align-items:center;gap:10px;}
.brand { display:flex; align-items:center; gap:10px; padding:2px 4px; white-space:nowrap; }
.brand-mark { width:34px;height:34px;border:1px solid #c8d9ea;border-radius:11px;display:grid;place-items:center;font-size:15px;color:#005bb8;background:#f0f6fc; }
.brand-name { font-size:15px;font-weight:680;letter-spacing:.035em;color:#1d1d1f; }
.brand-sub { color:var(--muted);font-size:10px;margin-top:2px;letter-spacing:.07em;text-transform:uppercase; }
[data-testid="stRadio"] [role="radiogroup"] {gap:4px;}
[data-testid="stRadio"] label {border-radius:20px!important;padding:7px 13px!important;color:#515154!important;}
[data-testid="stRadio"] label:hover {background:#f5f5f7!important;}
[data-testid="stRadio"] label[data-checked="true"] {background:#f0f6fc!important;color:#005bb8!important;}
.eyebrow { color:#6e6e73;font-size:11px;letter-spacing:.11em;margin-bottom:13px;text-transform:uppercase; }
.hero { padding:30px 0 24px; }
.hero h1 { font-size:clamp(34px,4.2vw,58px);line-height:1.04;letter-spacing:-2.2px;font-weight:680;margin:0 0 14px;color:#1d1d1f!important; }
.hero p { color:#6e6e73!important;font-size:17px;line-height:1.55;max-width:760px;margin:0; }
.metric { background:#fff;border:1px solid #e2e2e7;border-radius:18px;padding:20px 22px;min-height:116px; }
.metric-label { font-size:12px;color:#6e6e73!important;margin-bottom:15px;letter-spacing:.01em; }
.metric-value { font-size:32px;line-height:1;font-weight:650;letter-spacing:-1px;font-variant-numeric:tabular-nums;color:#1d1d1f; }
.metric-note { color:#86868b!important;font-size:12px;margin-top:10px; }
.section-title {font-weight:650;font-size:20px;letter-spacing:-.35px;margin:0 0 5px;color:#1d1d1f;}
.section-note {color:#6e6e73!important;font-size:14px;margin:0 0 17px;}
.surface {background:#f5f5f7;border:1px solid #e5e5ea;border-radius:18px;padding:22px;}
.session-banner {display:flex;align-items:center;gap:10px;background:#f5f5f7;border:1px solid #e5e5ea;border-radius:12px;padding:11px 15px;margin:0 0 18px;color:#424245;}
.session-banner strong {font-size:11px;letter-spacing:.08em;color:#38744a;}
.session-banner span:last-child {color:#6e6e73;font-size:13px;}
.run-summary {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;background:#f5f5f7;border:1px solid #e5e5ea;border-radius:14px;padding:16px;margin:12px 0;}
.run-summary div {display:flex;flex-direction:column;gap:7px;}
.run-summary span,.empty-kicker {font-size:10px;letter-spacing:.09em;color:#6e6e73;}
.run-summary strong {font-size:17px;font-weight:620;color:#1d1d1f;}
.empty-panel {background:#f5f5f7;border:1px solid #e5e5ea;border-radius:18px;padding:28px;min-height:180px;}
.empty-title {font-size:23px;font-weight:640;letter-spacing:-.4px;color:#1d1d1f;margin:10px 0 7px;}
.empty-panel p {max-width:560px;color:#6e6e73!important;line-height:1.55;}
.method-note {background:#f5f5f7;border:1px solid #e5e5ea;border-radius:14px;padding:17px 20px;margin-top:18px;color:#515154;line-height:1.6;}
.method-note strong {color:#1d1d1f;}
.status-dot {display:inline-block;width:8px;height:8px;border-radius:99px;background:#16803c;margin-right:8px;}
.mono {font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-variant-numeric:tabular-nums;}
div.stButton > button, [data-testid="stDownloadButton"] button {background:#fff!important;color:#1d1d1f!important;border:1px solid #d2d2d7!important;border-radius:22px;min-height:42px;font-weight:560;}
div.stButton > button[kind="primary"] {background:#0071e3!important;color:#fff!important;border:1px solid #0071e3!important;border-radius:22px;min-height:44px;font-weight:620;}
div.stButton > button:hover, [data-testid="stDownloadButton"] button:hover {background:#f5f5f7!important;border-color:#a1a1a6!important;color:#1d1d1f!important;}
div.stButton > button[kind="primary"]:hover {background:#0066cc!important;border-color:#0066cc!important;color:#fff!important;}
[data-testid="stMetric"] {background:#fff;border:1px solid #e2e2e7;border-radius:14px;padding:18px 20px;}
[data-testid="stMetricLabel"], [data-testid="stMetricValue"] {color:#1d1d1f!important;}
[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;letter-spacing:-.5px;}
div[data-testid="stExpander"] {background:#fff;border:1px solid #e2e2e7;border-radius:12px;}
div[data-testid="stFileUploader"] section {border:1px dashed #b8b8bd;border-radius:14px;background:#fafafa;color:#1d1d1f!important;}
[data-testid="stFileUploader"] * {color:#424245!important;}
[data-testid="stFileUploader"] button {background:#fff!important;color:#1d1d1f!important;border:1px solid #d2d2d7!important;}
[data-testid="stFileUploader"] small,[data-testid="stFileUploader"] span {color:#6e6e73!important;}
input,textarea,[data-baseweb="select"]>div,[data-baseweb="input"]>div {background:#fff!important;color:#1d1d1f!important;border-color:#c7c7cc!important;}
input::placeholder,textarea::placeholder {color:#86868b!important;opacity:1!important;}
div[data-testid="stAlert"] {border-radius:12px!important;border:1px solid #b9d8f5!important;background:#eef6ff!important;color:#1d1d1f!important;}
div[data-testid="stAlert"] > div {background:transparent!important;color:#1d1d1f!important;}
div[data-testid="stAlert"] *, div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] *,
div[data-testid="stAlert"] p,div[data-testid="stAlert"] li,div[data-testid="stAlert"] span,
div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {color:#1d1d1f!important;opacity:1!important;}
div[data-testid="stAlert"] svg {fill:#245b8f!important;color:#245b8f!important;}
.notice-panel {background:#eef6ff;border:1px solid #b9d8f5;border-radius:14px;padding:17px 20px;color:#1d1d1f;line-height:1.55;}
.notice-panel * {color:#1d1d1f!important;}
.login-visual {position:relative;overflow:hidden;min-height:690px;height:calc(100vh - 150px);max-height:860px;border-radius:30px;padding:34px 38px;color:white;background:radial-gradient(ellipse at 78% 18%,rgba(32,191,255,.55),transparent 29%),radial-gradient(ellipse at 12% 85%,rgba(102,65,255,.52),transparent 32%),linear-gradient(145deg,#07152e 0%,#10275b 48%,#152047 100%);box-shadow:0 24px 70px rgba(17,40,90,.22);}
.login-visual:before {content:"";position:absolute;inset:0;background-image:linear-gradient(rgba(255,255,255,.035) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.035) 1px,transparent 1px);background-size:40px 40px;mask-image:linear-gradient(135deg,black,transparent 78%);pointer-events:none;}
.login-brand {position:relative;display:flex;align-items:center;gap:11px;font-weight:650;letter-spacing:.02em;color:#fff;}
.login-brand-mark {width:38px;height:38px;border:1px solid rgba(255,255,255,.34);border-radius:13px;background:rgba(255,255,255,.12);display:grid;place-items:center;backdrop-filter:blur(10px);}
.login-visual-copy {position:relative;z-index:1;margin-top:58px;max-width:560px;padding-bottom:285px;}
.login-visual-copy span {font-size:11px;letter-spacing:.18em;color:#a9dcff;font-weight:650;}
.login-title {font-size:clamp(42px,3.8vw,58px);line-height:1.06;letter-spacing:-2.1px;font-weight:680;margin:19px 0 16px;color:#fff;}
.login-visual-copy p {font-size:16px;line-height:1.6;color:rgba(241,247,255,.82)!important;max-width:460px;margin:0;}
.signal-art {position:absolute;width:48%;max-width:430px;max-height:270px;height:auto;right:5%;bottom:12%;filter:drop-shadow(0 24px 48px rgba(0,0,0,.25));}
.login-visual-foot {position:absolute;left:38px;bottom:28px;color:rgba(241,247,255,.58);font-size:11px;letter-spacing:.08em;text-transform:uppercase;}
.st-key-login-card {max-width:490px;margin:0 auto;background:#fff;border:1px solid #e2e2e7;border-radius:26px;padding:34px 34px;box-shadow:0 22px 70px rgba(29,29,31,.09);}
.login-card-title {font-size:28px;font-weight:670;letter-spacing:-.8px;margin:0 0 4px;color:#1d1d1f;}
.login-card-copy {font-size:14px;color:#6e6e73;line-height:1.55;margin-bottom:20px;}
.login-foot {text-align:center;color:#6e6e73;font-size:12px;line-height:1.55;max-width:440px;margin:18px auto 0;}
.login-actions button {transition:transform .18s ease,box-shadow .18s ease,background .18s ease!important;}
.login-actions button:hover {transform:translateY(-2px);box-shadow:0 9px 22px rgba(0,95,190,.16)!important;}
.page-hero {position:relative;isolation:isolate;overflow:hidden;display:flex;align-items:center;min-height:250px;margin:0 0 26px;padding:32px 42px;border-radius:26px;color:#fff;background:radial-gradient(ellipse at 82% 20%,rgba(32,191,255,.48),transparent 28%),radial-gradient(ellipse at 10% 105%,rgba(99,68,255,.54),transparent 34%),linear-gradient(125deg,#07152e 0%,#10275b 56%,#17224a 100%);box-shadow:0 18px 46px rgba(17,40,90,.14);}
.page-hero:before {content:"";position:absolute;z-index:0;inset:0;background-image:linear-gradient(rgba(255,255,255,.04) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.04) 1px,transparent 1px);background-size:34px 34px;mask-image:linear-gradient(110deg,black,transparent 82%);pointer-events:none;}
.page-hero-copy {position:relative;z-index:2;max-width:720px;}
.page-hero .eyebrow {margin:0 0 13px;color:#a9dcff!important;font-size:11px;letter-spacing:.17em;}
.page-hero h1 {margin:0 0 9px;color:#fff!important;font-size:clamp(32px,4vw,48px);line-height:1.04;letter-spacing:-1.7px;font-weight:680;}
.page-hero p {margin:0;max-width:670px;color:rgba(241,247,255,.82)!important;font-size:15px;line-height:1.55;}
.page-hero-art {position:absolute;z-index:1;right:5%;top:50%;width:205px;height:160px;transform:translateY(-50%);transition:transform .35s ease;}
.page-hero:hover .page-hero-art {transform:translateY(-50%) scale(1.045);}
.page-hero-art svg {width:100%;height:100%;filter:drop-shadow(0 14px 25px rgba(0,0,0,.18));}
div[data-testid="stDataFrame"],div[data-testid="stTable"] {border:1px solid #e2e2e7;border-radius:12px;overflow:hidden;}
button:focus-visible,input:focus-visible {outline:3px solid #80bfff!important;outline-offset:2px;}
@media (prefers-reduced-motion:no-preference) {
  button,[role="radio"],[role="checkbox"],[data-baseweb="switch"] {transition:transform .16s cubic-bezier(.2,.75,.25,1),box-shadow .2s ease,background-color .16s ease,border-color .16s ease!important;}
  button:active,[role="radio"]:active,[role="checkbox"]:active,[data-baseweb="switch"]:active {transform:scale(.975);box-shadow:0 0 0 4px rgba(0,113,227,.16)!important;}
}
@media (max-width:900px) { .login-visual {min-height:500px;height:auto;padding:26px;} .login-visual-copy {margin-top:42px;padding-bottom:250px;} .login-title {font-size:44px;} .signal-art {width:52%;max-width:360px;max-height:235px;right:3%;bottom:11%;} .login-visual-foot {left:26px;bottom:20px;} }
@media (max-width:760px) { [data-testid="stMainBlockContainer"] {padding:1rem 1rem 3rem;} .hero {padding-top:14px;} .hero h1 {font-size:35px;letter-spacing:-1.2px;} .metric {min-height:100px;padding:17px;} .metric-value {font-size:27px;} .run-summary {grid-template-columns:1fr;} .session-banner {align-items:flex-start;flex-wrap:wrap;} .login-visual {min-height:440px;height:auto;padding:24px;border-radius:23px;} .login-visual-copy {margin-top:36px;padding-bottom:225px;} .login-title {font-size:39px;letter-spacing:-1.5px;} .signal-art {width:62%;max-width:300px;max-height:205px;bottom:10%;right:2%;} .login-visual-foot {left:24px;bottom:18px;} .st-key-login-card {padding:26px 22px;margin-top:18px;} .page-hero {min-height:220px;padding:28px 25px;border-radius:22px;} .page-hero h1 {font-size:34px;letter-spacing:-1.1px;} .page-hero p {font-size:14px;max-width:78%;} .page-hero-art {right:-3%;width:145px;opacity:.7;} }
/* Phase 1: consistent focus, accessible navigation and compact workspaces. */
.stApp [data-testid="stMainBlockContainer"] {padding-top:1.15rem;}
.stApp [data-testid="stCaptionContainer"] p {color:#596579!important;}
.stApp [data-testid="stRadio"] label {border:1px solid transparent;border-radius:12px!important;padding:8px 11px!important;}
.stApp [data-testid="stRadio"] label:has(input:checked),
.stApp [data-testid="stRadio"] label[data-checked="true"] {background:#eaf3ff!important;border-color:#c7dcf9!important;color:#0754a4!important;}
.stApp [data-testid="stRadio"] label:has(input:checked) p,
.stApp [data-testid="stRadio"] label[data-checked="true"] p {color:#0754a4!important;font-weight:650;}
.stApp [data-testid="stRadio"] label:focus-within {outline:2px solid #4d9aff;outline-offset:2px;}
.stApp div[data-testid="stButton"] button[kind="primary"],
.stApp div[data-testid="stButton"] button[kind="primary"] * {color:#fff!important;}
.stApp div[data-testid="stButton"] button[kind="primary"]:hover,
.stApp div[data-testid="stButton"] button[kind="primary"]:hover * {color:#fff!important;}
.stApp [data-testid="stButton"] button:disabled {opacity:.48;}
.page-hero {min-height:190px;padding:27px 34px;margin-bottom:18px;border-radius:22px;}
.page-hero .eyebrow {margin-bottom:9px;}
.page-hero h1 {font-size:clamp(31px,3.6vw,44px);}
.page-hero-art {width:175px;height:135px;}
.workspace-heading {padding:12px 0 15px;margin:0 0 12px;border-bottom:1px solid #e1e7ee;}
.workspace-heading h1 {margin:0 0 7px;color:#10213a!important;font-weight:680;font-size:clamp(28px,3vw,37px);line-height:1.14;letter-spacing:-1px;}
.workspace-heading p {margin:0;color:#526175!important;font-size:15px;line-height:1.5;max-width:820px;}
.guest-note {padding:16px 17px;margin:0 0 12px;border:1px solid #c7dcf9;border-radius:14px;background:#eef5ff;color:#183857;line-height:1.55;}
.guest-note strong {display:block;font-size:14px;margin-bottom:5px;color:#102c51;}
.guest-note span {font-size:13px;color:#36536f;}
.login-foot {color:#526175;}
.login-visual {min-height:580px;height:auto;max-height:none;}
.login-visual-copy {padding-bottom:245px;margin-top:48px;}
.metric {min-height:106px;padding:18px 19px;}
.metric-label {margin-bottom:12px;color:#526175!important;}
.metric-note {color:#596579!important;}
.setup-steps {margin:5px 0 0;padding-left:21px;color:#46556a;line-height:1.7;font-size:14px;}
.setup-steps li {margin:4px 0;}
.empty-panel {min-height:auto;padding:20px 24px;}
.empty-title {font-size:20px;margin:0 0 8px;}
@media (max-width:1000px) {
  .page-hero-art {display:none;}
  .page-hero p {max-width:100%;}
  .stApp [data-testid="stRadio"] [role="radiogroup"] {flex-wrap:wrap;}
}
@media (max-width:760px) {
  .page-hero {min-height:auto;padding:22px 24px;margin-bottom:14px;}
  .workspace-heading {padding:7px 0 12px;margin-bottom:10px;}
  .workspace-heading h1 {font-size:29px;}
  .login-visual {min-height:440px;}
  .login-visual-copy {padding-bottom:190px;margin-top:30px;}
  .login-title {font-size:36px;}
  .stApp [data-testid="stRadio"] label {padding:6px 9px!important;}
}
/* Polished product navigation and operator workspace. No external scripts. */
:root { --navy:#13294d; --nav-text:#334862; --nav-muted:#596b80; --blue:#0071e3; }
.stApp [data-testid="stMainBlockContainer"] {padding-top:4.6rem;padding-bottom:3rem;}
.stApp [data-testid="stHeader"] {background:#ffffff!important;}
.stApp .brand {padding:0;gap:10px;align-items:center;}
.stApp .brand-mark {width:42px;height:42px;border-radius:12px;background:linear-gradient(145deg,#122949,#1c559a);color:#fff;border:none;font-size:20px;box-shadow:0 5px 14px #173c6d24;}
.stApp .brand-name {font-weight:750;letter-spacing:-.015em;font-size:19px;color:#13294d;}
.stApp .brand-sub {font-size:9px;letter-spacing:.11em;color:#536984!important;margin-top:3px;}
.st-key-product_nav {background:#f2f5f9;border:1px solid #dce3ed;padding:5px 7px;border-radius:14px;}
.st-key-product_nav [data-testid="stHorizontalBlock"] {gap:.28rem;}
.st-key-product_nav div[data-testid="stButton"] button {min-height:42px;padding:8px 7px;box-shadow:none!important;border-radius:10px!important;white-space:nowrap;gap:5px;}
.stApp .st-key-product_nav div[data-testid="stButton"] button[kind="secondary"] {border:1px solid transparent!important;background:transparent!important;color:#3b4e67!important;}
.stApp .st-key-product_nav div[data-testid="stButton"] button[kind="secondary"] * {color:#3b4e67!important;}
.stApp .st-key-product_nav div[data-testid="stButton"] button[kind="secondary"]:hover {background:#e6edf6!important;border-color:#d7e1ef!important;}
.stApp .st-key-product_nav div[data-testid="stButton"] button[kind="primary"] {background:#142d53!important;border:1px solid #142d53!important;box-shadow:0 3px 8px #17375e22!important;}
.stApp .st-key-product_nav div[data-testid="stButton"] button[kind="primary"] * {color:#fff!important;font-weight:600;}
.stApp .st-key-product_nav div[data-testid="stButton"] button[kind="primary"]:hover {background:#21416d!important;border-color:#21416d!important;}
.st-key-product_nav button p {font-size:13px!important;}
.st-key-product_nav button [data-testid="stIconMaterial"] {font-size:18px!important;}
.st-key-session_control div[data-testid="stButton"] button {border-radius:10px!important;min-height:36px!important;}
.session-pill {display:flex;align-items:center;justify-content:flex-start;gap:7px;font-size:12px;font-weight:650;color:#36526d;margin-bottom:3px;}
.session-pill .session-dot {width:7px;height:7px;border-radius:50%;background:#087e80;}
.nav-rule {height:1px;background:#dce4ee;margin:4px 0 4px;}
.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stCaptionContainer"] * {color:#53657a!important;}
.page-hero {min-height:176px;padding:26px 31px;border-radius:21px;margin:0 0 10px;box-shadow:0 8px 25px #11284d16;}
.page-hero h1 {font-size:clamp(31px,3.2vw,43px);}
.page-hero-art {width:166px;height:125px;}
.workspace-heading {padding:8px 0 13px;margin:0 0 8px;border-bottom:1px solid #dfe6ee;}
.workspace-heading h1 {font-size:35px;}
.workspace-heading p {font-size:15px;color:#50627a!important;}
.metric {border-color:#dae4ee;box-shadow:0 3px 8px #142d5306;border-radius:15px;min-height:105px;}
.metric-note,.metric-label {color:#4f637c!important;}
.stApp div[data-testid="stButton"] button,.stApp div[data-testid="stDownloadButton"] button {border-radius:11px!important;}
.stApp div[data-testid="stButton"] button[kind="primary"] {min-height:43px;}
.st-key-analysis_controls {border:1px solid #dce5ee;border-radius:16px;background:#fff;padding:20px 22px 15px;box-shadow:0 4px 18px #16375e08;}
.st-key-analysis_controls .section-title {color:#172f52;font-size:19px;}
.video-empty {min-height:314px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:26px;box-sizing:border-box;background:radial-gradient(ellipse at 54% 15%,#1e4872,#142b4a 49%,#0e2037);border:1px solid #22405f;color:#fff;border-radius:16px;}
.video-empty .preview-mark {width:64px;height:46px;border:2px solid #8eb9e4;border-radius:9px;position:relative;margin-bottom:23px;}
.video-empty .preview-mark::after {content:"";position:absolute;left:25px;top:13px;border-left:16px solid #bddfff;border-top:9px solid transparent;border-bottom:9px solid transparent;}
.video-empty strong {color:#fff;letter-spacing:-.015em;font-size:20px;}
.video-empty p {color:#c5d7e9!important;max-width:430px;line-height:1.55;font-size:14px;margin:8px 0 0;}
.st-key-empty_incidents,.st-key-empty_evaluation {border:1px solid #dae3ee;border-radius:15px;background:#f7f9fc;padding:21px 24px;}
.empty-state-title {color:#1c3658;font-size:21px;font-weight:680;letter-spacing:-.02em;margin:0 0 7px;}
.empty-state-copy {color:#50627a;font-size:14px;line-height:1.6;margin:0 0 12px;max-width:680px;}
.login-visual {min-height:550px;border-radius:24px;}
.st-key-login-card {border-radius:20px;box-shadow:0 15px 50px #152e5520;}
.stApp .login-foot {color:#52657c;}
@media (max-width:1100px) {
 .st-key-product_nav div[data-testid="stButton"] button {padding:6px 4px;white-space:normal;min-height:44px;}
 .st-key-product_nav button p {font-size:12px!important;}
}
@media (max-width:760px) {
 .stApp [data-testid="stMainBlockContainer"] {padding:4.4rem 1rem 2rem;}
 .st-key-product_nav {padding:5px;}
 .st-key-product_nav [data-testid="stHorizontalBlock"] {display:flex;flex-direction:row;flex-wrap:wrap;}
 .st-key-product_nav [data-testid="stColumn"] {min-width:96px;flex:1 1 96px;}
 .st-key-product_nav div[data-testid="stButton"] button {width:100%;}
 .workspace-heading h1 {font-size:29px;}
 .page-hero {min-height:auto;padding:21px 24px;}
 .video-empty {min-height:246px;}
 .st-key-analysis_controls {padding:17px;}
 .login-visual {min-height:410px;}
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def init_state():
    defaults = {"incidents": [], "videos_processed": 0, "people_total": 0, "last_fps": None,
                "last_run": None, "selected_incident": None, "latest_result": None, "active_upload": None,
                "preview_cache_key": None, "preview_frame": None, "analysis_upload_version": 0,
                "demo_mode": False}
    defaults["zone_percent"] = None
    defaults["zone_canvas_version"] = 0
    defaults["zone_upload_key"] = None
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


def auth_configuration():
    """Return true only when both configured identity-provider routes exist."""
    try:
        auth = st.secrets.get("auth", {})
        def is_real(value, minimum=1):
            value = str(value or "").strip()
            return len(value) >= minimum and not value.startswith(("YOUR_", "replace-with"))

        shared_ready = is_real(auth.get("redirect_uri")) and is_real(auth.get("cookie_secret"), 32)
        email = auth.get("email", {})
        google = auth.get("google", {})
        provider_keys = ("client_id", "client_secret", "server_metadata_url")
        return (shared_ready and all(is_real(email.get(key)) for key in provider_keys)
                and all(is_real(google.get(key)) for key in provider_keys))
    except Exception:
        return False


def render_sign_in(configured: bool):
    visual_col, form_col = st.columns([1.13, .87], gap="large", vertical_alignment="center")
    with visual_col:
        st.markdown('''<section class="login-visual"><div class="login-brand"><span class="login-brand-mark">◉</span><span>SENTINEL-Z</span></div><div class="login-visual-copy"><span>VIDEO INTELLIGENCE</span><div class="login-title">See the signal.<br>Know what matters.</div><p>A clearer workspace for analyzing video, understanding detections, and reviewing the events that need your attention.</p></div><svg class="signal-art" viewBox="0 0 620 330" fill="none" aria-label="Abstract security frame illustration"><defs><linearGradient id="frameGlow" x1="70" y1="36" x2="540" y2="290" gradientUnits="userSpaceOnUse"><stop stop-color="#6FE5FF"/><stop offset="1" stop-color="#A78BFA"/></linearGradient><linearGradient id="glass" x1="95" y1="40" x2="500" y2="280" gradientUnits="userSpaceOnUse"><stop stop-color="#fff" stop-opacity=".16"/><stop offset="1" stop-color="#fff" stop-opacity=".035"/></linearGradient></defs><rect x="66" y="28" width="488" height="264" rx="24" fill="url(#glass)" stroke="#fff" stroke-opacity=".3"/><path d="M66 84h488" stroke="#fff" stroke-opacity=".18"/><circle cx="94" cy="56" r="4" fill="#FF6B81"/><circle cx="109" cy="56" r="4" fill="#FFD166"/><circle cx="124" cy="56" r="4" fill="#5EE6A8"/><path d="M110 231h402M110 188h402M110 145h402M175 105v153M255 105v153M335 105v153M415 105v153M495 105v153" stroke="#fff" stroke-opacity=".09"/><path d="M258 244V188c0-25 18-43 42-43s42 18 42 43v56M243 245h114" stroke="url(#frameGlow)" stroke-width="5" stroke-linecap="round"/><circle cx="300" cy="126" r="20" stroke="url(#frameGlow)" stroke-width="5"/><path d="M233 125V99h29M368 125V99h-29M233 214v27h29M368 214v27h-29" stroke="#8CE8FF" stroke-width="4" stroke-linecap="round"/><circle cx="491" cy="124" r="35" stroke="#fff" stroke-opacity=".38"/><circle cx="491" cy="124" r="5" fill="#76E5FF"/><path d="M491 89v70M456 124h70" stroke="#fff" stroke-opacity=".2"/><rect x="407" y="207" width="111" height="34" rx="17" fill="#fff" fill-opacity=".12" stroke="#fff" stroke-opacity=".2"/><circle cx="426" cy="224" r="4" fill="#62E3AE"/><path d="M439 224h61" stroke="#fff" stroke-opacity=".7" stroke-width="3" stroke-linecap="round"/></svg><div class="login-visual-foot">A focused view of what matters</div></section>''', unsafe_allow_html=True)
    with form_col:
        with st.container(key="login-card"):
            if configured:
                st.markdown('<div class="login-card-title">Welcome back</div><div class="login-card-copy">Sign in to your Sentinel-Z workspace.</div>', unsafe_allow_html=True)
                if st.button("Continue with email", type="primary", use_container_width=True, key="signin_email"):
                    st.login("email")
                st.button("Continue with Google", use_container_width=True, key="signin_google", on_click=st.login, args=("google",))
                st.caption("New here? Create an account or choose “Forgot password?” on the secure sign-in page.")
            else:
                st.markdown(
                    '<div class="login-card-title">Your security workspace</div>'
                    '<div class="login-card-copy">Analyze footage, configure security rules and review evidence.</div>'
                    '<div class="guest-note"><strong>Guest access</strong><span>No account required. '
                    'Analyses and incidents are available during this session only.</span></div>',
                    unsafe_allow_html=True,
                )
                st.button("Launch guest workspace", type="primary", use_container_width=True,
                          key="continue_demo", on_click=lambda: st.session_state.update(demo_mode=True))
                st.caption("Use only video footage you have permission to upload.")
        if configured:
            st.markdown('<div class="login-foot">Sign-in is handled by your configured identity provider. Sentinel-Z does not store your password.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="login-foot">Uploaded clips are processed by the app host. Guest access is not account authentication.</div>', unsafe_allow_html=True)


def signed_in_name():
    try:
        return str(st.user.get("name") or st.user.get("email") or "Account")
    except Exception:
        return "Account"


def page_heading(title: str, description: str, headline: str | None = None):
    display_title = headline or title
    if title != "Overview":
        st.markdown(
            f'<section class="workspace-heading"><h1>{display_title}</h1><p>{description}</p></section>',
            unsafe_allow_html=True,
        )
        return
    st.markdown(f'''<section class="page-hero"><div class="page-hero-copy"><div class="eyebrow">SENTINEL-Z&nbsp;&nbsp; / &nbsp;&nbsp;{title.upper()}</div><h1>{display_title}</h1><p>{description}</p></div><div class="page-hero-art" aria-hidden="true"><svg viewBox="0 0 220 170" fill="none"><rect x="17" y="17" width="186" height="136" rx="22" fill="#FFFFFF" fill-opacity=".08" stroke="#FFFFFF" stroke-opacity=".32"/><path d="M17 51h186" stroke="#FFFFFF" stroke-opacity=".24"/><circle cx="34" cy="34" r="3" fill="#FF718A"/><circle cx="46" cy="34" r="3" fill="#FFD166"/><circle cx="58" cy="34" r="3" fill="#61E6B0"/><path d="M48 129v-33c0-18 13-31 31-31s31 13 31 31v33M38 130h51" stroke="#78E6FF" stroke-width="4" stroke-linecap="round"/><circle cx="79" cy="52" r="14" stroke="#78E6FF" stroke-width="4"/><path d="M40 77V65h13M119 77V65h-13M40 111v13h13M119 111v13h-13" stroke="#B8A6FF" stroke-width="3" stroke-linecap="round"/><circle cx="164" cy="81" r="24" stroke="#FFFFFF" stroke-opacity=".5"/><circle cx="164" cy="81" r="4" fill="#78E6FF"/><path d="M164 57v48M140 81h48" stroke="#FFFFFF" stroke-opacity=".28"/></svg></div></section>''', unsafe_allow_html=True)


def metric(label, value, note=""):
    st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)


def go_to_live_analysis():
    # Button callbacks run before widgets are instantiated on the next rerun,
    # so changing the navigation radio here is safe.
    st.session_state.active_upload = st.session_state.get("overview_upload")
    st.session_state.nav_page = "Analyze"


def clear_selected_video():
    st.session_state.active_upload = None
    st.session_state.analysis_upload_version += 1
    st.session_state.preview_cache_key = None
    st.session_state.preview_frame = None
    st.session_state.zone_percent = None
    st.session_state.zone_canvas_version += 1
    st.session_state.zone_upload_key = None


def reset_zone():
    st.session_state.zone_percent = None
    st.session_state.zone_canvas_version += 1


def local_clock_in_range(start: dt.time, end: dt.time, current: dt.time) -> bool:
    return start <= current <= end if start <= end else current >= start or current <= end


def incident_severity(category: str) -> str:
    """Map configured rule types to transparent review priorities."""
    if "Restricted hours presence" in category:
        return "Critical"
    if "Restricted zone entry" in category:
        return "High"
    return "Medium"


@st.cache_resource(show_spinner=False)
def load_person_detector():
    """Load the CPU YOLOX-S COCO model; download its ONNX file once per host."""
    model_dir = Path(tempfile.gettempdir()) / "sentinel-z-models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "object_detection_yolox_2022nov.onnx"
    if not model_path.exists() or model_path.stat().st_size < 5_000_000:
        partial = model_path.with_suffix(".onnx.part")
        url = ("https://huggingface.co/opencv/opencv_zoo/resolve/main/models/"
               "object_detection_yolox/object_detection_yolox_2022nov.onnx")
        try:
            with urlopen(url, timeout=45) as response, partial.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            if partial.stat().st_size < 5_000_000:
                raise ValueError("Downloaded detector model is incomplete.")
            os.replace(partial, model_path)
        except Exception as exc:
            partial.unlink(missing_ok=True)
            raise RuntimeError("The person detector could not be downloaded. Check the app host's internet access, then reload and try again.") from exc
    try:
        net = cv2.dnn.readNetFromONNX(str(model_path))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        return net
    except cv2.error as exc:
        raise RuntimeError("The person detector model could not be loaded. Reload the app to retry the download.") from exc


def letterbox_rgb(frame, size=416):
    height, width = frame.shape[:2]
    scale = min(size / width, size / height)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:new_height, :new_width] = resized
    return canvas, scale, 0, 0


def _detect_people_single(frame, net, threshold):
    """Decode OpenCV Zoo YOLOX-S output and keep confident COCO people only."""
    input_size = 640
    model_image, scale, _, _ = letterbox_rgb(frame, input_size)
    blob = np.transpose(model_image.astype(np.float32), (2, 0, 1))[None, ...]
    with MODEL_INFERENCE_LOCK:
        net.setInput(blob)
        raw = np.asarray(net.forward(net.getUnconnectedOutLayersNames())[0]).squeeze(axis=0)
    if raw.ndim != 2 or raw.shape[1] < 85:
        raise RuntimeError("YOLOX returned unexpected output shapes; reload the app to refresh its model.")

    grids, strides = [], []
    for stride in (8, 16, 32):
        grid_size = input_size // stride
        gx, gy = np.meshgrid(np.arange(grid_size), np.arange(grid_size))
        grids.append(np.stack((gx, gy), axis=-1).reshape(-1, 2))
        strides.append(np.full((grid_size * grid_size, 1), stride, dtype=np.float32))
    grid = np.concatenate(grids).astype(np.float32)
    expanded_strides = np.concatenate(strides)
    if len(raw) != len(grid):
        raise RuntimeError("YOLOX returned an unexpected number of anchors; reload the app to refresh its model.")

    centers = (raw[:, :2] + grid) * expanded_strides
    sizes = np.exp(np.clip(raw[:, 2:4], -10, 10)) * expanded_strides
    scores = raw[:, 4] * raw[:, 5]  # objectness × COCO person probability
    eligible = scores >= threshold
    if not np.any(eligible):
        return []
    centers, sizes, scores = centers[eligible], sizes[eligible], scores[eligible]
    boxes = np.column_stack((centers[:, 0] - sizes[:, 0] / 2,
                             centers[:, 1] - sizes[:, 1] / 2,
                             sizes[:, 0], sizes[:, 1]))
    chosen = cv2.dnn.NMSBoxes(boxes.tolist(), scores.astype(float).tolist(), threshold, 0.45)
    if len(chosen) == 0:
        return []
    detections = []
    for i in np.asarray(chosen).reshape(-1):
        x, y, w, h = boxes[int(i)]
        x1 = int(np.clip(x / scale, 0, frame.shape[1]))
        y1 = int(np.clip(y / scale, 0, frame.shape[0]))
        x2 = int(np.clip((x + w) / scale, 0, frame.shape[1]))
        y2 = int(np.clip((y + h) / scale, 0, frame.shape[0]))
        if x2 > x1 and y2 > y1:
            detections.append((x1, y1, x2 - x1, y2 - y1, float(scores[int(i)])))
    return detections


def detect_people(frame, net, threshold, detail_scan=True):
    """Detect at full frame, then scan overlapping crops for small people."""
    detections = _detect_people_single(frame, net, threshold)
    if not detail_scan or min(frame.shape[:2]) < 480:
        return detections
    # Crowd footage often has tiny people. Cropping enlarges them before the model's
    # fixed 416px input. The optional detail scan trades speed for recall.
    height, width = frame.shape[:2]
    mid_x, mid_y = width // 2, height // 2
    overlap_x, overlap_y = width // 10, height // 10
    regions = [
        (0, 0, min(width, mid_x + overlap_x), min(height, mid_y + overlap_y)),
        (max(0, mid_x - overlap_x), 0, width, min(height, mid_y + overlap_y)),
        (0, max(0, mid_y - overlap_y), min(width, mid_x + overlap_x), height),
        (max(0, mid_x - overlap_x), max(0, mid_y - overlap_y), width, height),
    ]
    for left, top, right, bottom in regions:
        crop = frame[top:bottom, left:right]
        for x, y, w, h, score in _detect_people_single(crop, net, threshold):
            detections.append((x + left, y + top, w, h, score))
    if not detections:
        return []
    boxes = [[x, y, w, h] for x, y, w, h, _ in detections]
    scores = [float(d[4]) for d in detections]
    keep = cv2.dnn.NMSBoxes(boxes, scores, threshold, 0.45)
    return [detections[int(i)] for i in np.asarray(keep).reshape(-1)] if len(keep) else []


def detect_people_in_zone(frame, net, threshold, detail_scan, zone_px):
    """Run the person model on the selected zone and restore frame coordinates."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = zone_px
    x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
    y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
    if x2 <= x1 or y2 <= y1:
        return []
    crop = frame[y1:y2, x1:x2]
    return [(x + x1, y + y1, w, h, score)
            for x, y, w, h, score in detect_people(crop, net, threshold, detail_scan)]


def zone_has_motion(previous_gray, current_gray, zone_px):
    """Use frame-to-frame change as a cue; it never classifies an object as a person."""
    if previous_gray is None or zone_px is None:
        return False
    x1, y1, x2, y2 = zone_px
    height, width = current_gray.shape[:2]
    x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
    y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
    if x2 <= x1 or y2 <= y1:
        return False
    before = previous_gray[y1:y2, x1:x2]
    after = current_gray[y1:y2, x1:x2]
    difference = cv2.absdiff(before, after)
    _, mask = cv2.threshold(difference, 22, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    changed_pixels = cv2.countNonZero(mask)
    return changed_pixels >= max(24, int(mask.size * 0.0015))


def preview_key(upload):
    data = upload.getbuffer()
    sample = bytes(data[:8192]) + bytes(data[-8192:])
    return (upload.name, upload.size, hashlib.sha256(sample).hexdigest())


def get_preview_frame(upload):
    key = preview_key(upload)
    if st.session_state.get("preview_cache_key") == key and st.session_state.get("preview_frame") is not None:
        return st.session_state.preview_frame
    suffix = Path(upload.name).suffix or ".mp4"
    temp_path = None
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(upload.getbuffer())
        temp_path = temp_file.name
    cap = cv2.VideoCapture(temp_path)
    ok, frame = False, None
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
        Path(temp_path).unlink(missing_ok=True)
    if not ok:
        raise ValueError("The first video frame could not be read. Try exporting the clip as MP4 (H.264) and uploading it again.")
    st.session_state.preview_cache_key = key
    st.session_state.preview_frame = frame
    return frame


def draw_zone_preview(frame, zone):
    x1, y1, x2, y2 = zone
    height, width = frame.shape[:2]
    x1, x2 = int(x1 * width / 100), int(x2 * width / 100)
    y1, y2 = int(y1 * height / 100), int(y2 * height / 100)
    shown = frame.copy()
    if x1 < x2 and y1 < y2:
        tint = shown.copy()
        cv2.rectangle(tint, (x1, y1), (x2, y2), (25, 145, 235), -1)
        cv2.addWeighted(tint, 0.15, shown, 0.85, 0, shown)
        cv2.rectangle(shown, (x1, y1), (x2, y2), (25, 145, 235), 3)
        cv2.putText(shown, "RESTRICTED ZONE", (x1 + 8, max(24, y1 + 24)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 145, 235), 2, cv2.LINE_AA)
    return cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)


def zone_canvas(upload, frame):
    """Show the video frame itself as a rectangle drawing surface."""
    height, width = frame.shape[:2]
    upload_key = preview_key(upload)[2]
    if st.session_state.zone_upload_key != upload_key:
        st.session_state.zone_upload_key = upload_key
        st.session_state.zone_percent = None
        st.session_state.zone_canvas_version += 1
    display_width = max(1, min(width, 760, round(520 * width / height)))
    display_height = max(1, round(height * display_width / width))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    background = Image.fromarray(cv2.resize(rgb, (display_width, display_height)))
    zone = st.session_state.zone_percent
    initial_boxes = []
    if zone:
        left, top, right, bottom = zone
        initial_boxes = [{
            "label": "Restricted zone",
            "left": left * display_width / 100,
            "top": top * display_height / 100,
            "width": (right - left) * display_width / 100,
            "height": (bottom - top) * display_height / 100,
        }]
    initial = boxes_to_drawing(
        initial_boxes, stroke_color="#0071e3", stroke_width=3,
        fill_color="rgba(0,113,227,0.08)",
    )
    result = st_canvas(
        fill_color="rgba(0,113,227,0.08)", stroke_color="#0071e3", stroke_width=3,
        background_image=background, background_image_fit="stretch",
        drawing_mode="labeled_rect", label="Restricted zone", update_streamlit=True,
        height=display_height, width=display_width, initial_drawing=initial,
        return_image_data=False, disabled=bool(zone),
        key=f"zone_{preview_key(upload)[2]}_{st.session_state.zone_canvas_version}",
    )
    boxes = result.boxes
    if not boxes and result.json_data:
        # Tolerate a plain rect if the component returns one from an older
        # browser session or a drawing created before the labeled tool was set.
        for obj in result.json_data.get("objects", []):
            if str(obj.get("type", "")).lower() not in {"rect", "labeledrect"}:
                continue
            width_px = float(obj.get("width", 0)) * float(obj.get("scaleX", 1))
            height_px = float(obj.get("height", 0)) * float(obj.get("scaleY", 1))
            x = float(obj.get("left", 0))
            y = float(obj.get("top", 0))
            if obj.get("originX") == "center": x -= width_px / 2
            elif obj.get("originX") == "right": x -= width_px
            if obj.get("originY") == "center": y -= height_px / 2
            elif obj.get("originY") == "bottom": y -= height_px
            boxes.append({"left": x, "top": y, "width": width_px, "height": height_px})
    if boxes:
        # Keep exactly one user-drawn zone. The canvas is locked after this
        # selection; Reset zone explicitly clears it for another selection.
        box = boxes[-1]
        x1 = float(box["left"])
        y1 = float(box["top"])
        x2 = x1 + float(box["width"])
        y2 = y1 + float(box["height"])
        zone = (max(0, min(100, x1 * 100 / display_width)),
                max(0, min(100, y1 * 100 / display_height)),
                max(0, min(100, x2 * 100 / display_width)),
                max(0, min(100, y2 * 100 / display_height)))
        if st.session_state.zone_percent is None:
            st.session_state.zone_percent = zone
            st.session_state.zone_canvas_version += 1
            st.rerun()
    return st.session_state.zone_percent


def analyze_video(upload, settings, preview, progress, status):
    suffix = Path(upload.name).suffix or ".mp4"
    temp_path = None
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(upload.getbuffer())
        temp_path = tmp.name
    cap = cv2.VideoCapture(temp_path)
    if not cap.isOpened():
        Path(temp_path).unlink(missing_ok=True)
        raise ValueError("This video could not be opened. Try an MP4 or MOV file with a supported video codec.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps_src if fps_src else 0
    if not width or not height:
        cap.release(); Path(temp_path).unlink(missing_ok=True)
        raise ValueError("The video has no readable frames.")

    zone = settings.get("zone")
    if zone is not None:
        zx1, zy1, zx2, zy2 = zone
        zone_px = (int(zx1 * width / 100), int(zy1 * height / 100), int(zx2 * width / 100), int(zy2 * height / 100))
    else:
        zone_px = None
    frame_i = 0
    people_seen = 0
    unique_tracks = set()
    next_track_id = 0
    run_incidents = []
    frame_activity = []
    confidence_bins = {"0.40–0.49": 0, "0.50–0.59": 0, "0.60–0.69": 0,
                       "0.70–0.79": 0, "0.80–0.89": 0, "0.90–1.00": 0}
    loiter_start = {}
    active_event_keys = set()
    previous_gray = None
    last_zone_scan = None
    last_annotated_frame = None
    start_time = time.perf_counter()
    max_frames = settings["max_frames"]
    try:
        detector = load_person_detector()
        while frame_i < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frame_i += 1
            now_seconds = (frame_i - 1) / fps_src if fps_src else (frame_i - 1) / 10
            zone_scan_skipped = False
            if settings.get("motion_first", True) and zone_px:
                current_gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
                moving = zone_has_motion(previous_gray, current_gray, zone_px)
                previous_gray = current_gray
                # Motion starts a zone-only person-model check. A timed rescan
                # catches people who pause or move too slowly to create motion.
                should_scan_zone = moving or last_zone_scan is None or now_seconds - last_zone_scan >= 0.75
                boxes = (detect_people_in_zone(frame, detector, settings["confidence"],
                                               settings["detail_scan"], zone_px)
                         if should_scan_zone else [])
                zone_scan_skipped = not should_scan_zone
                if should_scan_zone:
                    last_zone_scan = now_seconds
            else:
                boxes = detect_people(frame, detector, settings["confidence"], settings["detail_scan"])
            people_seen += len(boxes)
            frame_activity.append({"Frame": frame_i,
                                   "Confirmed people": len(boxes) if not zone_scan_skipped else np.nan})
            for detection in boxes:
                score = detection[4]
                if score < .5: bucket = "0.40–0.49"
                elif score < .6: bucket = "0.50–0.59"
                elif score < .7: bucket = "0.60–0.69"
                elif score < .8: bucket = "0.70–0.79"
                elif score < .9: bucket = "0.80–0.89"
                else: bucket = "0.90–1.00"
                confidence_bins[bucket] += 1
            # Video files rarely carry a trustworthy capture timestamp. Use the
            # clip timeline from midnight rather than inventing a capture time.
            current_clock = (dt.datetime.combine(dt.date.today(), dt.time()) + dt.timedelta(seconds=now_seconds)).time()
            restricted_now = settings["hours_enabled"] and local_clock_in_range(settings["hours_start"], settings["hours_end"], current_clock)
            x1, y1, x2, y2 = zone_px if zone_px else (0, 0, 0, 0)
            current_event_keys = set()
            logged_event_keys = set()
            for old_id, track in list(loiter_start.items()):
                if now_seconds - track[3] > 1.5:
                    del loiter_start[old_id]
            assigned_track_ids = set()
            if zone_px:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (225, 130, 40), 2)
            for x, y, w, h, conf in boxes:
                cx, cy = x + w // 2, y + h // 2
                available_tracks = [track_id for track_id in loiter_start if track_id not in assigned_track_ids]
                track_key = min(available_tracks, key=lambda k: abs(loiter_start[k][0]-cx)+abs(loiter_start[k][1]-cy), default=-1)
                if track_key >= 0 and abs(loiter_start[track_key][0]-cx) < 90 and abs(loiter_start[track_key][1]-cy) < 120:
                    tid = track_key
                    loiter_start[tid] = (int(.7*loiter_start[tid][0]+.3*cx), int(.7*loiter_start[tid][1]+.3*cy), loiter_start[tid][2], now_seconds)
                else:
                    next_track_id += 1
                    tid = next_track_id
                    loiter_start[tid] = (cx, cy, now_seconds, now_seconds)
                unique_tracks.add(tid)
                assigned_track_ids.add(tid)
                inside = bool(zone_px and x1 <= cx <= x2 and y1 <= cy <= y2)
                reasons = []
                if inside:
                    reasons.append("Restricted zone entry")
                if restricted_now:
                    reasons.append("Restricted hours presence")
                if now_seconds - loiter_start[tid][2] >= settings["loiter"]:
                    reasons.append("Extended presence")
                event_kind = ", ".join(reasons)
                event_key = (tid, event_kind)
                if event_kind:
                    current_event_keys.add(event_key)
                if event_kind and event_key not in active_event_keys and event_key not in logged_event_keys:
                    shown_time = str(dt.timedelta(seconds=int(now_seconds)))
                    rgb = (195, 64, 56) if restricted_now else (210, 129, 32)
                    annotated = frame.copy()
                    if zone_px:
                        cv2.rectangle(annotated, (x1,y1), (x2,y2), (225,130,40), 2)
                    cv2.rectangle(annotated, (x,y), (x+w,y+h), rgb, 2)
                    run_incidents.append({"time": shown_time, "seconds": now_seconds, "category": event_kind,
                                          "explanation": f"Person detected with {conf:.0%} confidence.", "tracking_id": f"P-{tid:03d}",
                                          "incident_id": f"SZ-{frame_i:05d}-{tid:03d}", "frame": frame_i,
                                          "confidence": float(conf), "severity": incident_severity(event_kind),
                                          "status": "New", "evidence": Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))})
                    logged_event_keys.add(event_key)
                color = (195,64,56) if event_kind else (55,145,100)
                cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
                cv2.putText(frame, f"Person {conf:.0%}", (x,max(18,y-7)), cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
            if not zone_scan_skipped:
                active_event_keys = current_event_keys
            last_annotated_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if frame_i % 4 == 0 or frame_i == 1:
                preview.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                elapsed = max(.001, time.perf_counter()-start_time)
                rate = frame_i / elapsed
                progress.progress(min(frame_i / max_frames, .99))
                status.markdown(f'<span class="status-dot"></span>Analyzing&nbsp;&nbsp; · &nbsp;&nbsp;Frame <span class="mono">{frame_i:,}</span> / {max_frames:,}&nbsp;&nbsp; · &nbsp;&nbsp;<span class="mono">{rate:.1f} FPS</span>', unsafe_allow_html=True)
        cap.release()
        elapsed = max(.001, time.perf_counter()-start_time)
        final_fps = frame_i / elapsed
        progress.progress(1.0)
        return {"incidents": run_incidents, "people": people_seen, "unique_people": len(unique_tracks), "frames": frame_i, "fps": final_fps,
                "duration": duration, "processing_seconds": elapsed, "source_fps": fps_src,
                "width": width, "height": height, "frame_activity": frame_activity,
                "confidence_bins": confidence_bins, "overview_preview": last_annotated_frame}
    finally:
        cap.release()
        Path(temp_path).unlink(missing_ok=True)


def render_overview():
    latest = st.session_state.last_run
    page_heading("Overview", "Analyze recorded footage, identify security rule violations and review captured evidence.", "Security overview")
    action_col, secondary_col, status_col = st.columns([1.25, 1.25, 3.5], gap="small")
    with action_col:
        st.button("Analyze a video", type="primary", on_click=lambda: st.session_state.update(nav_page="Analyze"), use_container_width=True)
    with secondary_col:
        st.button("Explore incidents", on_click=lambda: st.session_state.update(nav_page="Incidents"), use_container_width=True)
    with status_col:
        st.markdown('<div class="session-banner"><span class="status-dot"></span><strong>FOOTAGE ANALYSIS</strong><span>Recorded clips · no live camera feed</span></div>', unsafe_allow_html=True)
    cols = st.columns(4, gap="medium")
    values = [("Videos analyzed", f"{st.session_state.videos_processed}", "This session"),
              ("Security events", f"{len(st.session_state.incidents)}", "Generated by configured rules"),
              ("People estimate", f"{latest['unique_people'] if latest else 0}", "Approximate tracks · latest run"),
              ("Processing speed", f"{latest['fps']:.1f} FPS" if latest else "—", "Measured · latest run")]
    for col, item in zip(cols, values):
        with col: metric(*item)
    st.write("")
    st.markdown('<div class="section-title">Upload footage</div><div class="section-note">Choose a short clip, then configure the rules you want to apply.</div>', unsafe_allow_html=True)
    upload = st.file_uploader("Choose a video", type=["mp4", "mov", "avi", "mkv"], key="overview_upload", label_visibility="collapsed")
    if upload:
        st.session_state.active_upload = upload
        st.caption(f"Ready to analyze · {upload.name} · {upload.size / 1_000_000:.1f} MB")
        st.button("Continue to analysis", type="primary", on_click=go_to_live_analysis, use_container_width=True)
    else:
        st.caption("MP4, MOV, AVI, or MKV · footage is processed by the app host. Upload only clips you are authorized to use.")
    if st.session_state.last_run:
        st.write("")
        r=st.session_state.last_run
        st.caption(f"Latest run · {r['frames']:,} frames · {r['width']} × {r['height']} · {r['fps']:.1f} FPS · {r.get('processing_seconds', 0):.1f}s")
        activity = r.get("frame_activity", [])
        if activity:
            st.markdown('<div class="section-title">Detection activity</div><div class="section-note">Confirmed person boxes by analyzed frame.</div>', unsafe_allow_html=True)
            st.line_chart(pd.DataFrame(activity).set_index("Frame"), height=210)
        if st.session_state.latest_result is not None:
            preview = st.session_state.latest_result.get("overview_preview")
            if preview is not None:
                st.image(preview, caption="Annotated frame from the most recent analysis", use_container_width=True)
    else:
        st.markdown(
            '<div class="empty-panel"><div class="empty-title">Run your first analysis</div>'
            '<ol class="setup-steps"><li>Upload a short video of an authorized test area.</li>'
            '<li>Draw a restricted zone and configure any duration or time rules.</li>'
            '<li>Start analysis, then open Incidents to review evidence and Evaluation to inspect measured processing results.</li></ol></div>',
            unsafe_allow_html=True,
        )
    if not st.session_state.incidents:
        st.info("No security events recorded in this session yet.")
    else:
        pending = sum(e.get("status", "New") == "New" for e in st.session_state.incidents)
        st.markdown(f'<div class="section-title">Recent security activity</div><div class="section-note">{pending} pending review · latest events from this session.</div>', unsafe_allow_html=True)
        recent = list(reversed(st.session_state.incidents[-5:]))
        st.dataframe(pd.DataFrame([{"Time": e.get("time", "—"), "Event": e.get("category", "—"),
                                   "Priority": e.get("severity", incident_severity(e.get("category", ""))),
                                   "Reference": e.get("tracking_id", "—")} for e in recent]),
                     use_container_width=True, hide_index=True)


def render_analysis(settings):
    page_heading("Video analysis", "Upload a clip, review confirmed person detections, and see rule-triggered events as they are found.")
    left, right = st.columns([1.7, 1], gap="large")
    with right:
        with st.container(key="analysis_controls"):
            st.markdown('<div class="section-title">Analysis settings</div><div class="section-note">Applied to the next run.</div>', unsafe_allow_html=True)
            confidence = st.slider("Person confidence threshold", .40, .90, .45, .05, format="%.2f", help="A higher threshold can reduce false detections but may also miss people. A lower threshold may find weaker detections.")
            detail_scan = st.toggle("Improve small-person detection", value=True, help="Scans overlapping image crops to enlarge distant people. This takes longer per frame.")
            st.markdown("**Restricted zone**")
            st.caption("Draw one rectangle on the video frame. It saves and locks after the first drag; use Reset zone only if you want to redraw it.")
            motion_first = st.toggle("Check movement in the zone first", value=True,
                                     help="Movement starts a person-model check inside the zone. The app also rescans every 0.75 seconds so a person who pauses can still be detected.")
            loiter = st.number_input("Loitering duration (seconds)", min_value=1, max_value=3600, value=15, step=1)
            hours_enabled = st.toggle("Enable restricted hours", value=False)
            start=dt.time(22,0); end=dt.time(6,0)
            if hours_enabled:
                aa,bb=st.columns(2)
                with aa: start=st.time_input("From",value=dt.time(22,0))
                with bb: end=st.time_input("Until",value=dt.time(6,0))
                st.caption("Schedule checks use the clip timeline, starting at 00:00:00, because uploads do not reliably include capture time.")
            max_frames = st.select_slider("Frame processing limit", options=[300, 600, 1200, 2400, 6000], value=1200, format_func=lambda x:f"{x:,} frames")
            settings={"confidence":confidence,"detail_scan":detail_scan,"loiter":loiter,"hours_enabled":hours_enabled,
                      "hours_start":start,"hours_end":end,"max_frames":max_frames,"motion_first":motion_first}
    with left:
        if st.session_state.active_upload is None:
            upload_key = f"analysis_upload_{st.session_state.analysis_upload_version}"
            uploaded=st.file_uploader("Choose video",type=["mp4","mov","avi","mkv"], key=upload_key, label_visibility="collapsed")
            if uploaded is not None:
                st.session_state.active_upload=uploaded
        upload=st.session_state.active_upload
        if upload is None:
            st.markdown(
                '<div class="video-empty"><div class="preview-mark" aria-hidden="true"></div>'
                '<strong>No video selected</strong><p>Upload a clip above to preview the first frame, '
                'draw a restricted zone and run analysis. Annotated frames will appear here.</p></div>',
                unsafe_allow_html=True,
            )
        else:
            name_col, change_col = st.columns([4, 1])
            with name_col: st.caption(f"Selected video · {upload.name} · {upload.size / 1_000_000:.1f} MB")
            with change_col: st.button("Change video", on_click=clear_selected_video)
            try:
                first_frame = get_preview_frame(upload)
                zone = zone_canvas(upload, first_frame)
                st.caption("Draw one rectangle on the frame. It saves and locks after the first drag so extra boxes cannot stack on top of it.")
                st.button("Reset zone", on_click=reset_zone)
            except (ValueError, cv2.error) as exc:
                st.error(str(exc))
                zone = st.session_state.zone_percent
            if zone is None:
                st.info("No restricted zone is saved. Analysis can still run on the full frame.")
                x1=y1=x2=y2=0
            else:
                x1,y1,x2,y2=zone
            valid_zone = zone is not None and x1 < x2 and y1 < y2
            if not valid_zone:
                zone = None
                st.caption("No usable zone was received. Analysis will still run over the full frame, without a zone-entry rule.")
            settings["zone"] = zone
            run=st.button("Start analysis",type="primary",use_container_width=False)
            preview=st.empty(); status=st.empty(); progress=st.progress(0)
            if run:
                try:
                    with st.status("Starting analysis…", expanded=True) as run_status:
                        run_status.write("Loading the person detector. The first run may take longer while the model downloads.")
                        result=analyze_video(upload,settings,preview,progress,status)
                        run_status.update(label="Analysis finished", state="complete", expanded=False)
                    st.session_state.videos_processed += 1
                    st.session_state.people_total += result["unique_people"]
                    st.session_state.last_fps=result["fps"]
                    st.session_state.last_run=result
                    st.session_state.incidents.extend(result["incidents"])
                    st.session_state.latest_result=result
                    st.success(f"Analysis complete · {result['frames']:,} frames · about {result['unique_people']} tracked people · {len(result['incidents'])} security events · {result['fps']:.1f} FPS")
                    st.caption(f"{result['people']:,} person boxes were confirmed on frames where the detector ran; repeated detections of the same person are included.")
                    if result["people"] == 0:
                        st.warning("No people were detected, even after the detail scan. Very small, blurred, dark, or heavily compressed people can still be missed. Try lowering the confidence threshold, or use a clearer/larger clip.")
                    elif not result["incidents"] and zone is None:
                        st.info("People were detected. No zone-entry rule was applied because no restricted zone was selected.")
                    elif not result["incidents"]:
                        st.info("People were detected, but none entered the selected zone or triggered another configured rule.")
                except (ValueError, cv2.error) as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Analysis could not be completed: {exc}")


def render_incidents():
    page_heading("Incidents", "Review rule-triggered events from videos processed in this session.")
    events = list(reversed(st.session_state.incidents))
    if not events:
        with st.container(key="empty_incidents"):
            st.markdown('<div class="empty-state-title">No incidents yet</div><div class="empty-state-copy">Events appear here when analyzed footage matches a configured security rule. Review captured evidence before taking action.</div>', unsafe_allow_html=True)
            st.button("Analyze footage", type="primary", key="incidents_to_analyze",
                      icon=":material/video_file:", on_click=lambda: st.session_state.update(nav_page="Analyze"))
        return
    st.markdown('<div class="section-title">Incident queue</div><div class="section-note">Severity labels use a visible rule mapping: restricted hours = Critical, zone entry = High, extended presence = Medium.</div>', unsafe_allow_html=True)
    filter_a, filter_b, search_col = st.columns([1, 1.4, 2], gap="medium")
    severities = sorted({e.get("severity", incident_severity(e.get("category", ""))) for e in events})
    event_types = sorted({e.get("category", "Other") for e in events})
    with filter_a:
        chosen_severity = st.multiselect("Priority", severities, default=severities)
    with filter_b:
        chosen_types = st.multiselect("Event type", event_types, default=event_types)
    with search_col:
        query = st.text_input("Search incidents", placeholder="Search time, event, or tracking ID")

    rows, filtered_events = [], []
    for original_index, event in reversed(list(enumerate(st.session_state.incidents))):
        priority = event.get("severity", incident_severity(event.get("category", "")))
        incident_id = event.get("incident_id", f"SZ-SESSION-{original_index + 1:04d}")
        row = {"Incident ID": incident_id, "Time": event.get("time", "—"),
               "Event type": event.get("category", "—"), "Priority": priority,
               "Tracking ID": event.get("tracking_id", "—"),
               "Confidence": f"{event['confidence']:.0%}" if event.get("confidence") is not None else "—",
               "Status": event.get("status", "New")}
        searchable = " ".join(str(value) for value in row.values()).lower()
        if priority not in chosen_severity or row["Event type"] not in chosen_types:
            continue
        if query.strip() and query.strip().lower() not in searchable:
            continue
        rows.append(row)
        filtered_events.append((incident_id, original_index, event))
    if not rows:
        st.info("No incidents match these filters.")
        return
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.download_button("Download filtered CSV", pd.DataFrame(rows).to_csv(index=False).encode("utf-8"),
                       "sentinel-z-incidents.csv", "text/csv")

    st.markdown('<div class="section-title">Evidence review</div><div class="section-note">Open an event to inspect its captured frame and download the evidence image.</div>', unsafe_allow_html=True)
    selected_id = st.selectbox("Incident detail", [item[0] for item in filtered_events],
                                format_func=lambda value: next(f"{event.get('time','—')} · {event.get('category','—')} · {value}" for key, _, event in filtered_events if key == value),
                                label_visibility="collapsed")
    _, original_index, event = next(item for item in filtered_events if item[0] == selected_id)
    detail_col, evidence_col = st.columns([1, 1.4], gap="large")
    with detail_col:
        st.markdown(f"**{selected_id}** · {event.get('severity', incident_severity(event.get('category', '')))}")
        st.write(f"**Event:** {event.get('category', '—')}")
        st.write(f"**Time:** {event.get('time', '—')} · Frame {event.get('frame', '—')}")
        st.write(f"**Tracking reference:** {event.get('tracking_id', '—')}")
        if event.get("confidence") is not None:
            st.write(f"**Person confidence:** {event['confidence']:.0%}")
        st.write(event.get("explanation", "No additional details recorded."))
        image_buffer = io.BytesIO()
        event["evidence"].save(image_buffer, format="PNG")
        st.download_button("Download evidence frame", image_buffer.getvalue(), f"{selected_id}.png", "image/png")
        if st.button("Mark as reviewed", key=f"review_{selected_id}"):
            st.session_state.incidents[original_index]["status"] = "Reviewed"
            st.rerun()
    with evidence_col:
        st.image(event["evidence"], caption=f"Captured frame · {event.get('time', '—')}", use_container_width=True)


def render_evaluation():
    page_heading("Run evaluation", "Inspect measured video-processing results without presenting unverified accuracy scores.")
    r = st.session_state.last_run
    if not r:
        with st.container(key="empty_evaluation"):
            st.markdown('<div class="empty-state-title">No analysis results yet</div><div class="empty-state-copy">Run a video analysis to view measured frame counts and processing speed. Precision, recall, and F1 require labeled ground-truth annotations.</div>', unsafe_allow_html=True)
            st.button("Run an analysis", type="primary", key="evaluation_to_analyze",
                      icon=":material/monitoring:", on_click=lambda: st.session_state.update(nav_page="Analyze"))
        return
    cols = st.columns(5)
    measures = [("Frames processed", f"{r['frames']:,}", "Read from uploaded clip"),
                ("Person boxes", f"{r['people']:,}", "Confirmed boxes across analyzed frames"),
                ("Estimated people", f"{r['unique_people']:,}", "Approximate short-lived tracks"),
                ("Rule events", f"{len(r['incidents']):,}", "Generated by this run"),
                ("Processing speed", f"{r['fps']:.1f} FPS", f"{r.get('processing_seconds', 0):.1f}s total")]
    for col,(label,val,help_text) in zip(cols, measures):
        with col: st.metric(label,val,help=help_text)
    st.write("")
    activity_col, confidence_col = st.columns([1.35, 1], gap="large")
    with activity_col:
        st.markdown('<div class="section-title">Detection activity</div><div class="section-note">Person boxes counted on frames where the detector ran. Blank gaps are motion-first skipped frames.</div>', unsafe_allow_html=True)
        if r.get("frame_activity"):
            st.line_chart(pd.DataFrame(r["frame_activity"]).set_index("Frame"), height=260)
        else:
            st.info("No frame-level chart data is available for this run.")
    with confidence_col:
        st.markdown('<div class="section-title">Confidence distribution</div><div class="section-note">Counts of person boxes by model confidence band.</div>', unsafe_allow_html=True)
        bins = r.get("confidence_bins", {})
        if bins and sum(bins.values()):
            st.bar_chart(pd.DataFrame.from_dict(bins, orient="index", columns=["Boxes"]), height=260)
        else:
            st.info("No confirmed person boxes were recorded in this run.")
    if r.get("incidents"):
        st.markdown('<div class="section-title">Event distribution</div><div class="section-note">Actual incident categories produced by this run.</div>', unsafe_allow_html=True)
        event_counts = pd.Series([e["category"] for e in r["incidents"]]).value_counts().rename("Events")
        st.bar_chart(event_counts, height=190)
    st.markdown('<div class="section-title">Run details</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame([{"Measure":"Resolution","Value":f"{r['width']} × {r['height']}"},
                               {"Measure":"Frames processed","Value":f"{r['frames']:,}"},
                               {"Measure":"Source frame rate","Value":f"{r['source_fps']:.2f} FPS" if r['source_fps'] else "Unknown"},
                               {"Measure":"Measured processing rate","Value":f"{r['fps']:.2f} FPS"},
                               {"Measure":"Video duration","Value":f"{r['duration']:.1f} seconds" if r['duration'] else "Unknown"},
                               {"Measure":"Processing duration","Value":f"{r.get('processing_seconds', 0):.1f} seconds"}],
                              columns=["Measure","Value"]), hide_index=True, use_container_width=True)
    st.markdown('<div class="method-note"><strong>Evaluation limits</strong><br>These are runtime counts and model scores, not measured precision or recall. Accurate quality metrics require labeled people and event times for this same video. Track totals are approximate and can split or merge identities.</div>', unsafe_allow_html=True)


def render_settings():
    page_heading("System settings", "Understand the detector, review how this session is handled, and manage local session history.")
    model_col, rules_col = st.columns(2, gap="large")
    with model_col:
        st.markdown('<div class="section-title">Person detector</div><div class="section-note">Current model and processing behavior.</div>', unsafe_allow_html=True)
        st.markdown('<div class="surface"><strong>YOLOX-S · COCO person class</strong><p>Runs through OpenCV DNN on the CPU. The ONNX model downloads from OpenCV Zoo once per app host and is cached for later runs.</p><p>Motion-first checks can focus inference on your selected zone. Person-class and confidence filters decide whether a moving shape is counted.</p></div>', unsafe_allow_html=True)
        st.caption("Low-resolution, blurred, obstructed, or unusual-angle footage can still produce missed detections or false positives. Review evidence before acting.")
    with rules_col:
        st.markdown('<div class="section-title">Security rules</div><div class="section-note">Rules used by the next analysis.</div>', unsafe_allow_html=True)
        st.markdown('<div class="surface"><strong>Restricted zone</strong><p>A person detection whose box center falls inside the selected area can generate a zone event.</p><strong>Restricted hours</strong><p>When enabled, detections during the configured clip-time window can generate an event.</p><strong>Extended presence</strong><p>A track that remains visible beyond the chosen duration can generate a loitering event.</p></div>', unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="section-title">Session data</div><div class="section-note">Current counts and retention behavior.</div>',unsafe_allow_html=True)
    st.markdown(f'<div class="run-summary"><div><span>VIDEOS ANALYZED</span><strong>{st.session_state.videos_processed}</strong></div><div><span>EVENTS RECORDED</span><strong>{len(st.session_state.incidents)}</strong></div><div><span>RETENTION</span><strong>Current session</strong></div></div>', unsafe_allow_html=True)
    st.caption("Incident records and evidence are held in Streamlit session memory. Uploaded video is copied to a temporary file during processing and removed when the run ends. A cloud host processes the uploaded file on its service.")
    confirm_clear = st.checkbox("I understand this will remove all events and metrics from this session.", key="confirm_clear_history")
    if st.button("Clear session history", disabled=not confirm_clear):
        st.session_state.incidents=[]; st.session_state.videos_processed=0; st.session_state.people_total=0
        st.session_state.last_fps=None; st.session_state.last_run=None; st.session_state.latest_result=None
        st.success("Session history cleared.")


def main():
    configured = auth_configuration()
    demo_mode = bool(st.session_state.get("demo_mode", False))
    if not configured and not demo_mode:
        render_sign_in(False)
        st.stop()
    if configured and not demo_mode:
        try:
            authenticated = bool(st.user.is_logged_in)
        except Exception:
            authenticated = False
        if not authenticated:
            render_sign_in(True)
            st.stop()

    pages = ["Overview", "Analyze", "Incidents", "Evaluation", "Settings"]
    icons = [":material/dashboard:", ":material/video_file:", ":material/shield:",
             ":material/monitoring:", ":material/settings:"]
    current = st.session_state.get("nav_page", st.session_state.get("page", "Overview"))
    if current not in pages:
        current = "Overview"
    # Page state is independent of widget state: each button navigates with
    # a callback before the next run, just like the original radio navigation.
    st.session_state.nav_page = current
    st.session_state.page = current
    brand_col, nav_col, status_col = st.columns([1.32, 5.05, 1.24], vertical_alignment="center", gap="medium")
    with brand_col:
        st.markdown('<div class="brand"><div class="brand-mark">◉</div><div><div class="brand-name">Sentinel-Z</div><div class="brand-sub">Video intelligence</div></div></div>', unsafe_allow_html=True)
    with nav_col:
        with st.container(key="product_nav"):
            tabs = st.columns(len(pages), gap="small")
            for tab, name, icon in zip(tabs, pages, icons):
                with tab:
                    st.button(
                        name, icon=icon, key=f"nav_{name.lower()}",
                        type="primary" if current == name else "secondary",
                        use_container_width=True,
                        on_click=lambda target=name: st.session_state.update(nav_page=target),
                    )
    with status_col:
        with st.container(key="session_control"):
            if demo_mode:
                st.markdown('<div class="session-pill"><span class="session-dot"></span>Guest session</div>', unsafe_allow_html=True)
                st.button("Exit workspace", on_click=lambda: st.session_state.update(demo_mode=False), key="exit_demo", use_container_width=True)
            else:
                st.caption(f"Signed in · {signed_in_name()}")
                st.button("Sign out", on_click=st.logout, key="signout", use_container_width=True)
    st.markdown('<div class="nav-rule"></div>', unsafe_allow_html=True)
    page = current
    settings={}
    if page=="Overview": render_overview()
    elif page=="Analyze": render_analysis(settings)
    elif page=="Incidents": render_incidents()
    elif page=="Evaluation": render_evaluation()
    else: render_settings()


main()
