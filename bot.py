import os, json, time, requests
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta

# ================= CONFIG (Irfan Pro v7.3 Multi-TF) =================
TIMEFRAMES = ["5m", "15m"]
TF_SEC     = {"5m": 300, "15m": 900}

WATCHLIST = [
    {"label": "BTC",    "candidates": ["BTCUSD"],                        "tp_5m": 0.40, "tp_15m": 1.20},
    {"label": "GOLD",   "candidates": ["XAUUSD", "PAXGUSD", "XAUTUSD"],  "tp_5m": 0.30, "tp_15m": 0.60},
    {"label": "SILVER", "candidates": ["XAGUSD", "KAGUSD", "SILVERUSD"], "tp_5m": 0.40, "tp_15m": 0.80},
]

EXIT_MODE  = "Fixed TP"     # "Fixed TP" ya "ST Trail"
VOL_MODE   = "Prev Candle"  # "Prev Candle" ya "20 SMA"
MIN_ADX    = 20.0           # 0.0 = Sirf Rising
MAX_WAIT   = 5              # C1 ke baad max wait candles

TAKER_RATE = 0.00059        # 0.05% + 18% GST
MAKER_RATE = 0.000236       # 0.02% + 18% GST
STATE_FILE = "state.json"

TG_TOKEN   = os.getenv("TELEGRAM_BOT_TOKEN", "")
TG_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
IST        = timezone(timedelta(hours=5, minutes=30))
# ====================================================================


def send_tg(msg):
    if not TG_TOKEN or not TG_CHAT_ID:
        print("[TG MISSING]\n" + msg)
        return
    url = f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage"
    try:
        r = requests.post(url, json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=15)
        if not r.ok:
            print("TG Error:", r.text)
    except Exception as e:
        print("TG Exception:", e)


def fetch_candles(symbol, tf, bars=260):
    tf_sec = TF_SEC[tf]
    now = int(time.time())
    start = now - (bars * tf_sec)
    try:
        r = requests.get(
            "https://api.india.delta.exchange/v2/history/candles",
            params={"resolution": tf, "symbol": symbol, "start": start, "end": now},
            timeout=20,
        ).json()
    except Exception as e:
        print(f"{symbol} ({tf}) fetch error:", e)
        return pd.DataFrame()
    if not r.get("success") or not r.get("result"):
        return pd.DataFrame()
    df = pd.DataFrame(r["result"])
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df["time"] = df["time"].astype(int)
    df = df.drop_duplicates("time").sort_values("time").reset_index(drop=True)
    df = df[df["time"] + tf_sec <= now - 2].reset_index(drop=True)
    return df


def rma(series, length):
    v = series.to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    if len(v) < length:
        return pd.Series(out, index=series.index)
    out[length - 1] = np.nanmean(v[:length])
    a = 1.0 / length
    for i in range(length, len(v)):
        out[i] = a * v[i] + (1.0 - a) * out[i - 1]
    return pd.Series(out, index=series.index)


def add_indicators(df):
    h, l, c, v = df["high"], df["low"], df["close"], df["volume"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)

    df["kcMid"] = c.ewm(span=20, adjust=False).mean()
    kr = tr.ewm(span=20, adjust=False).mean()
    df["kcUp"] = df["kcMid"] + kr
    df["kcDn"] = df["kcMid"] - kr

    atr10 = rma(tr, 10).to_numpy()
    hl2 = ((h + l) / 2.0).to_numpy()
    cl = c.to_numpy()
    ub = hl2 + 2.0 * atr10
    lb = hl2 - 2.0 * atr10
    sd = np.ones(len(df), dtype=int)
    st_val = np.full(len(df), np.nan)
    for i in range(1, len(df)):
        if np.isnan(atr10[i - 1]):
            continue
        if not (lb[i] > lb[i - 1] or cl[i - 1] < lb[i - 1]):
            lb[i] = lb[i - 1]
        if not (ub[i] < ub[i - 1] or cl[i - 1] > ub[i - 1]):
            ub[i] = ub[i - 1]
        sd[i] = (-1 if cl[i] > ub[i] else 1) if sd[i - 1] == 1 else (1 if cl[i] < lb[i] else -1)
        st_val[i] = lb[i] if sd[i] == -1 else ub[i]

    df["stVal"] = st_val
    df["stBull"] = sd == -1
    df["stBear"] = sd == 1

    d = c.diff()
    df["rsi"] = 100.0 - (100.0 / (1.0 + rma(d.clip(lower=0), 14) / rma((-d).clip(lower=0), 14).replace(0, np.nan)))

    um, dm = h.diff(), -l.diff()
    atr14 = rma(tr, 14).replace(0, np.nan)
    pdi = 100.0 * rma(pd.Series(np.where((um > dm) & (um > 0), um, 0.0), index=df.index), 14) / atr14
    mdi = 100.0 * rma(pd.Series(np.where((dm > um) & (dm > 0), dm, 0.0), index=df.index), 14) / atr14
    df["adx"] = rma((100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)).fillna(0.0), 14)
    df["volSma"] = v.rolling(20).mean()
    return df


def run_v73_engine(df, tp_pct):
    pos = 0
    ent = tp = tp_dist = act_h = act_l = None
    wait_b = wait_s = False
    w_bars = 0
    events = []

    for i in range(40, len(df)):
        r, r1 = df.iloc[i], df.iloc[i - 1]
        vol_ok = (r["volume"] > r1["volume"]) if VOL_MODE == "Prev Candle" else (r["volume"] > r["volSma"])
        adx_ok = (r["adx"] > r1["adx"]) and (r["adx"] >= MIN_ADX)

        if pos != 0:
            wait_b = wait_s = False
            is_b = pos == 1
            hit_tp = (EXIT_MODE == "Fixed TP") and ((r["high"] >= tp) if is_b else (r["low"] <= tp))
            hit_sl = r["stBear"] if is_b else r["stBull"]
            if hit_tp or hit_sl:
                pnl = tp_dist if hit_tp else ((r["close"] - ent) if is_b else (ent - r["close"]))
                fee = (ent * TAKER_RATE + tp * MAKER_RATE) if hit_tp else ((ent + r["close"]) * TAKER_RATE)
                events.append({
                    "time": int(r["time"]),
                    "type": "TP" if hit_tp else "EXIT",
                    "side": "BUY" if is_b else "SELL",
                    "entry": ent,
                    "exit": tp if hit_tp else r["close"],
                    "gross": pnl,
                    "net": pnl - fee,
                })
                pos = 0
                ent = tp = tp_dist = None
        else:
            enter_now, new_dir = False, 0
            if wait_b:
                w_bars += 1
                if r["close"] < r["kcMid"] or w_bars > MAX_WAIT:
                    wait_b, act_h = False, None
                elif r["stBull"] and r["close"] > r["open"] and r["close"] > act_h and r["rsi"] >= 60.0 and adx_ok and vol_ok:
                    enter_now, new_dir, wait_b, act_h = True, 1, False, None

            if not enter_now and wait_s:
                w_bars += 1
                if r["close"] > r["kcMid"] or w_bars > MAX_WAIT:
                    wait_s, act_l = False, None
                elif r["stBear"] and r["close"] < r["open"] and r["close"] < act_l and r["rsi"] <= 40.0 and adx_ok and vol_ok:
                    enter_now, new_dir, wait_s, act_l = True, -1, False, None

            if enter_now:
                pos = new_dir
                ent = r["close"]
                tp_dist = ent * (tp_pct / 100.0)
                tp = ent + tp_dist if new_dir == 1 else ent - tp_dist
                events.append({
                    "time": int(r["time"]),
                    "type": "BUY" if new_dir == 1 else "SELL",
                    "side": "BUY" if new_dir == 1 else "SELL",
                    "entry": ent,
                    "tp": tp,
                    "sl": r["stVal"],
                    "rsi": r["rsi"],
                    "adx": r["adx"],
                })
            else:
                if not wait_b and r["close"] > r["open"] and r["close"] > r["kcUp"] and r["rsi"] >= 60.0:
                    wait_b, wait_s, act_h, act_l, w_bars = True, False, r["high"], None, 0
                elif not wait_s and r["close"] < r["open"] and r["close"] < r["kcDn"] and r["rsi"] <= 40.0:
                    wait_s, wait_b, act_l, act_h, w_bars = True, False, r["low"], None, 0

    return events, pos, ent, tp


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def fmt_ist(ts):
    return datetime.fromtimestamp(ts, tz=IST).strftime("%d-%b %I:%M %p IST")


def main():
    state = load_state()
    changed = False
    sync_lines = []
    missing_labels = []

    for item in WATCHLIST:
        active_sym = None
        cached_5m = None
        for cand in item["candidates"]:
            df_test = fetch_candles(cand, "5m", bars=260)
            if len(df_test) >= 60:
                active_sym = cand
                cached_5m = df_test
                break

        if not active_sym:
            missing_labels.append(item["label"])
            print(f"{item['label']}: Symbol not found on Delta India {item['candidates']}")
            continue

        for tf in TIMEFRAMES:
            tf_sec = TF_SEC[tf]
            tp_pct = item[f"tp_{tf}"]
            key = f"{active_sym}_{tf}"

            df = cached_5m if tf == "5m" else fetch_candles(active_sym, tf, bars=260)
            if len(df) < 60:
                print(f"{key}: Not enough candles")
                continue

            df = add_indicators(df)
            events, pos, ent, tp = run_v73_engine(df, tp_pct)
            last_candle_ts = int(df.iloc[-1]["time"])

            if key not in state:
                state[key] = {"last_alert_ts": last_candle_ts}
                changed = True
                st = f"Active {'BUY' if pos == 1 else 'SELL'} @ {ent:.2f}" if pos != 0 else "SCANNING"
                sync_lines.append(f"• <b>{active_sym} ({tf})</b> | TP {tp_pct}% | {st}")
                continue

            last_sent = state[key].get("last_alert_ts", 0)
            new_events = [e for e in events if e["time"] > last_sent and (last_candle_ts - e["time"]) <= 2 * tf_sec]

            for ev in new_events:
                t_str = fmt_ist(ev["time"] + tf_sec)
                if ev["type"] in ("BUY", "SELL"):
                    icon = "🟢" if ev["type"] == "BUY" else "🔴"
                    tp_line = f"🎯 Target ({tp_pct}%): <code>{ev['tp']:.2f}</code>\n" if EXIT_MODE == "Fixed TP" else "🎯 Mode: ST Trail\n"
                    msg = (
                        f"{icon} <b>{ev['type']} ENTRY — {active_sym} ({tf})</b>\n"
                        f"━━━━━━━━━━━━━━━\n"
                        f"💰 Entry: <code>{ev['entry']:.2f}</code>\n"
                        f"{tp_line}"
                        f"🛡 ST SL Ref: <code>{ev['sl']:.2f}</code> (Close basis)\n"
                        f"📊 RSI: <b>{ev['rsi']:.1f}</b> | ADX: <b>{ev['adx']:.1f} ▲</b>\n"
                        f"🕒 {t_str}"
                    )
                else:
                    icon = "✅" if ev["net"] >= 0 else "⚠️"
                    title = "TP HIT" if ev["type"] == "TP" else "ST EXIT"
                    msg = (
                        f"{icon} <b>{title} ({ev['side']}) — {active_sym} ({tf})</b>\n"
                        f"━━━━━━━━━━━━━━━\n"
                        f"📥 Entry: <code>{ev['entry']:.2f}</code>\n"
                        f"📤 Exit: <code>{ev['exit']:.2f}</code>\n"
                        f"📈 Gross: <b>{ev['gross']:+.2f} pts</b>\n"
                        f"💵 Net (Fee+GST): <b>{ev['net']:+.2f} pts</b>\n"
                        f"🕒 {t_str}"
                    )
                send_tg(msg)
                state[key]["last_alert_ts"] = ev["time"]
                changed = True

            print(f"{key} | Last: {fmt_ist(last_candle_ts)} | Pos: {pos} | Alerts: {len(new_events)}")

    if sync_lines:
        msg = "🤖 <b>Irfan Pro v7.3 Multi-TF Synced</b>\n━━━━━━━━━━━━━━━\n" + "\n".join(sync_lines)
        if missing_labels:
            msg += f"\n\n⚠️ Symbol check karein: {', '.join(missing_labels)}"
        send_tg(msg)

    if changed:
        save_state(state)


if __name__ == "__main__":
    main()
