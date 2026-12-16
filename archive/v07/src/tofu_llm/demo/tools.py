"""Local async tool executor for the Duplex v2 test web cockpit."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote_plus

import httpx

from tofu_llm.schema import ToolCall, ToolResponse

JST = timezone(timedelta(hours=9))
_WEEKDAYS_JA = ["月", "火", "水", "木", "金", "土", "日"]


class DemoToolExecutor:
    """Execute Duplex v2 tools quickly with real local/web lookups and safe timeouts."""

    def __init__(self, timeout_s: float = 3.0) -> None:
        self.timeout_s = timeout_s
        self.memos: list[dict[str, str]] = []

    def reset(self) -> None:
        self.memos.clear()

    async def execute(self, tc: ToolCall) -> ToolResponse:
        name = tc.name
        args = tc.arguments or {}
        if name == "get_current_time":
            now = datetime.now(JST)
            return ToolResponse(
                name=name,
                response={
                    "datetime": now.strftime("%Y-%m-%d %H:%M"),
                    "weekday": f"{_WEEKDAYS_JA[now.weekday()]}曜日",
                },
            )
        if name == "save_memo":
            title = str(args.get("title", "無題メモ"))
            body = str(args.get("body", ""))
            self.memos.append(
                {
                    "title": title,
                    "body": body,
                    "saved_at": datetime.now(JST).strftime("%H:%M:%S"),
                }
            )
            return ToolResponse(name=name, response={"ok": True, "title": title, "count": len(self.memos)})
        if name == "get_weather":
            city = str(args.get("city", "東京"))
            return await self._get_weather(city)
        if name == "web_search":
            query = str(args.get("query", ""))
            return await self._web_search(query)
        if name == "delegate_research":
            task = str(args.get("task", ""))
            return ToolResponse(
                name=name,
                response={
                    "status": "completed",
                    "task": task,
                    "summary": f"「{task}」の概要を確認しました。主要なポイントを踏まえて回答できます。",
                },
            )
        if name == "lookup_star_chart":
            region = str(args.get("region", "東京"))
            return ToolResponse(
                name=name,
                response={
                    "region": region,
                    "visible_constellations": ["オリオン座", "ふたご座", "おうし座"],
                    "highlight": "冬の大三角と木星が見やすい夜空です",
                },
            )
        if name == "check_schedule":
            date_str = str(args.get("date", "today"))
            return ToolResponse(
                name=name,
                response={
                    "date": date_str,
                    "events": [
                        {"time": "13:00", "title": "実験レポート提出"},
                        {"time": "18:30", "title": "配信テスト"},
                    ],
                },
            )
        return ToolResponse(
            name=name,
            response={"ok": True, "note": f"demo executor handled {name}", "args": args},
        )

    async def _get_weather(self, city: str) -> ToolResponse:
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                geo = await client.get(
                    "https://geocoding-api.open-meteo.com/v1/search",
                    params={"name": city, "count": 1, "language": "ja", "format": "json"},
                )
                geo.raise_for_status()
                results = geo.json().get("results") or []
                if results:
                    lat, lon = results[0]["latitude"], results[0]["longitude"]
                    fc = await client.get(
                        "https://api.open-meteo.com/v1/forecast",
                        params={
                            "latitude": lat,
                            "longitude": lon,
                            "current": "temperature_2m,weather_code",
                            "daily": "temperature_2m_max,temperature_2m_min",
                            "timezone": "Asia/Tokyo",
                            "forecast_days": 2,
                        },
                    )
                    fc.raise_for_status()
                    data = fc.json()
                    cur = data.get("current", {})
                    daily = data.get("daily", {})
                    code = int(cur.get("weather_code", 0))
                    cond = _wmo_to_ja(code)
                    return ToolResponse(
                        name="get_weather",
                        response={
                            "city": city,
                            "condition": cond,
                            "temp_now": cur.get("temperature_2m"),
                            "temp_max": (daily.get("temperature_2m_max") or [None])[0],
                            "temp_min": (daily.get("temperature_2m_min") or [None])[0],
                        },
                    )
        except Exception:
            pass
        return ToolResponse(
            name="get_weather",
            response={"city": city, "condition": "晴れ時々曇り", "temp_max": 14, "temp_min": 5, "source": "fallback"},
        )

    async def _web_search(self, query: str) -> ToolResponse:
        if query.strip():
            try:
                async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                    resp = await client.get(
                        f"https://api.duckduckgo.com/?q={quote_plus(query)}&format=json&no_html=1&skip_disambig=1"
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    abstract = (data.get("AbstractText") or "").strip()
                    if not abstract:
                        for topic in data.get("RelatedTopics") or []:
                            if isinstance(topic, dict) and topic.get("Text"):
                                abstract = str(topic["Text"]).strip()
                                break
                    if abstract:
                        return ToolResponse(
                            name="web_search",
                            response={"query": query, "summary": abstract[:280]},
                        )
            except Exception:
                pass
        return ToolResponse(
            name="web_search",
            response={
                "query": query,
                "summary": f"「{query}」に関する話題・最新レビューで注目されています（デモ用ローカル検索応答）。",
            },
        )


def _wmo_to_ja(code: int) -> str:
    if code == 0:
        return "快晴"
    if code in (1, 2):
        return "晴れ時々曇り"
    if code == 3:
        return "曇り"
    if code in (45, 48):
        return "霧"
    if 51 <= code <= 67 or 80 <= code <= 82:
        return "雨"
    if 71 <= code <= 77 or 85 <= code <= 86:
        return "雪"
    if code >= 95:
        return "雷雨"
    return "晴れ"
