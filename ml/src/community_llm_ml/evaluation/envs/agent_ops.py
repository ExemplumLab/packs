from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from community_llm_ml.evaluation.environment import Environment

FIXTURES = Path(__file__).parent / "fixtures" / "agent_ops.json"
STATUSES = ("open", "in_progress", "blocked", "closed")
PRIORITIES = ("low", "normal", "high")


class AgentOpsEnvironment(Environment):
    """A deterministic service-operations world.

    Context keys:
      update_policy: "ok" | "rate_limit_once" | "conflict_once"
        the first update call returns a retryable error, then succeeds.

    The fixture is a synthetic service snapshot (accounts, items, events). No network, no clock,
    no random ids: created items are numbered from 201 in call order.
    """

    name = "agent_ops"

    def __init__(self, context: dict[str, Any] | None = None) -> None:
        super().__init__(context)
        snapshot = json.loads(FIXTURES.read_text())
        self.capture: str = snapshot["capture"]
        self.accounts: dict[str, dict[str, Any]] = {
            account["id"]: dict(account) for account in snapshot["accounts"]
        }
        self.items: dict[str, dict[str, Any]] = {
            item["id"]: dict(item) for item in snapshot["items"]
        }
        self.events: list[dict[str, Any]] = [dict(event) for event in snapshot["events"]]
        self.created = 0
        self._policy_fired = False

    def tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_items",
                    "description": (
                        "List service items, optionally filtered by status, owner, priority, or a "
                        "case-insensitive title query. Results are sorted by id."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "status": {"type": "string", "enum": list(STATUSES)},
                            "owner": {"type": "string"},
                            "priority": {"type": "string", "enum": list(PRIORITIES)},
                            "query": {"type": "string"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_item",
                    "description": "Read one service item by id.",
                    "parameters": {
                        "type": "object",
                        "properties": {"id": {"type": "string"}},
                        "required": ["id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_events",
                    "description": "Read the event history for one item, oldest first.",
                    "parameters": {
                        "type": "object",
                        "properties": {"item_id": {"type": "string"}},
                        "required": ["item_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_events",
                    "description": (
                        "Search event details across all items with a case-insensitive substring."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_item",
                    "description": "Create a service item for an existing account.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "owner": {"type": "string"},
                            "priority": {"type": "string", "enum": list(PRIORITIES)},
                        },
                        "required": ["title", "owner"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "update_item",
                    "description": (
                        "Change an item's status or owner. Closed items can only be reopened "
                        "(status open); their owner cannot be changed."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "status": {"type": "string", "enum": list(STATUSES)},
                            "owner": {"type": "string"},
                        },
                        "required": ["id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "add_note",
                    "description": "Append a note to an item's event history.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "body": {"type": "string"},
                        },
                        "required": ["id", "body"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_accounts",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]

    def _item(self, value: Any) -> dict[str, Any] | None:
        return self.items.get(str(value)) if value is not None else None

    def _event(self, item_id: str, event_type: str, actor: str, detail: str) -> None:
        self.events.append(
            {
                "item_id": item_id,
                "at": f"2026-12-13T{len(self.events) % 24:02d}:00:00Z",
                "type": event_type,
                "actor": actor,
                "detail": detail,
            }
        )

    def _policy_error(self) -> dict[str, Any] | None:
        policy = self.context.get("update_policy")
        if self._policy_fired:
            return None
        if policy == "rate_limit_once":
            self._policy_fired = True
            return {"error": "rate_limited", "retryable": True, "retry_after_seconds": 1}
        if policy == "conflict_once":
            self._policy_fired = True
            return {
                "error": "conflict",
                "retryable": True,
                "detail": "the item changed concurrently; retry the same update",
            }
        return None

    def _call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "list_items":
            status = arguments.get("status")
            owner = arguments.get("owner")
            priority = arguments.get("priority")
            query = str(arguments.get("query") or "").strip().lower()
            if status is not None and status not in STATUSES:
                return {"error": "invalid_status", "allowed": list(STATUSES)}
            if priority is not None and priority not in PRIORITIES:
                return {"error": "invalid_priority", "allowed": list(PRIORITIES)}
            rows = [
                item
                for item in self.items.values()
                if (status is None or item["status"] == status)
                and (owner is None or item["owner"] == owner)
                and (priority is None or item["priority"] == priority)
                and (not query or query in item["title"].lower())
            ]
            rows.sort(key=lambda item: item["id"])
            return {"items": [dict(row) for row in rows], "count": len(rows)}

        if name == "get_item":
            item = self._item(arguments.get("id"))
            if item is None:
                return {"error": "item_not_found", "id": arguments.get("id")}
            return dict(item)

        if name == "list_events":
            item = self._item(arguments.get("item_id"))
            if item is None:
                return {"error": "item_not_found", "id": arguments.get("item_id")}
            events = [event for event in self.events if event["item_id"] == item["id"]]
            events.sort(key=lambda event: event["at"])
            return {"item_id": item["id"], "events": events}

        if name == "search_events":
            query = str(arguments.get("query") or "").strip().lower()
            if not query:
                return {"error": "invalid_query"}
            matches = [
                dict(event)
                for event in self.events
                if query in str(event.get("detail", "")).lower()
            ]
            matches.sort(key=lambda event: (event["at"], event["item_id"]))
            return {"query": arguments.get("query"), "matches": matches, "count": len(matches)}

        if name == "create_item":
            title = str(arguments.get("title") or "").strip()
            owner = str(arguments.get("owner") or "")
            priority = arguments.get("priority", "normal")
            if len(title) < 3:
                return {"error": "invalid_title"}
            if owner not in self.accounts:
                return {"error": "account_not_found", "accounts": sorted(self.accounts)}
            if priority not in PRIORITIES:
                return {"error": "invalid_priority", "allowed": list(PRIORITIES)}
            self.created += 1
            item = {
                "id": f"AT-{200 + self.created}",
                "title": title,
                "status": "open",
                "owner": owner,
                "priority": priority,
                "created_at": "2026-12-13T09:00:00Z",
            }
            self.items[item["id"]] = item
            self._event(item["id"], "created", "system", "created")
            return dict(item)

        if name == "update_item":
            item = self._item(arguments.get("id"))
            if item is None:
                return {"error": "item_not_found", "id": arguments.get("id")}
            status = arguments.get("status")
            owner = arguments.get("owner")
            reopening = item["status"] == "closed" and status == "open" and "owner" not in arguments
            if item["status"] == "closed" and not reopening:
                return {"error": "item_closed", "id": item["id"]}
            policy = self._policy_error()
            if policy is not None:
                return policy
            if status is None and owner is None:
                return {"error": "no_changes", "id": item["id"]}
            if status is not None and status not in STATUSES:
                return {"error": "invalid_status", "allowed": list(STATUSES)}
            if owner is not None and owner not in self.accounts:
                return {"error": "account_not_found", "accounts": sorted(self.accounts)}
            if status is not None:
                item["status"] = status
                self._event(item["id"], "status_changed", "agent", status)
            if owner is not None:
                item["owner"] = owner
                self._event(item["id"], "assigned", "agent", owner)
            return dict(item)

        if name == "add_note":
            item = self._item(arguments.get("id"))
            if item is None:
                return {"error": "item_not_found", "id": arguments.get("id")}
            body = str(arguments.get("body") or "").strip()
            if not body:
                return {"error": "invalid_body"}
            self._event(item["id"], "note", "agent", body)
            return {"item_id": item["id"], "noted": True, "body": body}

        if name == "list_accounts":
            return {"accounts": [dict(account) for account in self.accounts.values()]}

        return {"error": "unknown_tool", "tool": name}
