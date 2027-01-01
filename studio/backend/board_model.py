"""Identify printed U-slot workstations without conflating their drawings."""

from typing import Literal

PrintedLayout = Literal["r1", "r2"]
PRINTED_MODELS: dict[str, PrintedLayout] = {"u_r1": "r1", "u_r2": "r2"}


def is_printed(table: dict | None) -> bool:
    """Both revisions use nine printed tags, numbered drops and the same arm mount."""
    return isinstance(table, dict) and table.get("board_model") in PRINTED_MODELS


def board_label(table: dict | None) -> str:
    """Use the actual survey revision in motion status and review prompts."""
    if not table or not is_printed(table):
        return "开放桌面"
    return PRINTED_MODELS[table["board_model"]].upper() + " 实体板"
