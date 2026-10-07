"""Shared native desktop tokens, expressed in CustomTkinter's existing theme system."""

import customtkinter as ctk

SURFACE = ("#f3f4f6", "#17191d")
PANEL = ("#ffffff", "#202328")
CANVAS = ("#e7e9ed", "#111317")
TEXT = ("#20242b", "#f0f2f5")
MUTED = ("#555d69", "#abb2be")
BORDER = ("#d4d8df", "#3d444f")
ACCENT = ("#205ea8", "#2969ae")
ACCENT_HOVER = ("#194e8b", "#225a98")
WARNING = ("#875200", "#edb96d")
ERROR = ("#a82525", "#f39a9a")


def ui_font(size: int = 13, weight: str = "normal") -> ctk.CTkFont:
    return ctk.CTkFont(family="Segoe UI", size=size, weight=weight)


def theme_color(value: tuple[str, str]) -> str:
    return value[1 if ctk.get_appearance_mode() == "Dark" else 0]
