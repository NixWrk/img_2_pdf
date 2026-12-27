"""Archive presentation tokens shared by native widgets and painted content."""


def archive_tokens(dark=False):
    """Return a fresh palette; document pixels are never recolored by these tokens."""
    if dark:
        return {
            "chrome": "#202725",
            "panel": "#262E2B",
            "surface": "#323C38",
            "line": "#414D48",
            "text": "#F0F4EF",
            "muted": "#B6C3BC",
            "accent": "#91DEC0",
            "selection": "#24493E",
            "hover": "#314039",
            "disabled": "#A4B3AA",
            "primary": "#197358",
            "primary_hover": "#147C5C",
            "primary_text": "#FFFFFF",
            "selected_text": "#18271F",
            "canvas": "#121715",
            "canvas_text": "#C7D3CC",
            "scroll": "#82948A",
            "geometry": "#91DEC0",
            "geometry_edge": "#18271F",
            "warning": "#E5C28A",
            "warning_surface": "#3B3428",
            "error": "#F2AAA0",
        }
    return {
        "chrome": "#F7F7F2",
        "panel": "#FFFEFA",
        "surface": "#EFF1EB",
        "line": "#D2D9D2",
        "text": "#1B3029",
        "muted": "#53645D",
        "accent": "#11654E",
        "selection": "#D8EEE4",
        "hover": "#E9F1EB",
        "disabled": "#5F7066",
        "primary": "#12634D",
        "primary_hover": "#0A503E",
        "primary_text": "#FFFFFF",
        "selected_text": "#FFFFFF",
        "canvas": "#DEE3DE",
        "canvas_text": "#41534C",
        "scroll": "#7E8F85",
        "geometry": "#11654E",
        "geometry_edge": "#FFFFFF",
        "warning": "#805413",
        "warning_surface": "#FFF3DC",
        "error": "#9D352D",
    }
