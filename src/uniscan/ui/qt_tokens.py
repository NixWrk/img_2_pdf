"""Archive presentation tokens shared by native widgets and painted content."""


def archive_tokens(dark=False):
    """Return a fresh palette; document pixels are never recolored by these tokens."""
    if dark:
        return {
            "chrome": "#252C28", "surface": "#303933", "line": "#49564C",
            "text": "#EDF0E8", "muted": "#B6C2B6", "accent": "#A2CCB6",
            "selection": "#3B5144", "hover": "#37443B", "disabled": "#A2ACA3",
            "primary": "#315E4C", "primary_hover": "#3B705A", "primary_text": "#FFFFFF",
            "selected_text": "#18271F",
            "canvas": "#191D1B", "canvas_text": "#BCC7BF", "scroll": "#839587",
            "geometry": "#A2CCB6", "geometry_edge": "#18271F",
            "warning": "#E5C28A", "error": "#F2AAA0",
        }
    return {
        "chrome": "#F5F2EB", "surface": "#EAE5DA", "line": "#CCCFC3",
        "text": "#27352F", "muted": "#58625B", "accent": "#315E4C",
        "selection": "#E0E9DE", "hover": "#E8EBDD", "disabled": "#687268",
        "primary": "#315E4C", "primary_hover": "#254B3B", "primary_text": "#FFFFFF",
        "selected_text": "#FFFFFF",
        "canvas": "#D8D5CD", "canvas_text": "#465149", "scroll": "#7B847B",
        "geometry": "#315E4C", "geometry_edge": "#FFFFFF",
        "warning": "#805413", "error": "#9D352D",
    }
