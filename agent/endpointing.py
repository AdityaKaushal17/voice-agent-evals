"""Raise the endpointing delays while the caller is giving identity details (Option A).

`AGENT_IDENTITY_MIN_DELAY` sets the endpointing minimum used while the caller gives identity
details; 0 turns the window off (the shipped defaults, min 0.3 s / max 1.5 s, apply). The window
covers every turn until verification succeeds. Min and max are always set together with
max >= min, and the configured values are restored when verify_identity succeeds.
"""


def identity_endpointing(settings) -> dict:
    """Endpointing options for the identity window: raise the minimum, keep max >= min."""
    delay = settings.identity_min_delay
    return {"min_delay": delay, "max_delay": max(delay, settings.max_endpointing_delay)}


def restore_endpointing(settings) -> dict:
    """The caller's configured endpointing, restored once identity passes."""
    return {
        "min_delay": settings.min_endpointing_delay,
        "max_delay": settings.max_endpointing_delay,
    }


def arm_identity_window(session, state, settings) -> None:
    """If the window is on, raise the delays now and restore them when verify_identity succeeds."""
    if settings.identity_min_delay <= 0:
        return  # window off: shipped defaults apply unchanged
    session.update_options(endpointing_opts=identity_endpointing(settings))
    state.on_verified = lambda: session.update_options(
        endpointing_opts=restore_endpointing(settings)
    )
