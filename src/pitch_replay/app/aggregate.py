"""Team-level stats per chunk, and combined across a live session's chunks.

Chunks are extracted independently, so "home" in one chunk may be "away" in
the next. Teams are matched to a reference chunk by measured kit colour;
chunks that cannot be matched are left out rather than guessed.
"""

from ..colours import delta_e
from ..stats import possession, summary
from ..tracking import DEFAULT_TEAM_COLOURS, Clip

ROLES = ("home", "away")
MEANS = {
    "mean_width_m": "frames_measured",
    "mean_length_m": "frames_measured",
    "mean_area_m2": "frames_measured",
    "mean_line_height_m": "line_frames",
    "mean_space_share": "space_frames",
}


def chunk_stats(clip: Clip) -> dict:
    result = summary(clip)
    owners = possession(clip).owner_role.value_counts()
    sprints = {role: 0 for role in ROLES}
    for track in result["tracks"].values():
        if track["role"] in sprints:
            sprints[track["role"]] += track["sprints"]
    return {
        "colours": {"home": clip.meta.home.colour, "away": clip.meta.away.colour},
        "possession_frames": {role: int(owners.get(role, 0)) for role in ROLES},
        "passes": result["pass_count"],
        "teams": result["teams"],
        "sprints": sprints,
        "frames": int(clip.meta.n_frames),
    }


def is_fallback(chunk: dict) -> bool:
    """Kit colours were not measured: extract fell back to the defaults."""
    return all(
        chunk["colours"][role].upper() == DEFAULT_TEAM_COLOURS[role].upper()
        for role in ROLES
    )


def align(reference: dict, chunk: dict, min_margin: float = 10.0) -> bool | None:
    """False: same order as the reference; True: swapped; None: can't tell."""
    ref, col = reference["colours"], chunk["colours"]
    same = delta_e(ref["home"], col["home"]) + delta_e(ref["away"], col["away"])
    swapped = delta_e(ref["home"], col["away"]) + delta_e(ref["away"], col["home"])
    if abs(same - swapped) < min_margin:
        return None
    return swapped < same


def _oriented(chunk: dict, swapped: bool) -> dict:
    if not swapped:
        return chunk
    flip = lambda d: {"home": d["away"], "away": d["home"]}  # noqa: E731
    return {
        **chunk,
        **{
            k: flip(chunk[k])
            for k in ("colours", "possession_frames", "passes", "teams", "sprints")
        },
    }


def combine(chunks: list[tuple[int, dict]]) -> dict:
    reference = next(((i, c) for i, c in chunks if not is_fallback(c)), None)
    included, excluded, oriented = [], [], []
    for i, c in chunks:
        swapped = (
            None if reference is None or is_fallback(c) else align(reference[1], c)
        )
        if swapped is None:
            excluded.append(i)
        else:
            included.append(i)
            oriented.append(_oriented(c, swapped))

    def total(key):
        return {role: sum(c[key][role] for c in oriented) for role in ROLES}

    owned = total("possession_frames")
    owned_sum = sum(owned.values())
    teams = {}
    for role in ROLES:
        teams[role] = {}
        for mean, weight_key in MEANS.items():
            pairs = [
                (c["teams"][role][mean], c["teams"][role][weight_key])
                for c in oriented
                if c["teams"][role][mean] is not None and c["teams"][role][weight_key]
            ]
            weight = sum(w for _, w in pairs)
            teams[role][mean] = (
                sum(v * w for v, w in pairs) / weight if weight else None
            )
    return {
        "reference": None if reference is None else reference[0],
        "colours": None if reference is None else reference[1]["colours"],
        "included": included,
        "excluded": excluded,
        "possession_share": {r: owned[r] / owned_sum for r in ROLES}
        if owned_sum
        else None,
        "passes": total("passes"),
        "sprints": total("sprints"),
        "teams": teams,
    }
