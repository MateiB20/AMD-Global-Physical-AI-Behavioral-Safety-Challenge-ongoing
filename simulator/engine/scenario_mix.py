"""Versioned population, fixed before labels or model comparisons."""
MULT={'crossing_left':2,'crossing_right':2,'merging':1,'passing':1,'following':1,'moving_away':1,'delayed_crossing':2,'turning_away':1,'sustained_crossing':4,'late_crossing':3,'hesitant_crossing':3,'weaving_merge':3}
FAMILIES=list(MULT)
HARD={'sustained_crossing','late_crossing','hesitant_crossing','weaving_merge'}
assert sum(MULT.values())==24
