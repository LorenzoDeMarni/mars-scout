"""Rover limits and map settings shared by the planner's data pipeline.

Values marked "assumption" are ours, chosen to be conservative and documented in the app's
"How it works" panel. Everything else comes from NASA/JPL.
"""

MARS_RADIUS_M = 3_396_190  # sphere used by the MSL Gale DEM's equirectangular projection

# Map area: the part of Mount Sharp Curiosity drove through between these sols.
SOL_FIRST, SOL_LAST = 4000, 5073
AREA_M = 4000  # square window, metres a side

# Planning grid. Curiosity is about 3 m long and 2.7 m wide, so one cell is about one rover footprint.
CELL_M = 4
PATCH_M = 6  # each cell is judged on a 6 m patch centred on it (cells overlap, so nothing falls between them)

# Tilt. NASA designed Curiosity to withstand a 45 degree tilt without tipping over. In this area its
# steepest measured tilt is 24 degrees, so a 25 degree driving limit keeps a wide safety margin while still
# allowing every slope Curiosity actually drove here. (assumption)
SLOPE_LIMIT_DEG = 25.0
SLOPE_CAUTION_DEG = 15.0  # (assumption)

# Steps. Curiosity's wheels are 50 cm across and it can climb obstacles about 65 cm high. A 1 m DEM can't
# see single rocks, but it does see ledges and scarps. Steps are measured with the patch's tilt removed, which
# reads a sharp ledge at about three quarters of its height, so 0.5 m here is a ledge of roughly 0.65 m.
# Checked against Curiosity's real drive: 345 of its 346 positions in this area are within one cell of ground
# this rates drivable (the exception is on the map's edge). (assumption)
STEP_LIMIT_M = 0.5

# The sign of NASA's roll and pitch angles relative to the standard aerospace convention used in stereo.level().
# Settled with data, not assumed: at 78 stops, the stereo ground 3-9 m ahead was levelled both ways and compared
# with the orbital elevation map at the same spot. As given (+1): uphill direction agrees (median cosine 0.99),
# slope correlation 0.76, 1.7 deg apart on average. Flipped (-1): uphill points the opposite way (-0.85), r 0.28.
ATTITUDE_SIGN = 1
