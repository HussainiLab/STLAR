"""
Launcher: sets sys.path correctly then runs spatial_analysis_all_phases.py
Must be placed inside spatial_mapper/src/ so Python sets sys.path[0] there.
"""
import sys, os
# sys.path[0] is already spatial_mapper/src because THIS file lives there
# All core.* imports will resolve correctly from here
exec(open(__file__.replace('launcher.py', 'spatial_analysis_all_phases.py')).read())
