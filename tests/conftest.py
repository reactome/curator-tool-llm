"""Every test runs offline: the per-reaction details step (services/reaction_details.py) would otherwise create a real
model. Tests of that step pass a fake model to it directly."""
import os

os.environ['DETAILS'] = '0'
