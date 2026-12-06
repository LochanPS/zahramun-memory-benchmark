#!/bin/bash
# Zahramun sweep auto-resume hook.
# TEMPORARY — currently DISABLED while the task difficulty is being re-tuned.
# (The old hard-task sweep produced 0% win-rate everywhere; we are easing the
# task before re-running, so auto-resuming the old sweep would waste compute.)
# Re-enable by restoring the resume logic once the final sweep config is settled;
# remove this file entirely before the final commit to main.
exit 0
