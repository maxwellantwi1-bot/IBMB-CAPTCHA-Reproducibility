from config import HUMAN_THRESHOLD, BOT_THRESHOLD

#⏺️   Import logger
from modules.logger import log_event


def make_decision(score):
    if score >= 0.55:
        decision = "Human"        #⏺️ PASS
    elif score >= 0.4:
        decision = "Uncertain"    #⏺️ ESCALATE
    else:
        decision = "Bot"          #⏺️ FAIL

    log_event(f"Decision1 - Score: {score}, Decision: {decision}")
    return decision


def final_decision(score):
    if score >= 0.55:
        decision = "Human"
    elif score >= 0.4:
        decision = "Uncertain"
    else:
        decision = "Bot"

    log_event(f"Final Decision - Score: {score}, Decision: {decision}")
    return decision
